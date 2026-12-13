"""Extended Flat MC curves for public Leduc opponents, conditional on population MAP."""

import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import pyspiel

import leduc_closed_loop as loop
import leduc_cpu_gate as gate
import leduc_flat_mc_audit as flat
import leduc_likelihood_audit as likelihood


SOURCE = flat.PILOT.parent / "likelihood_audit_2026-12-13.json"
GRID = (*flat.BUDGETS, 768, 1536, 3072, 6144, 12288)


def fft_choices(pmfs, budget, checks):
    """Zero-padded convolution powers. Average over priorities for exact ties."""
    actions = sorted(pmfs)
    k = len(actions)
    if k not in (2, 3) or budget <= 0 or budget % k:
        raise ValueError("Expected equal positive sample counts")
    n = budget // k
    lo = min(int(v[0]) for v, _ in pmfs.values())
    hi = max(int(v[-1]) for v, _ in pmfs.values())
    size = n * (hi - lo) + 1
    mass = np.zeros((k, size))
    for i, action in enumerate(actions):
        values, cdf = pmfs[action]
        probs = np.diff(cdf, prepend=0.0)
        if (not np.all(values == np.rint(values)) or np.any(np.diff(values) <= 0)
                or min(probs) < -1e-14 or cdf[-1] != 1 or not np.all(np.isfinite(cdf))):
            raise ArithmeticError("Invalid integer payoff CDF")
        start = n * (int(values[0]) - lo)
        if len(values) == 1:
            mass[i, start] = 1
            continue
        # Work on the payoff lattice to preserve impossible sums, including
        # parity constraints. The FFT period exceeds the entire polynomial degree.
        step = int(np.gcd.reduce(np.diff(values.astype(int))))
        index = (values.astype(int) - int(values[0])) // step
        degree = int(index[-1]) * n
        length = 1 << degree.bit_length()
        base = np.zeros(length)
        base[index] = probs
        raw = np.fft.irfft(np.fft.rfft(base) ** n, n=length)
        dist = raw[:degree + 1].clip(min=0)
        correction = float(np.abs(raw[degree + 1:]).sum() + np.abs(raw[:degree + 1] - dist).sum()
                           + abs(dist.sum() - 1))
        if not math.isfinite(correction) or correction > 1e-9:
            raise ArithmeticError("Excessive FFT mass correction")
        checks["max_l1_correction"] = max(checks["max_l1_correction"], correction)
        mass[i, start:start + degree * step + 1:step] = dist / dist.sum()

    below = mass.cumsum(axis=1) - mass
    result = {}
    for i, action in enumerate(actions):
        j = (i + 1) % k
        win = below[j] + mass[j] / 2
        if k == 3:
            h = (i + 2) % k
            win = (below[j] * below[h] + (below[j] * mass[h] + mass[j] * below[h]) / 2
                   + mass[j] * mass[h] / 3)
        result[action] = float((win * mass[i]).sum())
    total = math.fsum(result.values())
    if not math.isclose(total, 1, rel_tol=0, abs_tol=1e-10) or min(result.values()) < 0:
        raise ArithmeticError("Invalid choice probabilities")
    return {a: p / total for a, p in result.items()}


def planner(game, ref, model, checks):
    tables = {n: {} for n in (*GRID, "infinity")}
    for seat in (0, 1):
        _, b, q, _ = gate.compute_exact_reach_and_q(game, seat, ref, model)
        pmfs = flat.pilot.compute_exact_payoff_pmfs(seat, b, ref, model)
        for info, row in q.items():
            best, second = sorted(row, key=row.get, reverse=True)[:2]
            if row[best] - row[second] <= 1e-10:
                raise ValueError("Greedy limit requires a unique model maximizer")
            tables["infinity"][info] = {a: float(a == best) for a in row}
            for n in GRID:
                probs = fft_choices(pmfs[info], n, checks)
                if n in flat.BUDGETS:
                    direct = flat.choice_probabilities(pmfs[info], n)
                    error = max(abs(probs[a] - direct[a]) for a in row)
                    if error > 1e-10:
                        raise ArithmeticError("FFT and direct convolution disagree")
                    checks["max_direct_error"] = max(checks["max_direct_error"], error)
                tables[n][info] = probs
    return tables


def score(game, ref, opponent, tables):
    """Compare every chosen action with the model's greedy choice under true Q."""
    roots = []
    for seat in (0, 1):
        _, _, q, reach = gate.compute_exact_reach_and_q(game, seat, ref, opponent)
        total = math.fsum(reach.values())
        for info, r in reach.items():
            greedy = max(tables["infinity"][info], key=tables["infinity"][info].get)
            roots.append((info, r / (2 * total), q[info], q[info][greedy]))
    if len(roots) != 288 or abs(math.fsum(r for _, r, _, _ in roots) - 1) > 1e-12:
        raise ArithmeticError("Unexpected evaluation reach")
    limit = math.fsum(w * (max(q.values()) - g) for _, w, q, g in roots)
    curve = {}
    for n, table in tables.items():
        risk = gain = loss = 0.0
        for info, w, q, g in roots:
            for a, p in table[info].items():
                risk += w * p * (max(q.values()) - q[a])
                gain += w * p * max(0, q[a] - g)
                loss += w * p * max(0, g - q[a])
        if abs(risk - limit - loss + gain) > 1e-12:
            raise ArithmeticError("Signed decomposition failed")
        curve[n] = {"root_regret": risk, "gain_vs_greedy": gain, "loss_vs_greedy": loss,
                    "closed_loop_chips": loop.exact_closed_loop(game, table, opponent)}
    return curve


def run():
    """Score a log-spaced budget extension and greedy limit on public policies."""
    cpu, wall = time.process_time(), time.perf_counter()
    source = json.loads(SOURCE.read_bytes())
    rehearsal = json.loads(likelihood.REHEARSAL.read_bytes())
    for receipt in (source, rehearsal):
        if receipt["status"] != "DEVELOPMENT_ONLY" or receipt["sealed_opponents_touched"] is not False:
            raise ValueError("Expected public development data")
    game = pyspiel.load_game("leduc_poker", {"players": 2, "suit_isomorphism": True})
    _, legal, violations = gate.enumerate_game_structure(game)
    if len(legal) != 288 or violations:
        raise ValueError("Unexpected game structure")
    lib, dev = flat.pilot_policies(game, legal)
    ref = lib["self_ref"]
    if {m: p.sha256() for m, p in lib.items()} != rehearsal["library_sha256"]:
        raise ValueError("Library changed")
    checks = {"max_l1_correction": 0.0, "max_direct_error": 0.0}
    planners = {}
    results = {}
    for name, archived in source["opponents"].items():
        if name.startswith("mccfr_"):
            seed = int(name.removeprefix("mccfr_"))
            if seed not in range(101, 106):
                raise ValueError("Unexpected development seed")
            solver = pyspiel.ExternalSamplingMCCFRSolver(game, seed)
            for _ in range(10000):
                solver.run_iteration()
            opponent = gate.extract_policy_table(name, legal, solver.average_policy(), mix_eps=0.05)
        else:
            opponent = dev["dev_handcrafted_v1" if name == "handcrafted" else name]
        if opponent.sha256() != archived["policy_sha256"]:
            raise ValueError("Opponent changed")
        kl = archived["visible_KL_nats_per_hand"]
        m, second = sorted(lib, key=kl.get)[:2]
        if kl[second] - kl[m] <= 1e-10 or lib[m].sha256() != source["policy_sha256"][m]:
            raise ValueError("Population MAP is ambiguous or changed")
        if m not in planners:
            planners[m] = planner(game, ref, lib[m], checks)
        curve = score(game, ref, opponent, planners[m])
        if abs(curve["infinity"]["root_regret"] - archived["greedy_regret"][m]) > 1e-12:
            raise ArithmeticError("Greedy risk mismatch")
        if name == "handcrafted":
            row = rehearsal["opponents"]["dev_handcrafted_v1"]
            if row["map_counts"] != {m: rehearsal["batches"]}:
                raise ValueError("Closed-loop benchmark uses a different simulator")
            for n in flat.BUDGETS:
                if (abs(curve[n]["root_regret"] - archived["finite_regret"][m][str(n)]) > 5.01e-10
                        or abs(curve[n]["closed_loop_chips"] - row["scores"][f"expected_chips_{n}"]) > 1e-11):
                    raise ArithmeticError("Hand-written benchmark mismatch")
        results[name] = {"model": m, "curve": curve}
    inputs = [__file__, gate.__file__, flat.pilot.__file__, flat.__file__, loop.__file__,
              likelihood.__file__, SOURCE, likelihood.REHEARSAL]
    return {
        "status": "DEVELOPMENT_ONLY", "sealed_opponents_touched": False,
        "selection": "K4 population visible KL minimizer held fixed at every root",
        "python": platform.python_version(), "numpy": np.__version__, "open_spiel": pyspiel.__version__,
        "sha256_lf": {Path(p).name: flat.sha256_lf(p) for p in inputs},
        "budgets": GRID, "checks": checks, "opponents": results,
        "cpu_seconds": time.process_time() - cpu, "wall_seconds": time.perf_counter() - wall,
    }


if __name__ == "__main__":
    flat.write_receipt(run)
