"""Exploratory population-KL and four-cell transfer to one three-sided die per player."""

import math
import platform
import time
from pathlib import Path

import numpy as np
import pyspiel

import leduc_cpu_gate as gate
import leduc_flat_mc_audit as flat


BUDGETS = (60, 240, 960, 3840)


def choices(means, budget):
    """For +/-1 payoffs, compare win counts, integrating ties by polynomial degree."""
    k = len(means)
    if not k or budget <= 0 or budget % k:
        raise ValueError("Expected positive equal counts")
    if k == 1:
        return dict.fromkeys(means, 1.)
    n = budget // k
    masses = {}
    for a, mu in means.items():
        if not -1 - 1e-12 <= mu <= 1 + 1e-12:
            raise ValueError("Nonbinary payoff mean")
        p = min(1., max(0., (mu + 1) / 2))
        # Repeated convolution avoids overflow in large binomial coefficients.
        base = np.array([1 - p, p])
        mass = np.ones(1)
        power = n
        while power:
            if power & 1:
                mass = np.convolve(mass, base)
            power //= 2
            if power:
                base = np.convolve(base, base)
        if abs(mass.sum() - 1) > 1e-10:
            raise ArithmeticError("Binomial mass mismatch")
        masses[a] = mass / mass.sum()
    result = {}
    for a, mass in masses.items():
        terms = np.ones((1, n + 1))
        for b, other in masses.items():
            if a == b:
                continue
            new = np.zeros((len(terms) + 1, n + 1))
            new[:-1] = terms * (other.cumsum() - other)
            new[1:] += terms * other
            terms = new
        result[a] = sum(float((mass * t).sum()) / (j + 1) for j, t in enumerate(terms))
    if abs(math.fsum(result.values()) - 1) > 1e-10 or min(result.values()) < 0:
        raise ArithmeticError("Choice mass mismatch")
    return result


def compare(game, ref, lib, opponent):
    truth = [gate.compute_exact_reach_and_q(game, s, ref, opponent) for s in (0, 1)]
    # Both dice are revealed at the final challenge. By the chain rule the
    # full-hand KL is the sum of reach-weighted opponent action KLs.
    kl = dict.fromkeys(lib, 0.)
    for seat in (0, 1):
        _, _, _, opp_reach = gate.compute_exact_reach_and_q(game, 1 - seat, opponent, ref)
        for i, r in opp_reach.items():
            for name, model in lib.items():
                kl[name] += 0.5 * r * math.fsum(p * math.log(p / model.table[i][a])
                                               for a, p in opponent.table[i].items())
    m, second = sorted(lib, key=kl.get)[:2]
    if kl[second] - kl[m] <= 1e-10:
        raise ArithmeticError("Ambiguous KL winner")
    risk = {c: dict.fromkeys(BUDGETS, 0.) for c in flat.CELLS}
    forced_reach = 0.
    for seat, (z, beliefs, q, reach) in enumerate(truth):
        if abs(z - 1) > 1e-12 or len(q) != 96:
            raise ArithmeticError("Tree structure changed")
        _, fitted, model_q, _ = gate.compute_exact_reach_and_q(game, seat, ref, lib[m])
        total = math.fsum(reach.values())
        forced_reach += sum(r for i, r in reach.items() if len(q[i]) == 1) / (2 * total)
        for c in flat.CELLS:
            pmfs = flat.pilot.compute_exact_payoff_pmfs(seat, beliefs if c[0] == '0' else fitted,
                                                        ref, opponent if c[1] == '0' else lib[m])
            for i, row in pmfs.items():
                if any(not set(v) <= {-1., 1.} for v, _ in row.values()):
                    raise ValueError("Expected binary outcomes")
                means = {a: flat.pilot.pmf_mean_var(*dist)[0] for a, dist in row.items()}
                if c in ('00', '11'):
                    target = q[i] if c == '00' else model_q[i]
                    if max(abs(target[a] - mu) for a, mu in means.items()) > 1e-12:
                        raise ArithmeticError("PMF mismatch")
                for n in BUDGETS:
                    probs = choices(means, n)
                    risk[c][n] += reach[i] / (2 * total) * math.fsum(
                        p * (max(q[i].values()) - q[i][a]) for a, p in probs.items())
    d = {c: row[960] - row[60] for c, row in risk.items()}
    if opponent.sha256() == lib[m].sha256() and any(row != risk['00'] for row in risk.values()):
        raise ArithmeticError("Matched control failed")
    return {"policy_sha256": opponent.sha256(), "KL_nats_per_hand": kl, "model": m,
            "forced_reach": forced_reach, "R": risk, "D": d, "H": d['11'] - d['00']}


def run():
    """One-die Liar's Dice with full post-hand reveal and a fixed reference player."""
    cpu, wall = time.process_time(), time.perf_counter()
    game = pyspiel.load_game("liars_dice(dice_sides=3,numdice=1,players=2)")
    _, legal, violations = gate.enumerate_game_structure(game)
    if len(legal) != 192 or violations or {len(a) for a in legal.values()} != set(range(1, 7)):
        raise ValueError("Unexpected dice structure")
    solver = pyspiel.CFRSolver(game)
    for _ in range(1000):
        solver.evaluate_and_update_policy()
    raw = gate.extract_policy_table("raw", legal, solver.average_policy())
    ref = gate.extract_policy_table("self_ref", legal, solver.average_policy(), mix_eps=0.05)
    lib = {"uniform": gate.extract_policy_table("uniform", legal, fn=lambda _, a: dict.fromkeys(a, 1.)),
           "challenge": gate.make_biased_policy("challenge", 6, legal),
           "minimum": gate.extract_policy_table("minimum", legal, fn=lambda _, actions: {
               a: 0.3 / len(actions) + 0.7 * (a == min(actions)) for a in actions}),
           "self_ref": ref}
    dev = {"challenge": lib["challenge"]}
    for temp in (0.5, 2.0):
        name = f"cfr_temp_{temp}"
        dev[name] = gate.make_temp_policy(name, raw, temp, legal)
    mc = pyspiel.ExternalSamplingMCCFRSolver(game, 1)
    for _ in range(10000):
        mc.run_iteration()
    dev["mccfr_1"] = gate.extract_policy_table("mccfr_1", legal, mc.average_policy(), mix_eps=0.05)
    rows = {name: compare(game, ref, lib, opponent) for name, opponent in dev.items()}
    inputs = [__file__, gate.__file__, flat.__file__, flat.pilot.__file__]
    return {
        "status": "DEVELOPMENT_ONLY", "sealed_opponents_touched": False,
        "python": platform.python_version(), "numpy": np.__version__, "open_spiel": pyspiel.__version__,
        "sha256_lf": {Path(p).name: flat.sha256_lf(p) for p in inputs},
        "game": str(game), "budgets": BUDGETS, "information_sets": len(legal),
        "library_sha256": {m: p.sha256() for m, p in lib.items()}, "opponents": rows,
        "cpu_seconds": time.process_time() - cpu, "wall_seconds": time.perf_counter() - wall,
    }


if __name__ == "__main__":
    flat.write_receipt(run)
