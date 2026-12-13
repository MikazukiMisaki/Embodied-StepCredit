"""Integrate Flat MC's finite-budget choice noise on the seven pilot opponents.

Condition on the MAP selections recorded in the development pilot. No history
resampling, model selection, new opponents, or policy training beyond rebuilding
the pilot's CFR tables. The evaluator uses the true Q only to score choices.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pyspiel

import leduc_calibration_pilot as pilot
import leduc_cpu_gate as gate


PILOT = Path(__file__).resolve().parents[1] / "results/calibration_pilot_2026-12-13.json"
BUDGETS = (24, 96, 384)
CELLS = ("00", "10", "01", "11")


def choice_probabilities(pmfs, budget: int) -> dict[int, float]:
    """Independent equal counts, integer payoffs and uniform ties as in Flat MC."""
    actions = sorted(pmfs)
    k = len(actions)
    if k not in (2, 3) or budget <= 0 or budget % k:
        raise ValueError("Expected 2 or 3 actions and a positive, evenly divisible budget")
    n = budget // k
    # Equal denominators let us compare integer sums, including exact ties.
    low = min(int(v[0]) for v, _ in pmfs.values())
    high = max(int(v[-1]) for v, _ in pmfs.values())
    mass = np.zeros((k, n * (high - low) + 1))
    for i, action in enumerate(actions):
        values, cdf = pmfs[action]
        if not np.all(values == np.rint(values)):
            raise ValueError("Non-integral payoff")
        start = int(values[0])
        base = np.zeros(int(values[-1]) - start + 1)
        base[values.astype(int) - start] = np.diff(cdf, prepend=0.0)
        # Convolution powers by squaring, on the actual support of each action.
        power, dist = n, np.ones(1)
        while power:
            if power & 1:
                dist = np.convolve(dist, base)
            power //= 2
            if power:
                base = np.convolve(base, base)
        offset = n * (start - low)
        mass[i, offset : offset + len(dist)] = dist

    # Each tied competitor gets half weight. For a three-way tie the
    # product gives 1/4, so add 1/3 - 1/4 to get the uniform tie rule.
    mid = np.cumsum(mass, axis=1) - 0.5 * mass
    probabilities = {}
    for i, action in enumerate(actions):
        j = (i + 1) % k
        win = mid[j]
        if k == 3:
            h = (i + 2) % k
            win = win * mid[h] + mass[j] * mass[h] / 12
        probabilities[action] = float(mass[i] @ win)
    if min(probabilities.values()) < -1e-12 or abs(sum(probabilities.values()) - 1) > 1e-10:
        raise ArithmeticError("Choice probability mass mismatch")
    return probabilities


def pilot_policies(game, legal):
    cfr = pyspiel.CFRSolver(game)
    for _ in range(1000):
        cfr.evaluate_and_update_policy()
    avg = cfr.average_policy()
    raw = gate.extract_policy_table("raw", legal, pyspiel_policy=avg)
    ref = gate.extract_policy_table("self_ref", legal, pyspiel_policy=avg, mix_eps=0.05)
    library = {
        "uniform": gate.extract_policy_table("uniform", legal, fn=lambda _, a: dict.fromkeys(a, 1.0)),
        "call_biased": gate.make_biased_policy("call_biased", gate.ACTION_CALL, legal),
        "raise_biased": gate.make_biased_policy("raise_biased", gate.ACTION_RAISE, legal),
        "self_ref": ref,
    }
    mc = pyspiel.ExternalSamplingMCCFRSolver(game, 1)
    for _ in range(10000):
        mc.run_iteration()
    fold = gate.make_biased_policy("fold", gate.ACTION_FOLD, legal)
    opponents = {
        "call_biased": library["call_biased"],
        "raise_biased": library["raise_biased"],
        "cfr_temp_0.5": gate.make_temp_policy("cfr_temp_0.5", raw, 0.5, legal),
        "cfr_temp_2.0": gate.make_temp_policy("cfr_temp_2.0", raw, 2.0, legal),
        "dev_fold_biased": gate.extract_policy_table("dev_fold_biased", legal, fn=fold.probs, mix_eps=0.05),
        "dev_mccfr_1": gate.extract_policy_table("dev_mccfr_1", legal, mc.average_policy(), mix_eps=0.05),
        "dev_handcrafted_v1": gate.make_handcrafted_policy(legal),
    }
    return library, opponents


def four_cells(game, ref, opponent, model):
    risk = {c: {n: 0.0 for n in BUDGETS} for c in CELLS}
    controls = 0
    for seat in (0, 1):
        _, b, q, reach = gate.compute_exact_reach_and_q(game, seat, ref, opponent)
        _, fitted_b, _, _ = gate.compute_exact_reach_and_q(game, seat, ref, model)
        pmfs = {
            c: pilot.compute_exact_payoff_pmfs(
                seat, b if c[0] == "0" else fitted_b, ref, opponent if c[1] == "0" else model
            )
            for c in CELLS
        }
        total = sum(reach.values())
        for info, r in reach.items():
            weight = 0.5 * r / total
            best = max(q[info].values())
            for a, dist in pmfs["00"][info].items():
                if abs(pilot.pmf_mean_var(*dist)[0] - q[info][a]) > 1e-12:
                    raise ArithmeticError("Oracle PMF and exact Q disagree")
            if not any(gate.has_future_opp_action(s, seat) for s, _ in b[info]):
                controls += 1
                for a in q[info]:
                    for left, right in zip(pmfs["00"][info][a], pmfs["01"][info][a]):
                        if not np.array_equal(left, right):
                            raise ArithmeticError("Future response changed a no-response PMF")
            for c in CELLS:
                for n in BUDGETS:
                    probs = choice_probabilities(pmfs[c][info], n)
                    risk[c][n] += weight * sum(p * (best - q[info][a]) for a, p in probs.items())
    if controls != 90:
        raise ValueError("Unexpected no-response control count")
    d = {c: risk[c][384] - risk[c][24] for c in CELLS}
    return {
        "R": {c: {n: round(v, 9) for n, v in row.items()} for c, row in risk.items()},
        "D": {c: round(v, 9) for c, v in d.items()},
        "H": round(d["11"] - d["00"], 9),
        "belief": round(d["10"] - d["00"], 9),
        "response": round(d["01"] - d["00"], 9),
        "interaction": round(d["11"] - d["10"] - d["01"] + d["00"], 9),
        "no_response_controls": controls,
    }


def sha256_lf(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def write_receipt(run):
    parser = argparse.ArgumentParser(description=run.__doc__)
    parser.add_argument("output", type=Path, nargs="?", help="new JSON file (default stdout)")
    output = parser.parse_args().output
    receipt = json.dumps(run(), indent=2, allow_nan=False) + "\n"
    if output is None:
        print(receipt, end="")
    else:
        with output.open("x", encoding="utf-8", newline="\n") as f:
            f.write(receipt)


def audit():
    """Recompute four-cell expected regret for the development pilot."""
    data = json.loads(PILOT.read_bytes())
    if data["status"] != "CALIBRATION_ONLY_NOT_CONFIRMATORY" or data["sealed_opponents_touched"] is not False:
        raise ValueError("Expected development pilot")
    game = pyspiel.load_game("leduc_poker", {"players": 2, "suit_isomorphism": True})
    _, legal, violations = gate.enumerate_game_structure(game)
    if len(legal) != 288 or violations:
        raise ValueError("Unexpected game structure")
    library, opponents = pilot_policies(game, legal)
    if opponents.keys() != data["opponents"].keys():
        raise ValueError("Opponent panel changed")
    results = {}
    for name, opponent in opponents.items():
        row = data["opponents"][name]
        counts = row["map_counts_T256"]
        if list(counts.values()) != [8]:
            raise ValueError(f"Expected one unanimous MAP selection for {name}")
        model = library[next(iter(counts))]
        ref = library["self_ref"]
        check = gate.eval_exact_misranking_and_regret(game, ref, opponent, model)
        if abs(check["exact_regret_chips_per_decision"] - row["library_exact_regrets"][model.name]) > 5.01e-7:
            raise ValueError(f"Policy mismatch against pilot for {name}")
        results[name] = {
            "map_counts_T256": counts,
            "pilot_H": row["part_a_4cell"]["H_D11_minus_D00"]["mean"],
            **four_cells(game, ref, opponent, model),
        }
    inputs = [__file__, gate.__file__, pilot.__file__, PILOT]
    return {
        "status": data["status"],
        "sealed_opponents_touched": False,
        "estimand": "Flat MC expected regret conditional on recorded T=256 MAP choices",
        "provenance": {
            "game": str(game),
            "python": platform.python_version(),
            "pyspiel": pyspiel.__version__,
            "numpy": np.__version__,
            "sha256_lf": {Path(p).name: sha256_lf(p) for p in inputs},
            "policy_sha256": {n: p.sha256() for n, p in (library | opponents).items()},
        },
        "opponents": results,
    }


if __name__ == "__main__":
    write_receipt(audit)
