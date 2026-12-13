"""Match the empirical mean budget with nearly constant allocation and bootstrap histories."""

import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import pyspiel

import leduc_budget_audit as budget
import leduc_closed_loop as loop
import leduc_cpu_gate as gate
import leduc_flat_mc_audit as flat


INPUT = flat.PILOT.parent / "budget_selector_2026-12-13.json"
REPS = 10000
SEED = 2026121309


def run():
    """Compare root risk and chips on the fixed development panel only."""
    cpu, wall = time.process_time(), time.perf_counter()
    data = json.loads(INPUT.read_bytes())
    if data["status"] != "DEVELOPMENT_ONLY" or data["sealed_opponents_touched"] is not False:
        raise ValueError("Expected development data")
    game = pyspiel.load_game("leduc_poker", {"players": 2, "suit_isomorphism": True})
    _, legal, violations = gate.enumerate_game_structure(game)
    if len(legal) != 288 or violations:
        raise ValueError("Unexpected Leduc structure")
    lib, dev = flat.pilot_policies(game, legal)
    ref = lib["self_ref"]
    target = data["panel_mean_nominal_rollouts_per_decision"]
    lower = 6 * math.floor(target / 6)
    upper = lower + 6
    prob = (target - lower) / 6
    lo, hi = data["budgets"]
    groups = data["families"]
    weights = {name: 1 / (len(groups) * len(members)) for members in groups.values() for name in members}
    checks = {"max_l1_correction": 0.}
    rng = np.random.default_rng(SEED)
    keys = ("root_regret", "closed_loop_chips")
    # Each row contains low-budget frequency, then low/high/selected/constant
    # outcomes. Row zero is the original panel, the others are paired resamples.
    draws = np.zeros((REPS + 1, 9))
    tables, rows = {}, {}
    for name, weight in weights.items():
        row = data["opponents"][name]
        scores = {}
        for m in row["scores"]:
            if m not in tables:
                policies = {lower: {}, upper: {}, "infinity": {}}
                for seat in (0, 1):
                    _, b, q, _ = gate.compute_exact_reach_and_q(game, seat, ref, lib[m])
                    pmfs = flat.pilot.compute_exact_payoff_pmfs(seat, b, ref, lib[m])
                    for i, actions in q.items():
                        policies["infinity"][i] = {max(actions, key=actions.get): 1.}
                        for n in (lower, upper):
                            policies[n][i] = budget.fft_choices(pmfs[i], n, checks)
                tables[m] = policies
            scores[m] = budget.score(game, ref, dev[name], tables[m])
            if abs(scores[m]["infinity"]["root_regret"] - row["scores"][m]["infinity"]["root_regret"]) > 1e-11:
                raise ArithmeticError("Greedy endpoint mismatch")
        rows[name] = scores
        records = []
        for m, _, _, chosen in row["batches"]:
            values = [float(chosen == lo)]
            for key in keys:
                values.extend(row["scores"][m][str(n)][key] for n in (lo, hi, chosen))
                values.append((1-prob)*scores[m][lower][key] + prob*scores[m][upper][key])
            records.append(values)
        array = np.asarray(records)
        draws[0] += weight * array.mean(axis=0)
        indices = rng.integers(len(array), size=(REPS, len(array)))
        draws[1:] += weight * array[indices].mean(axis=1)
    summary = {}
    for j, key in enumerate(keys):
        low, high, selected, constant = draws[:, 1+4*j:5+4*j].T
        random = draws[:, 0]*low + (1-draws[:, 0])*high
        if abs(selected[0] - data["panel"][key]["selected"]) > 1e-11:
            raise ArithmeticError("Selected outcome mismatch")
        summary[key] = {}
        for name, values in (("random", random), ("near_constant", constant)):
            delta = selected - values
            summary[key][name] = {"mean": float(values[0]), "selected_minus_comparator": float(delta[0]),
                                  "percentile_95": np.percentile(delta[1:], [2.5, 97.5]).tolist()}
    inputs = [__file__, gate.__file__, flat.__file__, flat.pilot.__file__, budget.__file__, loop.__file__, INPUT]
    return {
        "status": "DEVELOPMENT_ONLY", "sealed_opponents_touched": False,
        "python": platform.python_version(), "numpy": np.__version__, "open_spiel": pyspiel.__version__,
        "sha256_lf": {Path(p).name: flat.sha256_lf(p) for p in inputs},
        "adjacent_budgets": [lower, upper], "upper_probability": prob, "checks": checks,
        "seed": SEED, "replicates": REPS, "scores": rows, "panel": summary,
        "cpu_seconds": time.process_time() - cpu, "wall_seconds": time.perf_counter() - wall,
    }


if __name__ == "__main__":
    flat.write_receipt(run)
