"""Choose a nominal root budget before play using fresh public development histories."""

import json
import platform
import random
import time
from pathlib import Path
from statistics import fmean

import numpy as np
import pyspiel

import leduc_budget_audit as budget
import leduc_closed_loop as loop
import leduc_cpu_gate as gate
import leduc_flat_mc_audit as flat
import leduc_history_precision as history
import leduc_likelihood_audit as likelihood
import leduc_switch_pilot as switch
import leduc_value_selector as selector


LOW, HIGH = 768, 12288
NAMESPACE = "budget-choice-public-v1"


def run():
    """Compare a positive estimated advantage rule with a cost-matched random budget."""
    cpu, wall = time.process_time(), time.perf_counter()
    source = json.loads(likelihood.REHEARSAL.read_bytes())
    if source["status"] != "DEVELOPMENT_ONLY" or source["sealed_opponents_touched"] is not False:
        raise ValueError("Expected public development rehearsal")
    game = pyspiel.load_game("leduc_poker", {"players": 2, "suit_isomorphism": True})
    _, legal, violations = gate.enumerate_game_structure(game)
    if len(legal) != 288 or violations:
        raise ValueError("Unexpected game structure")
    lib, dev = flat.pilot_policies(game, legal)
    if source["library_sha256"] != {m: p.sha256() for m, p in lib.items()}:
        raise ValueError("Changed library")
    ref = lib["self_ref"]
    start = time.process_time()
    checks = {"max_l1_correction": 0., "max_direct_error": 0.}
    plans = {m: budget.planner(game, ref, p, checks) for m, p in lib.items()}
    baseline = {}
    for seat in (0, 1):
        baseline.update(gate.compute_exact_reach_and_q(game, seat, ref, ref)[2])
    precompute = time.process_time() - start
    rows = {}
    for name, opponent in dev.items():
        if source["opponents"][name]["policy_sha256"] != opponent.sha256():
            raise ValueError("Changed opponent")
        batches, timings = [], []
        for b in range(history.BATCHES):
            seed = loop.stream_seed(NAMESPACE, name, b)
            model = history.fit_map(game, ref, list(lib.values()), opponent, seed)
            rng = random.Random(seed)
            hands = [[], []]
            for h in range(1, history.HANDS + 1):
                hands[h % 2].append(selector.logged_hand(game, h % 2, ref, opponent, rng))
            start = time.perf_counter()
            gain, se = switch.contrast(hands, baseline, plans[model][LOW], plans[model][HIGH])
            timings.append((time.perf_counter() - start) * 1000)
            batches.append([model, gain, se, LOW if gain > 0 else HIGH])
        # Only the evaluator uses the opponent for computing counterfactual risks.
        scores = {m: budget.score(game, ref, opponent, {n: plans[m][n] for n in (LOW, HIGH, "infinity")})
                  for m in sorted({b[0] for b in batches})}
        rows[name] = {"batches": batches, "scores": scores,
                      "fraction_low": fmean(n == LOW for _, _, _, n in batches),
                      "contrast_ms_p50_p95": np.percentile(timings, [50, 95]).tolist()}
        for key in ("root_regret", "closed_loop_chips"):
            rows[name][key] = {
                "low": fmean(scores[m][LOW][key] for m, _, _, _ in batches),
                "high": fmean(scores[m][HIGH][key] for m, _, _, _ in batches),
                "selected": fmean(scores[m][n][key] for m, _, _, n in batches),
            }
    families = source["primary_panel"]["family_members"]
    panel = {}
    for key in ("root_regret", "closed_loop_chips"):
        panel[key] = {method: fmean(fmean(rows[o][key][method] for o in group) for group in families.values())
                      for method in ("low", "high", "selected")}
    rate = fmean(fmean(rows[o]["fraction_low"] for o in group) for group in families.values())
    for values in panel.values():
        values["random"] = rate * values["low"] + (1 - rate) * values["high"]
    inputs = [__file__, gate.__file__, loop.__file__, flat.__file__, flat.pilot.__file__, history.__file__,
              budget.__file__, selector.__file__, switch.__file__, likelihood.__file__, likelihood.REHEARSAL]
    return {
        "status": "DEVELOPMENT_ONLY", "sealed_opponents_touched": False,
        "python": platform.python_version(), "numpy": np.__version__, "open_spiel": pyspiel.__version__,
        "sha256_lf": {Path(p).name: flat.sha256_lf(p) for p in inputs},
        "namespace": NAMESPACE, "hands": history.HANDS, "budgets": [LOW, HIGH], "checks": checks,
        "batch_columns": ["map", "estimated_low_advantage", "se", "selected_budget"],
        "families": families, "opponents": rows, "panel": panel, "panel_fraction_low": rate,
        "panel_mean_nominal_rollouts_per_decision": rate * LOW + (1 - rate) * HIGH,
        "precomputation_cpu_seconds": precompute, "cpu_seconds": time.process_time() - cpu,
        "wall_seconds": time.perf_counter() - wall,
    }


if __name__ == "__main__":
    flat.write_receipt(run)
