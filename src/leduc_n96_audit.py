"""Development-only sensitivity analysis for the recorded shrinkage sweep."""

from __future__ import annotations

import json
import math
import platform
import random
from pathlib import Path

import numpy as np
import pyspiel

import leduc_calibration_pilot as pilot
import leduc_cpu_gate as gate
import leduc_flat_mc_audit as flat
import leduc_shrinkage_em_nanami as em


SWEEP = flat.PILOT.with_name("prior_sharpness_calibration_nanami_2026-12-13.json")
NATURAL = ["cfr_temp_0.5", "cfr_temp_2.0", "dev_mccfr_1", "dev_handcrafted_v1"]
PANELS = {
    "NAT_OOL_4": NATURAL,
    "OOL_5": NATURAL + ["dev_fold_biased"],
    "IN_LIB_2": ["call_biased", "raise_biased"],
}


def evaluate(game, ref, policy, truth):
    """Return finite-budget and greedy infinite-budget regret, seat balanced."""
    finite = greedy = 0.0
    for seat, (_, _, q, reach) in enumerate(truth):
        _, beliefs, fitted_q, _ = gate.compute_exact_reach_and_q(game, seat, ref, policy)
        pmfs = pilot.compute_exact_payoff_pmfs(seat, beliefs, ref, policy)
        total = sum(reach.values())
        for info, r in reach.items():
            weight = 0.5 * r / total
            best = max(q[info].values())
            probs = flat.choice_probabilities(pmfs[info], 96)
            finite += weight * sum(p * (best - q[info][a]) for a, p in probs.items())
            chosen = max(sorted(fitted_q[info]), key=fitted_q[info].get)
            greedy += weight * (best - q[info][chosen])
    return finite, greedy


def fit_batch(game, legal, library, records):
    """Reproduce the sweep and two diagnostic controls from visible data only."""
    models = list(library.values())
    loglik = [0.0] * len(models)
    branches = []
    for rec in records:
        for i, lik in enumerate(gate.exact_visible_game_marginal_likelihoods(game, rec, models)):
            loglik[i] += math.log(max(lik, 1e-300))
        branches.append(em.preextract_visible_game_branches(game, rec))
    map_model = models[int(np.argmax(loglik))]
    fitted = {"MAP_baseline": map_model}
    priors = {"map": map_model}
    for beta in (4, 6, 8, 10, 12, 16):
        weights = gate.posterior_from_logliks(loglik, eta=beta / len(records))
        priors[f"b{beta}"] = em.blend_library_prior(f"b{beta}", models, weights, legal)
    for name, prior in priors.items():
        for kappa in (2, 5):
            label = f"B_{name}_k{kappa}"
            fitted[label] = em.fit_em_shrinkage(label, branches, prior, legal, kappa, em_steps=3)

    # Full-support priors imply positive responsibility on every compatible
    # branch. Absent rows receive zero counts at every EM step.
    visited = {info for hand in branches for _, steps in hand for info, _, _ in steps}
    ref = library["self_ref"]
    base = fitted["B_b10_k5"]
    label = "B_b10_k5_zero_ref"
    fitted[label] = gate.TabularPolicyDict(
        label, {i: base.table[i] if i in visited else ref.table[i] for i in legal}
    )
    fitted["B_ref_k5"] = em.fit_em_shrinkage("B_ref_k5", branches, ref, legal, 5, em_steps=3)
    return fitted, len(legal) - len(visited)


def audit():
    """Integrate N=96 choice noise using the original seven opponents and eight history seeds."""
    sweep = json.loads(SWEEP.read_bytes())
    if sweep["status"] != "CALIBRATION_ONLY_NOT_CONFIRMATORY" or sweep["sealed_opponents_touched"] is not False:
        raise ValueError("Expected development calibration")
    game = pyspiel.load_game("leduc_poker", {"players": 2, "suit_isomorphism": True})
    _, legal, violations = gate.enumerate_game_structure(game)
    if len(legal) != 288 or violations:
        raise ValueError("Unexpected game structure")
    library, opponents = flat.pilot_policies(game, legal)
    if list(opponents) != list(sweep["opponents"]):
        raise ValueError("Opponent order determines history seeds")
    ref = library["self_ref"]
    results = {}
    for idx, (name, opponent) in enumerate(opponents.items()):
        truth = [gate.compute_exact_reach_and_q(game, seat, ref, opponent) for seat in (0, 1)]
        fixed = {m: evaluate(game, ref, policy, truth) for m, policy in library.items()}
        rows = []
        seeds = [202612130 + idx * 10000 + b * 100 for b in range(8)]
        for seed in seeds:
            rng = random.Random(seed)
            records = [gate.simulate_visible_game(game, g % 2, ref, opponent, rng) for g in range(1, 257)]
            fitted, unseen = fit_batch(game, legal, library, records)
            scores = {"fixed_" + m: pair for m, pair in fixed.items()}
            scores["MAP_baseline"] = fixed[fitted.pop("MAP_baseline").name]
            scores.update({k: evaluate(game, ref, pol, truth) for k, pol in fitted.items()})
            rows.append((unseen, scores))
        original = sweep["opponents"][name]["configs"]
        if not original.keys() <= scores.keys():
            raise ValueError("Missing original arm")
        values = {}
        for arm in scores:
            r96, greedy = np.array([row[arm] for _, row in rows]).T
            if arm in original and abs(greedy.mean() - original[arm]["exact_regret_mean"]) > 5.01e-7:
                raise ValueError(f"Infinite-budget replay mismatch for {name}, {arm}")
            values[arm] = {
                "R96": round(float(r96.mean()), 9),
                "R96_batches": r96.round(9).tolist(),
                "greedy": round(float(greedy.mean()), 9),
            }
        results[name] = {"history_seeds": seeds, "unvisited": [u for u, _ in rows], "arms": values}

    def panel(names, arm):
        return round(sum(results[n]["arms"][arm]["R96"] for n in names) / len(names), 9)

    mc = results["dev_mccfr_1"]["arms"]
    summary = {}
    for arm, row in mc.items():
        diff = np.subtract(row["R96_batches"], mc["MAP_baseline"]["R96_batches"])
        summary[arm] = {
            **{key: panel(names, arm) for key, names in PANELS.items()},
            "dev_mccfr_1_minus_MAP": pilot.paired_bootstrap_ci(diff),
        }
    inputs = [__file__, gate.__file__, pilot.__file__, em.__file__, flat.__file__, SWEEP]
    return {
        "status": sweep["status"],
        "sealed_opponents_touched": False,
        "estimand": "Expected Flat MC R96 conditional on the original development histories",
        "provenance": {
            "game": str(game),
            "python": platform.python_version(),
            "pyspiel": pyspiel.__version__,
            "numpy": np.__version__,
            "sha256_lf": {Path(p).name: flat.sha256_lf(p) for p in inputs},
            "policy_sha256": {n: p.sha256() for n, p in (library | opponents).items()},
        },
        "panels": PANELS,
        "panel_R96": summary,
        "opponents": results,
    }


if __name__ == "__main__":
    flat.write_receipt(audit)
