"""Estimate the family-balanced mechanism contrast on fresh development histories."""

from __future__ import annotations

import math
import platform
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pyspiel

import leduc_calibration_pilot as pilot
import leduc_cpu_gate as gate
import leduc_flat_mc_audit as flat


WEIGHTS = {
    "cfr_temp_0.5": 1 / 6,
    "cfr_temp_2.0": 1 / 6,
    "dev_mccfr_1": 1 / 3,
    "dev_handcrafted_v1": 1 / 3,
}
BATCHES = 128
HANDS = 256
SEED = 202612130000


def fit_map(game, ref, models, opponent, seed):
    rng = random.Random(seed)
    loglik = [0.0] * len(models)
    for g in range(1, HANDS + 1):
        rec = gate.simulate_visible_game(game, g % 2, ref, opponent, rng)
        for i, likelihood in enumerate(gate.exact_visible_game_marginal_likelihoods(game, rec, models)):
            loglik[i] += math.log(likelihood)
    return models[int(np.argmax(loglik))].name


def run():
    """Measure history uncertainty on four previously studied opponents, 128 batches each."""
    game = pyspiel.load_game("leduc_poker", {"players": 2, "suit_isomorphism": True})
    _, legal, violations = gate.enumerate_game_structure(game)
    if len(legal) != 288 or violations:
        raise ValueError("Unexpected game structure")
    library, opponents = flat.pilot_policies(game, legal)
    ref = library["self_ref"]
    results = {}
    estimate = 0.0
    squared_ranges = 0.0
    for i, (name, weight) in enumerate(WEIGHTS.items()):
        opponent = opponents[name]
        contrasts = {
            key: flat.four_cells(game, ref, opponent, model)["H"] for key, model in library.items()
        }
        first_seed = SEED + i * 10000
        counts = Counter(
            fit_map(game, ref, list(library.values()), opponent, first_seed + b) for b in range(BATCHES)
        )
        mean = sum(contrasts[m] * count for m, count in counts.items()) / BATCHES
        span = max(contrasts.values()) - min(contrasts.values())
        estimate += weight * mean
        squared_ranges += (weight * span) ** 2
        results[name] = {
            "weight": weight,
            "first_consecutive_seed": first_seed,
            "map_counts": dict(counts),
            "H_by_model": contrasts,
            "H": round(mean, 9),
        }
    # Weighted Hoeffding bound over independent histories within a fixed panel.
    scale = 0.5 * math.log(40) * squared_ranges
    half_width = math.sqrt(scale / BATCHES)
    inputs = [__file__, gate.__file__, pilot.__file__, flat.__file__]
    return {
        "status": "CALIBRATION_ONLY_NOT_CONFIRMATORY",
        "sealed_opponents_touched": False,
        "provenance": {
            "game": str(game),
            "python": platform.python_version(),
            "pyspiel": pyspiel.__version__,
            "numpy": np.__version__,
            "sha256_lf": {Path(p).name: flat.sha256_lf(p) for p in inputs},
            "policy_sha256": {k: v.sha256() for k, v in (library | opponents).items() if k in library or k in WEIGHTS},
        },
        "batches_per_opponent": BATCHES,
        "hands_per_batch": HANDS,
        "opponents": results,
        "family_balanced_H": round(estimate, 9),
        "hoeffding_95_fixed_panel": [round(estimate - half_width, 9), round(estimate + half_width, 9)],
        "batches_per_opponent_for_half_width_0.005": math.ceil(scale / 0.005**2),
    }


if __name__ == "__main__":
    flat.write_receipt(run)
