"""Development analysis of harmful and beneficial root decisions at fixed reach."""

import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pyspiel

import leduc_calibration_pilot as pilot
import leduc_cpu_gate as gate
import leduc_flat_mc_audit as flat


SOURCE = flat.PILOT.parent / "rehearsal_v1_2026-12-13/receipt.json"
TOL = 1e-10


def weighted_sum(entries):
    # Counter addition would silently drop zero and negative entries.
    out = Counter()
    for weight, row in entries:
        for key, value in row.items():
            out[key] += weight * value
    return dict(out)


def summarize(deltas, weights):
    if not math.isclose(sum(weights), 1.0, abs_tol=1e-12) or len(weights) != len(deltas):
        raise ValueError("Invalid reach distribution")
    return {
        "harm_mass": math.fsum(w for w, d in zip(weights, deltas) if d > TOL),
        "benefit_mass": math.fsum(w for w, d in zip(weights, deltas) if d < -TOL),
        "gross_harm": math.fsum(w * max(d, 0) for w, d in zip(weights, deltas)),
        "gross_benefit": math.fsum(w * max(-d, 0) for w, d in zip(weights, deltas)),
    }


def decomposition(game, reference, opponent, model):
    weights, deltas = [], []
    for seat in (0, 1):
        _, _, true_q, reach = gate.compute_exact_reach_and_q(game, seat, reference, opponent)
        _, belief, _, _ = gate.compute_exact_reach_and_q(game, seat, reference, model)
        pmfs = pilot.compute_exact_payoff_pmfs(seat, belief, reference, model)
        total = sum(reach.values())
        for info, mass in reach.items():
            # Best true Q cancels in the difference of regrets.
            expected = []
            for budget in (24, 384):
                probs = flat.choice_probabilities(pmfs[info], budget)
                expected.append(math.fsum(p * true_q[info][a] for a, p in probs.items()))
            weights.append(mass / (2 * total))
            deltas.append(expected[0] - expected[1])
    return summarize(deltas, weights)


def run():
    """Measure the true reach of local increases in conditional expected regret."""
    start = time.process_time()
    data = json.loads(SOURCE.read_bytes())
    if data["status"] != "DEVELOPMENT_ONLY" or data["sealed_opponents_touched"] is not False:
        raise ValueError("Expected the public rehearsal")
    game = pyspiel.load_game("leduc_poker", {"players": 2, "suit_isomorphism": True})
    library, opponents = flat.pilot_policies(game, gate.enumerate_game_structure(game)[1])
    if data["library_sha256"] != {k: p.sha256() for k, p in library.items()}:
        raise ValueError("Library changed")
    results = {}
    for name, opponent in opponents.items():
        row = data["opponents"][name]
        if row["policy_sha256"] != opponent.sha256():
            raise ValueError("Opponent changed")
        by_model = {m: decomposition(game, library["self_ref"], opponent, library[m]) for m in row["map_counts"]}
        cells = {
            "00": decomposition(game, library["self_ref"], opponent, opponent),
            "11": weighted_sum((count / data["batches"], by_model[m]) for m, count in row["map_counts"].items()),
        }
        for c, parts in cells.items():
            net = parts["gross_harm"] - parts["gross_benefit"]
            if abs(net - row["scores"][f"D{c}"]) > 1e-9:
                raise ArithmeticError(f"Local-to-global mismatch for {name} cell {c}")
        results[name] = cells
    groups = data["primary_panel"]["family_members"]
    panel = {c: weighted_sum((1 / (len(groups) * len(group)), results[n][c])
                             for group in groups.values() for n in group) for c in ("00", "11")}
    inputs = [__file__, gate.__file__, pilot.__file__, flat.__file__, SOURCE]
    return {
        "status": "DEVELOPMENT_ONLY", "sealed_opponents_touched": False,
        "numpy": np.__version__, "open_spiel": pyspiel.__version__,
        "sha256_lf": {Path(p).name: flat.sha256_lf(p) for p in inputs},
        "mass_sign_tolerance": TOL, "opponents": results, "panel": panel,
        "cpu_seconds": time.process_time() - start,
    }


if __name__ == "__main__":
    flat.write_receipt(run)
