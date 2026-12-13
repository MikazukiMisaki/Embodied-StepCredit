"""Development-only one-decision off-policy selection from logged reference play."""

import json
import math
import platform
import random
import time
from collections import Counter
from pathlib import Path
from statistics import fmean

import numpy as np
import pyspiel

import leduc_closed_loop as loop
import leduc_cpu_gate as gate
import leduc_flat_mc_audit as flat
import leduc_likelihood_audit as likelihood


def logged_hand(game, seat, ref, opponent, rng):
    """Only the generator sees the opponent. Log the player's choices and own return."""
    state = game.new_initial_state()
    decisions = []
    while not state.is_terminal():
        if state.is_chance_node():
            a = gate.sample_chance(rng, state.chance_outcomes())
        else:
            player = state.current_player()
            info = state.information_state_string(player)
            row = (ref if player == seat else opponent).table[info]
            a = gate.sample_action(rng, row)
            if player == seat:
                decisions.append((info, a, row[a]))
        state.apply_action(a)
    return decisions, state.returns()[seat]


def select(hands, baseline, tables):
    """Doubly robust score for deviating at one root then following the logger."""
    scores = dict.fromkeys(tables, 0.0)
    for seat in hands:
        count = sum(len(decisions) for decisions, _ in seat)
        if not count:
            raise ValueError("Seat without decisions")
        for decisions, reward in seat:
            for info, action, propensity in decisions:
                q = baseline[info]
                residual = (reward - q[action]) / propensity
                for name, table in tables.items():
                    row = table[info]
                    prediction = sum(p * q[a] for a, p in row.items())
                    scores[name] += (prediction + row[action] * residual) / (2 * count)
    return max(scores, key=scores.get)


def run():
    """Reuse all rehearsal histories, comparing selectors at matched nominal root budgets."""
    wall, cpu = time.perf_counter(), time.process_time()
    source = json.loads(likelihood.REHEARSAL.read_bytes())
    if source["status"] != "DEVELOPMENT_ONLY" or source["sealed_opponents_touched"] is not False:
        raise ValueError("Expected public rehearsal")
    game = pyspiel.load_game("leduc_poker", {"players": 2, "suit_isomorphism": True})
    _, legal, violations = gate.enumerate_game_structure(game)
    if len(legal) != 288 or violations:
        raise ValueError("Unexpected game structure")
    lib, dev = flat.pilot_policies(game, legal)
    if {m: p.sha256() for m, p in lib.items()} != source["library_sha256"]:
        raise ValueError("Library changed")
    ref = lib["self_ref"]
    start = time.process_time()
    baseline = {}
    for seat in (0, 1):
        baseline.update(gate.compute_exact_reach_and_q(game, seat, ref, ref)[2])
    plans = {m: loop.planning_policies(game, ref, p) for m, p in lib.items()}
    precompute = time.process_time() - start
    groups = source["primary_panel"]["family_members"]
    results = {}
    for n in (96, 384):
        tables = {m: v[n] for m, v in plans.items()}
        rows = {}
        for name, opp in dev.items():
            archived = source["opponents"][name]
            if archived["policy_sha256"] != opp.sha256():
                raise ValueError("Changed opponent")
            choices, timings = [], []
            for b in range(source["batches"]):
                rng = random.Random(loop.stream_seed("leduc-v1", "development", name, b, "history"))
                hands = [[], []]
                for h in range(1, source["hands_per_batch"] + 1):
                    hands[h % 2].append(logged_hand(game, h % 2, ref, opp, rng))
                start = time.perf_counter()
                choices.append(select(hands, baseline, tables))
                timings.append((time.perf_counter() - start) * 1000)
            risk = {m: archived["cells_by_model"][m]["R"]["11"][str(n)] for m in lib}
            chips = {m: loop.exact_closed_loop(game, t, opp) for m, t in tables.items()}
            def metrics(values):
                return {**values, "MAP": fmean(values[m] for m in archived["map_by_batch"]),
                        "DR": fmean(values[m] for m in choices)}
            rows[name] = {"by_batch": choices, "counts": Counter(choices), "risk": metrics(risk),
                          "chips": metrics(chips), "selector_ms_p50_p95": np.percentile(timings, [50, 95]).tolist()}
            if abs(rows[name]["chips"]["MAP"] - archived["scores"][f"expected_chips_{n}"]) > 1e-11:
                raise ArithmeticError("MAP closed-loop mismatch")
        panel = {k: {m: fmean(fmean(rows[o][k][m] for o in family) for family in groups.values())
                     for m in (*lib, "MAP", "DR")} for k in ("risk", "chips")}
        results[n] = {"opponents": rows, "panel": panel}
    inputs = [__file__, gate.__file__, flat.__file__, flat.pilot.__file__, loop.__file__,
              likelihood.__file__, likelihood.REHEARSAL]
    return {
        "status": "DEVELOPMENT_ONLY", "sealed_opponents_touched": False,
        "python": platform.python_version(), "numpy": np.__version__, "open_spiel": pyspiel.__version__,
        "sha256_lf": {Path(p).name: flat.sha256_lf(p) for p in inputs},
        "families": groups, "results": results, "precomputation_cpu_seconds": precompute,
        "cpu_seconds": time.process_time() - cpu, "wall_seconds": time.perf_counter() - wall,
    }


if __name__ == "__main__":
    flat.write_receipt(run)
