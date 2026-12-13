"""Root-sampled UCT with shared ego information sets, public Leduc pilot."""

import json
import math
import platform
import random
import time
from bisect import bisect_right
from itertools import accumulate
from pathlib import Path

import numpy as np
import pyspiel

import leduc_closed_loop as loop
import leduc_cpu_gate as gate
import leduc_flat_mc_audit as flat
import leduc_ucb_sensitivity as ucb


REPEATS = 32


def compile_tree(game, seat, ref, opponent):
    """Cache generative transitions. Only ego information strings index UCT statistics."""
    nodes = {}

    def visit(state):
        if state.is_terminal():
            return state.returns()[seat]
        info = None
        if state.is_chance_node():
            row = dict(state.chance_outcomes())
        else:
            player = state.current_player()
            key = state.information_state_string(player)
            row = (ref if player == seat else opponent).table[key]
            if player == seat:
                info = key
        children = tuple(visit(state.child(a)) for a in row)
        node = (info, tuple(accumulate(row.values()))[:-1], children)
        nodes[tuple(state.history())] = node
        return node

    visit(game.new_initial_state())
    return nodes


def search(roots, cdf, actions, seed):
    rng = random.Random(seed)
    stats, recommendations = {}, []
    below_root = transitions = 0
    for t in range(1, max(flat.BUDGETS) + 1):
        state = roots[bisect_right(cdf, rng.random())]
        path = []
        expanded = False
        while isinstance(state, tuple):
            info, thresholds, children = state
            if info is None or expanded:
                j = bisect_right(thresholds, rng.random())
            else:
                if info not in stats:
                    order = list(range(len(children)))
                    rng.shuffle(order)
                    stats[info] = (order, [0] * len(order), [0.] * len(order))
                    expanded = True
                order, counts, sums = stats[info]
                visits = sum(counts)
                if visits < len(order):
                    j = order[visits]
                else:
                    log = math.log(visits + 1)
                    j = max(order, key=lambda a: sums[a] / (26 * counts[a]) + 0.5 * math.sqrt(log / counts[a]))
                if path:
                    below_root += 1
                path.append((counts, sums, j))
            state = children[j]
            transitions += 1
        for counts, sums, j in path:
            counts[j] += 1
            sums[j] += state
        if t in flat.BUDGETS:
            order, counts, sums = stats[roots[0][0]]
            if sum(counts) != t or min(counts) == 0:
                raise ArithmeticError("Root visit accounting failed")
            recommendations.append(actions[max(order, key=lambda a: sums[a] / counts[a])])
    return recommendations, below_root, transitions


def compare(game, ref, opponent, model, name):
    scores = np.zeros((2, len(flat.BUDGETS), REPEATS))
    counters = []
    for c, simulator in enumerate((opponent, model)):
        below = steps = 0
        for seat in (0, 1):
            _, _, q, reach = gate.compute_exact_reach_and_q(game, seat, ref, opponent)
            _, belief, _, _ = gate.compute_exact_reach_and_q(game, seat, ref, simulator)
            nodes = compile_tree(game, seat, ref, simulator)
            total = math.fsum(reach.values())
            for info, r in reach.items():
                roots = [nodes[tuple(s.history())] for s, _ in belief[info]]
                cdf = tuple(accumulate(w for _, w in belief[info]))[:-1]
                actions = list(ref.table[info])
                if any(node[0] != info for node in roots) or set(actions) != q[info].keys():
                    raise ValueError("Root information set mismatch")
                for j in range(REPEATS):
                    key = loop.stream_seed("tree-dev-v1", name, seat, info, j)
                    choices, hits, count = search(roots, cdf, actions, key)
                    below += hits
                    steps += count
                    for i, a in enumerate(choices):
                        scores[c, i, j] += r * (max(q[info].values()) - q[info][a]) / (2 * total)
        if below <= 0:
            raise ArithmeticError("No below-root UCT decisions")
        counters.append({"below_root_uct_decisions": below, "transitions": steps})
    if opponent.sha256() == model.sha256() and not np.array_equal(scores[0], scores[1]):
        raise ArithmeticError("Matched control failed")
    return {**ucb.summary(scores), "counts_00_11": counters}


def run():
    """Evaluate a full tree policy against the hand-written opponent and a matched control."""
    cpu, wall = time.process_time(), time.perf_counter()
    source = json.loads(ucb.INPUT.read_bytes())
    if source["status"] != "DEVELOPMENT_ONLY" or source["sealed_opponents_touched"] is not False:
        raise ValueError("Expected public rehearsal")
    game = pyspiel.load_game("leduc_poker", {"players": 2, "suit_isomorphism": True})
    _, legal, violations = gate.enumerate_game_structure(game)
    if len(legal) != 288 or violations:
        raise ValueError("Unexpected game structure")
    library, dev = flat.pilot_policies(game, legal)
    if source["library_sha256"] != {m: p.sha256() for m, p in library.items()}:
        raise ValueError("Library drift")
    rows = {}
    for name in ("dev_handcrafted_v1", "call_biased"):
        archived = source["opponents"][name]
        model, = archived["map_counts"]
        if dev[name].sha256() != archived["policy_sha256"] or archived["map_counts"][model] != source["batches"]:
            raise ValueError("Policy or MAP changed")
        rows[name] = {"model": model, **compare(game, library["self_ref"], dev[name], library[model], name)}
    inputs = [__file__, gate.__file__, flat.__file__, flat.pilot.__file__, loop.__file__, ucb.__file__, ucb.INPUT]
    return {
        "status": "DEVELOPMENT_ONLY", "sealed_opponents_touched": False,
        "python": platform.python_version(), "numpy": np.__version__, "open_spiel": pyspiel.__version__,
        "sha256_lf": {Path(p).name: flat.sha256_lf(p) for p in inputs},
        "repeats": REPEATS, "budgets": flat.BUDGETS, "opponents": rows,
        "cpu_seconds": time.process_time() - cpu, "wall_seconds": time.perf_counter() - wall,
    }


if __name__ == "__main__":
    flat.write_receipt(run)
