"""Paired hand-level uncertainty penalty on a proposed change from MAP."""

import json
import math
import platform
import random
import time
from pathlib import Path
from statistics import fmean, stdev

import numpy as np
import pyspiel

import leduc_closed_loop as loop
import leduc_cpu_gate as gate
import leduc_flat_mc_audit as flat
import leduc_likelihood_audit as likelihood
import leduc_value_selector as selector


DR = flat.PILOT.parent / "value_selector_2026-12-13.json"
PENALTY = 2.0


def contrast(hands, baseline, proposed, current):
    """Seat-balanced ratio difference and linearized SE, clustering by hand."""
    gain = variance = 0.
    for seat in hands:
        totals, counts = [], []
        for decisions, reward in seat:
            total = 0.
            for info, a, propensity in decisions:
                q, p, b = baseline[info], proposed[info], current[info]
                total += sum((p[x] - b[x]) * v for x, v in q.items())
                total += (p[a] - b[a]) * (reward - q[a]) / propensity
            totals.append(total)
            counts.append(len(decisions))
        if len(seat) < 2 or not sum(counts):
            raise ValueError("Need replicated hands with decisions in each seat")
        ratio = math.fsum(totals) / sum(counts)
        residuals = [y - ratio * k for y, k in zip(totals, counts)]
        gain += ratio / 2
        variance += (stdev(residuals) / fmean(counts)) ** 2 / (4 * len(seat))
    return gain, math.sqrt(variance)


def evaluate(values, pairs, switched):
    """Random gate integrates uniform subsets of equal size among eligible batches."""
    before = fmean(values[m] for m, _ in pairs)
    changes = [values[p] - values[m] for m, p in pairs if m != p]
    random_change = len(switched) * fmean(changes) if changes else 0.
    return {"MAP": before, "DR": fmean(values[p] for _, p in pairs),
            "guarded": fmean(values[p if i in switched else m] for i, (m, p) in enumerate(pairs)),
            "random": before + random_change / len(pairs)}


def run():
    """Replay development batches with a two-SE heuristic, conditional on archived proposals."""
    cpu, wall = time.process_time(), time.perf_counter()
    source = json.loads(likelihood.REHEARSAL.read_bytes())
    dr = json.loads(DR.read_bytes())
    for data in (source, dr):
        if data["status"] != "DEVELOPMENT_ONLY" or data["sealed_opponents_touched"] is not False:
            raise ValueError("Expected development inputs")
    game = pyspiel.load_game("leduc_poker", {"players": 2, "suit_isomorphism": True})
    _, legal, violations = gate.enumerate_game_structure(game)
    if len(legal) != 288 or violations:
        raise ValueError("Unexpected game structure")
    lib, dev = flat.pilot_policies(game, legal)
    ref = lib["self_ref"]
    if source["library_sha256"] != {m: p.sha256() for m, p in lib.items()}:
        raise ValueError("Library changed")
    baseline = {}
    for seat in (0, 1):
        baseline.update(gate.compute_exact_reach_and_q(game, seat, ref, ref)[2])
    plans = {m: loop.planning_policies(game, ref, p) for m, p in lib.items()}
    results = {n: {"opponents": {}} for n in (96, 384)}
    for name, opponent in dev.items():
        row = source["opponents"][name]
        if row["policy_sha256"] != opponent.sha256():
            raise ValueError("Changed development opponent")
        logs = []
        for b in range(source["batches"]):
            rng = random.Random(loop.stream_seed("leduc-v1", "development", name, b, "history"))
            hands = [[], []]
            for h in range(1, source["hands_per_batch"] + 1):
                hands[h % 2].append(selector.logged_hand(game, h % 2, ref, opponent, rng))
            logs.append(hands)
        for n, result in results.items():
            record = dr["results"][str(n)]["opponents"][name]
            tables = {m: plans[m][n] for m in lib}
            pairs = list(zip(row["map_by_batch"], record["by_batch"], strict=True))
            diagnostics, switched, timings = {}, set(), []
            for b, ((old, new), hands) in enumerate(zip(pairs, logs, strict=True)):
                if selector.select(hands, baseline, tables) != new:
                    raise ValueError("Logged proposal mismatch")
                if new == old:
                    continue
                start = time.perf_counter()
                gain, se = contrast(hands, baseline, tables[new], tables[old])
                timings.append((time.perf_counter() - start) * 1000)
                diagnostics[b] = [gain, se]
                if gain > PENALTY * se:
                    switched.add(b)
            result["opponents"][name] = {
                "eligible": len(diagnostics), "switches": sorted(switched), "gain_se": diagnostics,
                "extra_ms_p50_p95_when_eligible": np.percentile(timings, [50, 95]).tolist() if timings else [],
                **{key: evaluate(record[key], pairs, switched) for key in ("risk", "chips")},
            }
    for result in results.values():
        rows = result["opponents"]
        for group, members in dr["families"].items():
            result[group] = {key: {m: fmean(rows[o][key][m] for o in members)
                                   for m in ("MAP", "DR", "guarded", "random")} for key in ("risk", "chips")}
        result["panel"] = {key: {m: fmean(result[g][key][m] for g in dr["families"])
                                 for m in ("MAP", "DR", "guarded", "random")} for key in ("risk", "chips")}
    inputs = [__file__, gate.__file__, flat.__file__, flat.pilot.__file__, loop.__file__,
              likelihood.__file__, selector.__file__, DR, likelihood.REHEARSAL]
    return {
        "status": "DEVELOPMENT_ONLY", "sealed_opponents_touched": False,
        "python": platform.python_version(), "numpy": np.__version__, "open_spiel": pyspiel.__version__,
        "sha256_lf": {Path(p).name: flat.sha256_lf(p) for p in inputs},
        "penalty": PENALTY, "batches": source["batches"], "results": results,
        "cpu_seconds": time.process_time() - cpu, "wall_seconds": time.perf_counter() - wall,
    }


if __name__ == "__main__":
    flat.write_receipt(run)
