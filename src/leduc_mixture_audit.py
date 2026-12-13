"""Sufficient conditions for simultaneous reversals under hidden per-hand mixtures."""

import json
import math
import platform
import time
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
import pyspiel

import leduc_budget_audit as budget
import leduc_closed_loop as loop
import leduc_cpu_gate as gate
import leduc_flat_mc_audit as flat
import leduc_likelihood_audit as likelihood


CURVES = flat.PILOT.parent / "budget_audit_2026-12-13.json"
ANCHOR = "handcrafted"
TOL = 1e-9


def endpoint(game, ref, opponent, tables, kl):
    """All differences are oriented so that positive values support the claim."""
    linear = {f"KL_{m}_minus_uniform": kl[m] - kl["uniform"] for m in tables if m != "uniform"}
    u = tables["uniform"]
    linear["chips_768_minus_12288"] = (loop.exact_closed_loop(game, u[768], opponent)
                                      - loop.exact_closed_loop(game, u[12288], opponent))
    reach = []
    numerators = {f"R_uniform_minus_{m}": [] for m in tables if m != "uniform"}
    numerators.update({"R_12288_minus_768": [], "R_infinity_minus_768": []})
    for seat in (0, 1):
        _, _, q, mass = gate.compute_exact_reach_and_q(game, seat, ref, opponent)
        reach.append(math.fsum(mass.values()))

        def value(table):
            return math.fsum(w * p * q[i][a] for i, w in mass.items() for a, p in table[i].items())

        greedy = value(u["infinity"])
        for m, policies in tables.items():
            if m != "uniform":
                numerators[f"R_uniform_minus_{m}"].append(value(policies["infinity"]) - greedy)
        finite = value(u[768])
        numerators["R_12288_minus_768"].append(finite - value(u[12288]))
        numerators["R_infinity_minus_768"].append(finite - greedy)
    return {"linear": linear, "reach": reach, "numerators": numerators}


def lower_bounds(rows, fraction):
    """Bound each gap over the convex hull of anchor-to-endpoint mixtures."""
    if not 0 <= fraction <= 1:
        raise ValueError("Expected a fraction")
    base = rows[ANCHOR]
    vertices = [row for name, row in rows.items() if name != ANCHOR]

    def mix(x, y):
        return (1 - fraction) * x + fraction * y

    bounds = {k: min(mix(v, row["linear"][k]) for row in vertices)
              for k, v in base["linear"].items()}
    for key, nums in base["numerators"].items():
        # A gap is (A0/B0 + A1/B1)/2. Lower-bound it by the smallest
        # ratio of corresponding symmetrized quadratic coefficients.
        points = [(mix(nums[0], row["numerators"][key][0]), mix(nums[1], row["numerators"][key][1]),
                   mix(base["reach"][0], row["reach"][0]), mix(base["reach"][1], row["reach"][1]))
                  for row in rows.values()]
        if any(min(b, d) <= 0 for _, _, b, d in points):
            raise ArithmeticError("Invalid reach denominator")
        bounds[key] = min((a*d2 + c*b2 + a2*d + c2*b) / (2 * (b*d2 + b2*d))
                          for (a, c, b, d), (a2, c2, b2, d2) in combinations_with_replacement(points, 2))
    for k, v in base["linear"].items():
        bounds[k] = min(bounds[k], v)
    return bounds


def run():
    """Check nested mixture regions at whole percentage points on the CPU gate panel."""
    cpu, wall = time.process_time(), time.perf_counter()
    source = json.loads(budget.SOURCE.read_bytes())
    curves = json.loads(CURVES.read_bytes())
    for data in (source, curves):
        if data["status"] != "DEVELOPMENT_ONLY" or data["sealed_opponents_touched"] is not False:
            raise ValueError("Expected development receipts")
    game = pyspiel.load_game("leduc_poker", {"players": 2, "suit_isomorphism": True})
    _, legal, violations = gate.enumerate_game_structure(game)
    if len(legal) != 288 or violations:
        raise ValueError("Unexpected game structure")
    lib, dev = flat.pilot_policies(game, legal)
    ref = lib["self_ref"]
    tables = {}
    for name, model in lib.items():
        if model.sha256() != source["policy_sha256"][name] or source["minimum_model_Q_gap"][name] <= TOL:
            raise ValueError("Unexpected library or ambiguous maximizer")
        if name == "uniform":
            tables[name] = budget.planner(game, ref, model, {"max_l1_correction": 0., "max_direct_error": 0.})
        else:
            table = {}
            for seat in (0, 1):
                _, _, q, _ = gate.compute_exact_reach_and_q(game, seat, ref, model)
                for info, row in q.items():
                    table[info] = {max(row, key=row.get): 1.0}
            tables[name] = {"infinity": table}

    opponents = {k: dev[k] for k in ("cfr_temp_0.5", "cfr_temp_2.0")}
    for seed in range(101, 106):
        solver = pyspiel.ExternalSamplingMCCFRSolver(game, seed)
        for _ in range(10000):
            solver.run_iteration()
        name = f"mccfr_{seed}"
        opponents[name] = gate.extract_policy_table(name, legal, solver.average_policy(), mix_eps=0.05)
    opponents[ANCHOR] = dev["dev_handcrafted_v1"]
    rows = {}
    for name, opponent in opponents.items():
        archive = source["opponents"][name]
        if opponent.sha256() != archive["policy_sha256"]:
            raise ValueError("Changed endpoint")
        row = endpoint(game, ref, opponent, tables, archive["visible_KL_nats_per_hand"])
        for m in lib:
            if m == "uniform":
                continue
            nums = row["numerators"][f"R_uniform_minus_{m}"]
            gap = sum(a/b for a, b in zip(nums, row["reach"])) / 2
            greedy = archive["greedy_regret"]
            if abs(gap - greedy["uniform"] + greedy[m]) > 1e-11:
                raise ArithmeticError("Greedy contrast mismatch")
        rows[name] = row
    anchor = lower_bounds(rows, 0)
    c = curves["opponents"][ANCHOR]["curve"]
    if (abs(anchor["R_12288_minus_768"] - c["12288"]["root_regret"] + c["768"]["root_regret"]) > 1e-11
            or abs(anchor["chips_768_minus_12288"] - c["768"]["closed_loop_chips"]
                   + c["12288"]["closed_loop_chips"]) > 1e-11):
        raise ArithmeticError("Anchor mismatch")
    bounds = [lower_bounds(rows, i / 100) for i in range(101)]
    stop = next((i for i, b in enumerate(bounds) if min(b.values()) <= TOL), len(bounds))
    inputs = [__file__, gate.__file__, flat.__file__, flat.pilot.__file__, loop.__file__,
              likelihood.__file__, budget.__file__, budget.SOURCE, CURVES]
    return {
        "status": "DEVELOPMENT_ONLY", "sealed_opponents_touched": False,
        "python": platform.python_version(), "numpy": np.__version__, "open_spiel": pyspiel.__version__,
        "sha256_lf": {Path(p).name: flat.sha256_lf(p) for p in inputs},
        "mixture": "Draw one hidden policy independently per hand with fixed weights",
        "anchor": ANCHOR, "endpoints": rows, "tolerance": TOL,
        "max_certified_percent_on_grid": stop - 1 if stop else None,
        "lower_bounds": bounds[stop - 1] if stop else None,
        "next_percent_bounds": bounds[stop] if stop < len(bounds) else None,
        "cpu_seconds": time.process_time() - cpu, "wall_seconds": time.perf_counter() - wall,
    }


if __name__ == "__main__":
    flat.write_receipt(run)
