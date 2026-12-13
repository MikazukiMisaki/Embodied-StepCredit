"""Common computation for the public rehearsal and the independent panel."""

import math
from collections import Counter, defaultdict
from statistics import fmean

import leduc_closed_loop as loop
import leduc_flat_mc_audit as flat
import leduc_history_precision as history
import leduc_leaf_check as leaf


PAIRS = 64
METRICS = ("H", "belief", "response", "interaction")


def summarize_opponent(game, ref, library, tables, name, opponent, phase):
    key = ("leduc-v1", phase, name)
    models = list(library.values())
    selected = [
        history.fit_map(game, ref, models, opponent, loop.stream_seed(*key, b, "history"))
        for b in range(history.BATCHES)
    ]
    counts = Counter(selected)
    cells = {m: flat.four_cells(game, ref, opponent, policy) for m, policy in library.items()}
    if name in library and any(cells[name][k] != 0 for k in METRICS):
        raise ArithmeticError("In-library identity control failed")
    # The per-batch MAP indexes one immutable row of the four-cell table.
    scores = {k: fmean(cells[m][k] for m in selected) for k in METRICS}
    for c in flat.CELLS:
        for n in flat.BUDGETS:
            scores[f"R{c}_{n}"] = fmean(cells[m]["R"][c][n] for m in selected)
    for c in flat.CELLS:
        scores[f"D{c}"] = fmean(cells[m]["D"][c] for m in selected)

    exact = {0: loop.exact_closed_loop(game, ref.table, opponent)}
    for n in flat.BUDGETS:
        exact[n] = sum(
            count * loop.exact_closed_loop(game, tables[m][n], opponent) for m, count in counts.items()
        ) / len(selected)
    totals = defaultdict(Counter)
    batch_chips = []
    for b, m in enumerate(selected):
        batch = loop.paired_batch(game, ref, opponent, tables[m], (*key, b), PAIRS)
        batch_chips.append([batch[n]["chips"] for n in (0, *flat.BUDGETS)])
        for n, row in batch.items():
            if row["completed"] != row["attempted"] or row["attempted"] != 2 * PAIRS:
                raise ArithmeticError("Incomplete deal pair")
            if row["fallbacks"] or row["equivalent_rollouts"] > n * 4 * row["attempted"]:
                raise ArithmeticError("Unexpected cap usage")
            totals[n].update(row)
    for n in exact:
        scores[f"chips_{n}"] = totals[n]["chips"] / totals[n]["attempted"]
        scores[f"expected_chips_{n}"] = exact[n]
    for prefix in ("chips", "expected_chips"):
        scores[f"{prefix}_change"] = scores[f"{prefix}_384"] - scores[f"{prefix}_24"]
    return {
        "policy_sha256": opponent.sha256(),
        "map_by_batch": selected,
        "map_counts": counts,
        "cells_by_model": cells,
        "scores": scores,
        "closed_loop_totals": dict(totals),
        "batch_chips_ref_24_96_384": batch_chips,
    }


def aggregate(rows, families):
    """Average within families first. The interval conditions on the panel."""
    names = [name for group in families.values() for name in group]
    if len(names) != len(set(names)) or not set(names) <= rows.keys():
        raise ValueError("Each study opponent must occur in exactly one family")
    keys = rows[names[0]]["scores"]

    def average(items):
        return {k: fmean(row[k] for row in items) for k in keys}

    means = {f: average([rows[n]["scores"] for n in group]) for f, group in families.items()}
    estimate = average(list(means.values()))
    excluded = {f: average([row for key, row in means.items() if key != f]) for f in means}
    squares = lower = upper = 0.0
    for group in families.values():
        weight = 1 / (len(families) * len(group))
        for name in group:
            row = rows[name]
            contrasts = [c["H"] for c in row["cells_by_model"].values()]
            lower += weight * min(contrasts)
            upper += weight * max(contrasts)
            squares += (weight * (max(contrasts) - min(contrasts))) ** 2 / len(row["map_by_batch"])
    radius = math.sqrt(math.log(40) * squares / 2)
    return {
        "family_members": families,
        "family_means": means,
        "leave_one_family_out": excluded,
        "estimate": estimate,
        "H_hoeffding_95": [estimate["H"] - radius, estimate["H"] + radius],
        "H_single_model_bounds": [lower, upper],
    }


def evaluate(game, library, opponents, families, phase):
    ref = library["self_ref"]
    policies = {**library, **opponents}
    checks = {name: leaf.verify(game, ref, pol) for name, pol in policies.items()}
    tables = {m: loop.planning_policies(game, ref, pol) for m, pol in library.items()}
    rows = {}
    for name, opponent in opponents.items():
        rows[name] = summarize_opponent(game, ref, library, tables, name, opponent, phase)
    return {
        "batches": history.BATCHES,
        "hands_per_batch": history.HANDS,
        "deal_pairs_per_batch": PAIRS,
        "library_sha256": {m: p.sha256() for m, p in library.items()},
        "leaf_checks": checks,
        "opponents": rows,
        "primary_panel": aggregate(rows, families),
    }
