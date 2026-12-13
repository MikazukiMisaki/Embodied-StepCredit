"""Check the development extensions using only the standard library."""

import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import fmean, stdev


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
REHEARSAL = RESULTS / "rehearsal_v1_2026-12-13/receipt.json"
DIGESTS = {
    "likelihood_audit": "d43c50d1f53aaf6a4704ef0ead06ee676ffc760bd4e727c8197a94f1b3e52fc3",
    "budget_audit": "2da14ba75591d8a8c381f9ae4e4b21d82f65d797f8c85d453984e149fda69a1c",
    "mixture_audit": "c56968169b67b5dd5bf1aa5131863d5a15aee166fd85f06a182068866cf7cc6c",
    "value_selector": "cb0e9b08b99723a45bd0d03214fec17c682cade8d17503284ab1de20f76341b0",
    "switch_pilot": "e6f295584753b2dece94798958661b59dbae0b0a03c37a896c9bbc5095cd8b7b",
    "tree_pilot": "6d2ccbf7e69345502d73e59a433ab72d9f29a7ae9ec1f8380db94227084ede7f",
    "dice_transfer": "39008e53b2e5f9018bc8d619c9768d9eeb2043e99532df76cc846e5ae3e7b730",
    "budget_selector": "aaf8390094a4495f9f413ed79cbc5889f8773d65a6e7f804a203e2b4336828ca",
    "budget_comparison": "6732ddf488c225e9955f34762baaa0f11583fd2e040b1e58e2f10978e0d2b5e3",
    "search_extension": "0e8866f11dbdf5ec2c6136477a753bcc0730a9309bc75eaab22c4cc920b32105",
    "round_budgets": "fa5c104510796a7e069a0f16a234c6a2241b5a53ae92cd3cfed6fcff1fabc4a4",
    "round_allocation": "9a5dfcceb68a1da3bc70b7a801d3173a90db36aeefb2366caf98fefa02ec6856",
    "replanning": "2db04c2cd2cee941f8fc0f13c4b1e0e8a490850c7b7ca7af772214af538fc8b3",
    "continuation_transfer": "2e819b7d77f79bd608e984f4b70e6c37ac37dd972108871112fce7ee844b8be1",
    "dice_continuation": "75fb51dceed00670a2696e3b37dca97db19006bd5f19c90b01855d218afc96c2",
    "continuation_cells": "c0864147be9b2e5777f30dbaab6aceccfe671c0c838ee6794d63f950452014b3",
    "continuation_seeds": "f22e6c7bdb7b252c51e22253242774df2603652d44b3963fbb157c318193cbf1",
}


def load(name):
    raw = (RESULTS / f"{name}_2026-12-13.json").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != DIGESTS[name]:
        raise ValueError(f"Changed receipt: {name}")
    data = json.loads(raw)
    if data["status"] != "DEVELOPMENT_ONLY" or data["sealed_opponents_touched"] is not False:
        raise ValueError(name)
    for file, digest in data["sha256_lf"].items():
        directory = {".py": "src", ".cpp": "src", ".md": "docs", ".json": "results"}[Path(file).suffix]
        path = ROOT / directory / file
        if file == REHEARSAL.name:
            path = REHEARSAL
        if hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != digest:
            raise ValueError(f"Changed input to {name}: {path}")
    return data


def check(x, y):
    if not math.isclose(x, y, rel_tol=0, abs_tol=1e-10):
        raise ArithmeticError(f"{x} differs from {y}")


def verify_mixture(mix):
    # Reconstruct the symmetric coefficient matrix via polarization of the
    # quadratic at vertices and midpoints, independently of the audit routine.
    endpoints = mix["endpoints"]
    base = endpoints[mix["anchor"]]
    for extra, field in enumerate(("lower_bounds", "next_percent_bounds")):
        f = (mix["max_certified_percent_on_grid"] + extra) / 100
        for key, bound in mix[field].items():
            if key in base["linear"]:
                values = [(1-f)*base["linear"][key] + f*row["linear"][key] for row in endpoints.values()]
            else:
                def point(row):
                    return row["numerators"][key] + row["reach"]

                def polys(v):
                    x, y, r, s = v
                    return x*s + y*r, 2*r*s

                vertices = [[(1-f)*x + f*y for x, y in zip(point(base), point(row))]
                            for row in endpoints.values()]
                values = []
                for left in vertices:
                    for right in vertices:
                        combined = polys([x+y for x, y in zip(left, right)])
                        num, den = (z-x-y for z, x, y in zip(combined, polys(left), polys(right)))
                        if den <= 0:
                            raise ArithmeticError("Invalid denominator")
                        values.append(num / den)
            check(bound, min(values))
    if min(mix["lower_bounds"].values()) <= mix["tolerance"] or min(mix["next_percent_bounds"].values()) >= 0:
        raise ArithmeticError("Mixture boundary changed")


def main():
    likelihood = load("likelihood_audit")["opponents"]
    budget = load("budget_audit")
    if len(likelihood) != 8 or likelihood.keys() != budget["opponents"].keys():
        raise ValueError("Panel mismatch")
    for name, row in likelihood.items():
        models = [m for m in row["greedy_regret"] if m != "slack_mix"]
        for label, metric in (("K4_kl_order", "visible_KL_nats_per_hand"), ("K4_greedy_order", "greedy_regret")):
            if sorted(models, key=row[metric].get) != row[label]:
                raise ValueError(f"Ranking mismatch for {name}")
        case = budget["opponents"][name]
        winner = row["K4_kl_order"][0]
        if case["model"] != winner:
            raise ValueError("Model mismatch")
        for point in case["curve"].values():
            check(point["root_regret"] - row["greedy_regret"][winner], point["loss_vs_greedy"] - point["gain_vs_greedy"])
    verify_mixture(load("mixture_audit"))
    rehearsal = json.loads(REHEARSAL.read_bytes())
    selector = load("value_selector")
    guarded = load("switch_pilot")
    families = rehearsal["primary_panel"]["family_members"]
    for n, result in selector["results"].items():
        rows = result["opponents"]
        for name, row in rows.items():
            original = rehearsal["opponents"][name]
            if Counter(row["by_batch"]) != row["counts"] or len(row["by_batch"]) != rehearsal["batches"]:
                raise ValueError("Missing selections")
            for m, values in original["cells_by_model"].items():
                check(row["risk"][m], values["R"]["11"][n])
            for metric in ("risk", "chips"):
                for label, choices in (("MAP", original["map_by_batch"]), ("DR", row["by_batch"])):
                    check(row[metric][label], fmean(row[metric][m] for m in choices))
        for metric, panel in result["panel"].items():
            for m, value in panel.items():
                check(value, fmean(fmean(rows[o][metric][m] for o in members) for members in families.values()))
        changes = guarded["results"][n]
        for name, row in changes["opponents"].items():
            pairs = list(zip(rehearsal["opponents"][name]["map_by_batch"], rows[name]["by_batch"], strict=True))
            eligible = {str(i) for i, (m, p) in enumerate(pairs) if m != p}
            if eligible != row["gain_se"].keys() or len(eligible) != row["eligible"]:
                raise ValueError("Eligible switch set changed")
            switches = sorted(int(i) for i, (g, se) in row["gain_se"].items() if g > guarded["penalty"] * se)
            if switches != row["switches"]:
                raise ValueError("Switch decision mismatch")
            rate = len(switches) / len(eligible) if eligible else 0.
            for metric in ("risk", "chips"):
                v = rows[name][metric]
                check(row[metric]["guarded"], fmean(v[p if i in switches else m] for i, (m, p) in enumerate(pairs)))
                check(row[metric]["random"], v["MAP"] + rate * (v["DR"] - v["MAP"]))
        for metric, panel in changes["panel"].items():
            for m, value in panel.items():
                check(value, fmean(fmean(changes["opponents"][o][metric][m] for o in group)
                                   for group in families.values()))
    allocation = load("budget_selector")
    low, high = allocation["budgets"]
    rows = allocation["opponents"]
    for row in rows.values():
        batches = row["batches"]
        if len(batches) != 128 or any(n != (low if gain > 0 else high) for _, gain, _, n in batches):
            raise ValueError("Budget rule mismatch")
        check(row["fraction_low"], fmean(n == low for _, _, _, n in batches))
        for key in allocation["panel"]:
            for method, fixed in (("low", low), ("high", high), ("selected", None)):
                check(row[key][method], fmean(row["scores"][m][str(fixed or n)][key] for m, _, _, n in batches))
    rate = fmean(fmean(rows[o]["fraction_low"] for o in group) for group in families.values())
    check(rate, allocation["panel_fraction_low"])
    check(high - rate * (high - low), allocation["panel_mean_nominal_rollouts_per_decision"])
    comparison = load("budget_comparison")
    a, b = comparison["adjacent_budgets"]
    p = comparison["upper_probability"]
    check(a + p * (b-a), allocation["panel_mean_nominal_rollouts_per_decision"])
    for key, panel in allocation["panel"].items():
        for method in ("low", "high", "selected"):
            check(panel[method], fmean(fmean(rows[o][key][method] for o in group) for group in families.values()))
        check(panel["random"], rate * panel["low"] + (1-rate) * panel["high"])
        near = {}
        for name, scores in comparison["scores"].items():
            near[name] = fmean((1-p)*scores[m][str(a)][key] + p*scores[m][str(b)][key]
                               for m, _, _, _ in rows[name]["batches"])
        constant = fmean(fmean(near[o] for o in group) for group in families.values())
        for label, mean in (("random", panel["random"]), ("near_constant", constant)):
            result = comparison["panel"][key][label]
            check(result["mean"], mean)
            check(result["selected_minus_comparator"], panel["selected"] - mean)
    tree = load("tree_pilot")
    for row in tree["opponents"].values():
        check(row["H"], fmean(row["H_replicates"]))
        check(row["H_mc_se"], stdev(row["H_replicates"]) / math.sqrt(tree["repeats"]))
        check(row["H"], row["R11"][-1] - row["R11"][0] - row["R00"][-1] + row["R00"][0])
        if min(c["below_root_uct_decisions"] for c in row["counts_00_11"]) <= 0:
            raise ValueError("Tree did not expand")
    dice = load("dice_transfer")
    for row in dice["opponents"].values():
        for cell, values in row["R"].items():
            check(row["D"][cell], values["960"] - values["60"])
        check(row["H"], row["D"]["11"] - row["D"]["00"])
    search = load("search_extension")
    rounds = load("round_budgets")
    for alg, cells in search["results"].items():
        for cell in cells.values():
            for metric in cell['metrics'].values():
                diffs = metric['paired_deltas']
                check(metric['delta'], fmean(diffs))
                check(metric['delta'], metric['means'][-1] - metric['means'][3])
                check(metric['mc_se'], stdev(diffs)/math.sqrt(search['repeats']))
                for sign, bound in zip((-1, 1), metric['interval'], strict=True):
                    check(bound, metric['delta'] + sign * search['critical_t'] * metric['mc_se'])
        row = rounds['opponents']['handcrafted'][alg]
        check(row['effects']['both']['mean'], cells['11']['metrics']['chips']['delta'])
    rule = load('round_allocation')
    for panel in rule['panels'].values():
        for j in (0, 1):
            check(panel['rule'][j], fmean(rule['opponents'][n]['rule'][j] for n in panel['members']))
        for key in ('constant', 'scheduled', 'HH'):
            comparison = panel[key]
            check(panel['rule'][0] - comparison['chips'], comparison['delta'])
    for row in load('replanning')['scores'].values():
        parts = row['decomposition']
        check(row['delta'], row['closed_loop_chips']['12288'] - row['closed_loop_chips']['768'])
        check(row['delta'], parts['reference_gain'] + parts['reach_shift'] + parts['continuation_shift'])
    transfer = load('continuation_transfer')
    for mode, values in transfer['panel_chips'].items():
        for n, v in values.items():
            check(v, fmean(fmean(transfer['opponents'][o][mode]['closed_loop_chips'][n] for o in family)
                           for family in families.values()))
    for row in transfer['opponents'].values():
        for n, gain in row['aligned_minus_reference'].items():
            check(gain, row['aligned']['closed_loop_chips'][n] - row['reference']['closed_loop_chips'][n])
        for mode in ('reference', 'aligned'):
            values = row[mode]['closed_loop_chips']
            check(row[mode]['delta'], values['12288'] - values['768'])
    for row in load('dice_continuation')['opponents'].values():
        for mode in ('reference', 'aligned'):
            values = row[mode]['values']
            check(row[mode]['delta'], values['960'] - values['60'])
            check(row[mode]['late_delta'], values['3840'] - values['960'])
            check(row[mode]['gap'], row['best_response'] - values['3840'])
    crossed = load('continuation_cells')
    for name, experiment in crossed['opponents'].items():
        for c, row in experiment['cells'].items():
            for mode in ('reference', 'aligned'):
                values = row[mode]['closed_loop_chips']
                check(row[mode]['delta'], values['12288']-values['768'])
                for n, v in values.items():
                    check(row[mode]['gap'][n], transfer['opponents'][name]['best_response']-v)
                    if c == '11':
                        check(v, transfer['opponents'][name][mode]['closed_loop_chips'][n])
    for c, row in crossed['panel']['cells'].items():
        for mode in ('reference', 'aligned'):
            for key in ('closed_loop_chips', 'gap', 'reference_regret'):
                for n, v in row[mode][key].items():
                    check(v, fmean(fmean(crossed['opponents'][o]['cells'][c][mode][key][n] for o in group)
                                   for group in families.values()))
            values = row[mode]['closed_loop_chips']
            check(row[mode]['delta'], values['12288']-values['768'])
    for row in [crossed['panel'], *crossed['opponents'].values()]:
        for c, cell in row['cells'].items():
            check(row['G'][c], cell['aligned']['delta']-cell['reference']['delta'])
        check(row['matched'], row['G']['00'])
        check(row['belief'], row['G']['10']-row['matched'])
        check(row['response'], row['G']['01']-row['matched'])
        check(row['G']['11'], row['matched']+row['belief']+row['response']+row['interaction'])
    for name, row in load('continuation_seeds')['opponents'].items():
        for n, v in row['reference']['values'].items():
            check(v, budget['opponents'][name]['curve'][n]['closed_loop_chips'])
        for mode in ('reference', 'aligned'):
            values = row[mode]['values']
            check(row[mode]['delta'], values['12288']-values['768'])
        check(row['G11'], row['aligned']['delta']-row['reference']['delta'])
    print(f"DEVELOPMENT_ONLY | {len(DIGESTS)} receipts, input digests and derived contrasts verified")


if __name__ == "__main__":
    main()
