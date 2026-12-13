#!/usr/bin/env python3
"""Sol B+C Orthogonal Fallback Arm (B) Calibration: Empirical Action-Count Shrinkage.

CPU-only (0 GPU), non-sealed calibration opponents only (same 7 opponents and 8
history-batch seeds as leduc_calibration_pilot.py). Sealed opponents untouched.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import re
import sys
import time
from collections import defaultdict
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pyspiel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leduc_cpu_gate import (
    ACTION_CALL,
    ACTION_FOLD,
    ACTION_RAISE,
    TabularPolicyDict,
    VisibleGameRecord,
    compute_exact_reach_and_q,
    enumerate_game_structure,
    exact_visible_game_marginal_likelihoods,
    extract_policy_table,
    make_biased_policy,
    make_handcrafted_policy,
    make_temp_policy,
    posterior_from_logliks,
    simulate_visible_game,
)
from leduc_calibration_pilot import (
    compute_exact_payoff_pmfs,
    eval_flat_mc_prefixes,
    paired_bootstrap_ci,
    pmf_mean_var,
)

PRIV_STRIP_RE = re.compile(r"\[Private: \d+\]")


def public_context_key(info_state: str) -> str:
    return PRIV_STRIP_RE.sub("[Private: *]", info_state)

def preextract_visible_game_branches(
    game: pyspiel.Game,
    rec: VisibleGameRecord,
) -> List[Tuple[float, List[Tuple[str, Tuple[int, ...], int]]]]:
    opp_seat = 1 - rec.self_seat
    if rec.showdown:
        assert rec.opp_card_if_showdown is not None
        cand_cards = [rec.opp_card_if_showdown]
    else:
        assert rec.opp_card_if_showdown is None, "Hidden-card leakage in non-showdown record!"
        cand_cards = [0, 1, 2]

    branches: List[Tuple[float, List[Tuple[str, Tuple[int, ...], int]]]] = []
    for opp_card in cand_cards:
        st = game.new_initial_state()
        deal = [0, 0]
        deal[rec.self_seat] = rec.self_card
        deal[opp_seat] = opp_card
        chance_prob = 1.0
        valid = True
        for c in deal:
            omap = dict(st.chance_outcomes())
            if c not in omap or omap[c] <= 0.0:
                valid = False
                break
            chance_prob *= omap[c]
            st.apply_action(c)
        if not valid:
            continue

        opp_steps: List[Tuple[str, Tuple[int, ...], int]] = []
        act_idx = 0
        while not st.is_terminal():
            if st.is_chance_node():
                omap = dict(st.chance_outcomes())
                if rec.public_card is None or rec.public_card not in omap or omap[rec.public_card] <= 0.0:
                    valid = False
                    break
                chance_prob *= omap[rec.public_card]
                st.apply_action(rec.public_card)
            else:
                if act_idx >= len(rec.actions):
                    valid = False
                    break
                pl, a = rec.actions[act_idx]
                act_idx += 1
                if st.current_player() != pl:
                    valid = False
                    break
                legal = tuple(st.legal_actions())
                if a not in legal:
                    valid = False
                    break
                if pl == opp_seat:
                    opp_steps.append((st.information_state_string(pl), legal, a))
                st.apply_action(a)
        if valid and act_idx == len(rec.actions):
            branches.append((chance_prob, opp_steps))
    assert len(branches) >= 1
    return branches

def blend_library_prior(
    name: str,
    lib_models: Sequence[TabularPolicyDict],
    weights: Sequence[float],
    legal_by_infoset: Mapping[str, Tuple[int, ...]],
) -> TabularPolicyDict:
    table: Dict[str, Dict[int, float]] = {}
    for info, legal in legal_by_infoset.items():
        row = {a: 0.0 for a in legal}
        for w, m in zip(weights, lib_models):
            pm = m.probs(info, legal)
            for a in legal:
                row[a] += w * pm[a]
        s = sum(row.values())
        table[info] = {a: row[a] / s for a in legal}
    return TabularPolicyDict(name, table)


def fit_em_shrinkage(
    name: str,
    batch_branches: Sequence[Sequence[Tuple[float, Sequence[Tuple[str, Tuple[int, ...], int]]]]],
    prior_policy: TabularPolicyDict,
    legal_by_infoset: Mapping[str, Tuple[int, ...]],
    kappa: float,
    em_steps: int = 3,
    hierarchical: bool = False,
) -> TabularPolicyDict:
    cur = prior_policy
    for _ in range(em_steps):
        counts_info: Dict[str, Dict[int, float]] = defaultdict(lambda: defaultdict(float))
        counts_pub: Dict[str, Dict[int, float]] = defaultdict(lambda: defaultdict(float))
        for branches in batch_branches:
            b_weights = []
            for ch_p, steps in branches:
                op_p = 1.0
                for info, legal, a in steps:
                    op_p *= cur.probs(info, legal)[a]
                b_weights.append(ch_p * op_p)
            z = sum(b_weights)
            resps = [w / z for w in b_weights] if z > 0.0 else [1.0 / len(branches)] * len(branches)
            for r, (_, steps) in zip(resps, branches):
                if r <= 0.0:
                    continue
                for info, _legal, a in steps:
                    counts_info[info][a] += r
                    if hierarchical:
                        counts_pub[public_context_key(info)][a] += r

        new_table: Dict[str, Dict[int, float]] = {}
        for info, legal in legal_by_infoset.items():
            p0 = prior_policy.probs(info, legal)
            if hierarchical:
                cp = counts_pub.get(public_context_key(info))
                if cp:
                    n_pub = sum(cp.get(a, 0.0) for a in legal)
                    base_prior = {a: (cp.get(a, 0.0) + kappa * p0[a]) / (n_pub + kappa) for a in legal}
                else:
                    base_prior = p0
            else:
                base_prior = p0
            ci = counts_info.get(info)
            if ci:
                n_i = sum(ci.get(a, 0.0) for a in legal)
                row = {a: (ci.get(a, 0.0) + kappa * base_prior[a]) / (n_i + kappa) for a in legal}
            else:
                row = dict(base_prior)
            s = sum(row.values())
            new_table[info] = {a: row[a] / s for a in legal}
        cur = TabularPolicyDict(name, new_table)
    return cur

def eval_single_policy_metrics(
    game: pyspiel.Game,
    self_ref: TabularPolicyDict,
    est_pol: TabularPolicyDict,
    true_q: Mapping[int, Mapping[str, Mapping[int, float]]],
    true_reach: Mapping[int, Mapping[str, float]],
    budgets: Sequence[int],
    n_repeats: int,
    rng: np.random.Generator,
) -> Tuple[float, Dict[int, float]]:
    exact_seat_regs = []
    mc_seat_regs = {n: [] for n in budgets}
    for seat in (0, 1):
        _, est_b, est_q, _ = compute_exact_reach_and_q(game, seat, self_ref, est_pol)
        est_pmf = compute_exact_payoff_pmfs(seat, est_b, self_ref, est_pol)
        reach = true_reach[seat]
        tot_r = sum(reach.values())
        ex_sum = 0.0
        mc_sum = {n: 0.0 for n in budgets}
        for info, r in reach.items():
            w = r / tot_r
            qt = true_q[seat][info]
            qe = est_q[info]
            best_t = max(qt.values())
            best_a_e = max(sorted(qe.keys()), key=lambda a: qe[a])
            ex_sum += w * (best_t - qt[best_a_e])
            res_n = eval_flat_mc_prefixes(est_pmf[info], qt, budgets, n_repeats, rng)
            for n in budgets:
                mc_sum[n] += w * res_n[n]
        exact_seat_regs.append(ex_sum)
        for n in budgets:
            mc_seat_regs[n].append(mc_sum[n])
    return float(np.mean(exact_seat_regs)), {n: float(np.mean(mc_seat_regs[n])) for n in budgets}

def main() -> None:
    t0 = time.perf_counter()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    game = pyspiel.load_game("leduc_poker", {"players": 2, "suit_isomorphism": True})
    infosets_iso, legal_iso, inv = enumerate_game_structure(game)
    assert len(infosets_iso[0]) + len(infosets_iso[1]) == 288 and not inv

    cfr = pyspiel.CFRSolver(game)
    for _ in range(1000):
        cfr.evaluate_and_update_policy()
    cfr_avg = cfr.average_policy()
    cfr_raw_tab = extract_policy_table("cfr_1000_raw", legal_iso, pyspiel_policy=cfr_avg, mix_eps=0.0)
    self_ref = extract_policy_table("self_ref", legal_iso, pyspiel_policy=cfr_avg, mix_eps=0.05)

    lib_models = [
        extract_policy_table("uniform", legal_iso, fn=lambda _i, l: {a: 1.0 / len(l) for a in l}),
        make_biased_policy("call_biased", ACTION_CALL, legal_iso),
        make_biased_policy("raise_biased", ACTION_RAISE, legal_iso),
        self_ref,
    ]
    lib_by_name = {m.name: m for m in lib_models}

    mc1 = pyspiel.ExternalSamplingMCCFRSolver(game, 1)
    for _ in range(10000):
        mc1.run_iteration()
    dev_mccfr_1 = extract_policy_table("dev_mccfr_1", legal_iso, pyspiel_policy=mc1.average_policy(), mix_eps=0.05)
    dev_fold_biased = extract_policy_table(
        "dev_fold_biased",
        legal_iso,
        fn=lambda _i, l: {a: (0.30 / len(l)) + (0.70 if a == ACTION_FOLD else 0.0) for a in l} if ACTION_FOLD in l else {a: 1.0 / len(l) for a in l},
        mix_eps=0.05,
    )
    dev_handcrafted_v1 = make_handcrafted_policy(legal_iso)

    opponents: List[Tuple[str, str, TabularPolicyDict]] = [
        ("call_biased", "in_library_control", lib_by_name["call_biased"]),
        ("raise_biased", "in_library_control", lib_by_name["raise_biased"]),
        ("cfr_temp_0.5", "calibration_ool", make_temp_policy("cfr_temp_0.5", cfr_raw_tab, 0.5, legal_iso)),
        ("cfr_temp_2.0", "calibration_ool", make_temp_policy("cfr_temp_2.0", cfr_raw_tab, 2.0, legal_iso)),
        ("dev_fold_biased", "dev_ool", dev_fold_biased),
        ("dev_mccfr_1", "dev_ool", dev_mccfr_1),
        ("dev_handcrafted_v1", "dev_ool_downgraded", dev_handcrafted_v1),
    ]

    # Configs: (label, prior_kind, kappa, em_steps, hierarchical)
    configs = [
        ("MAP_baseline", "map", 0.0, 0, False),
        ("B_info_map_k2", "map", 2.0, 3, False),
        ("B_info_map_k5", "map", 5.0, 3, False),
        ("B_info_map_k10", "map", 10.0, 3, False),
        ("B_info_map_k20", "map", 20.0, 3, False),
        ("B_info_b4_k2", "beta4", 2.0, 3, False),
        ("B_info_b4_k5", "beta4", 5.0, 3, False),
        ("B_info_b4_k10", "beta4", 10.0, 3, False),
        ("B_info_b4_k20", "beta4", 20.0, 3, False),
        ("B_info_b4_k5_em1", "beta4", 5.0, 1, False),
        ("B_info_uni_k5", "uniform", 5.0, 3, False),
        ("B_hier_map_k5", "map", 5.0, 3, True),
        ("B_hier_b4_k5", "beta4", 5.0, 3, True),
        ("B_hier_b4_k10", "beta4", 10.0, 3, True),
    ]
    n_batches = 8
    n_repeats = 8
    budgets = (24, 96, 384)
    results_by_opp: Dict[str, object] = {}

    for opp_idx, (opp_name, opp_group, opp_pol) in enumerate(opponents):
        true_b, true_q, true_reach, pmf_00 = {}, {}, {}, {}
        for seat in (0, 1):
            _, b, q, rm = compute_exact_reach_and_q(game, seat, self_ref, opp_pol)
            true_b[seat], true_q[seat], true_reach[seat] = b, q, rm
            pmf_00[seat] = compute_exact_payoff_pmfs(seat, b, self_ref, opp_pol)

        oracle_regs = {n: [] for n in budgets}
        cfg_exact: Dict[str, List[float]] = {c[0]: [] for c in configs}
        cfg_mc: Dict[str, Dict[int, List[float]]] = {c[0]: {n: [] for n in budgets} for c in configs}

        for batch_id in range(n_batches):
            hist_rng = random.Random(202612130 + opp_idx * 10000 + batch_id * 100)
            base_sim_seed = 912612130 + opp_idx * 10000 + batch_id * 100

            rng00 = np.random.default_rng(base_sim_seed)
            s_tot00 = {n: [] for n in budgets}
            for seat in (0, 1):
                reach = true_reach[seat]
                tot_r = sum(reach.values())
                acc = {n: 0.0 for n in budgets}
                for info, r in reach.items():
                    res_n = eval_flat_mc_prefixes(pmf_00[seat][info], true_q[seat][info], budgets, n_repeats, rng00)
                    w = r / tot_r
                    for n in budgets:
                        acc[n] += w * res_n[n]
                for n in budgets:
                    s_tot00[n].append(acc[n])
            for n in budgets:
                oracle_regs[n].append(float(np.mean(s_tot00[n])))

            cum_ll = [0.0] * 4
            batch_branches = []
            for g_idx in range(1, 257):
                rec = simulate_visible_game(game, g_idx % 2, self_ref, opp_pol, hist_rng)
                liks = exact_visible_game_marginal_likelihoods(game, rec, lib_models)
                for m_idx, lik in enumerate(liks):
                    cum_ll[m_idx] += math.log(max(lik, 1e-300))
                batch_branches.append(preextract_visible_game_branches(game, rec))
            w_std = posterior_from_logliks(cum_ll, eta=1.0)
            map_pol = lib_models[int(np.argmax(w_std))]
            w_b4 = posterior_from_logliks(cum_ll, eta=4.0 / 256.0)
            b4_pol = blend_library_prior("prior_b4", lib_models, w_b4, legal_iso)
            priors = {"map": map_pol, "beta4": b4_pol, "uniform": lib_models[0]}

            for cname, pkind, kappa, em_steps, hier in configs:
                if em_steps == 0:
                    est_pol = priors[pkind]
                else:
                    est_pol = fit_em_shrinkage(cname, batch_branches, priors[pkind], legal_iso, kappa, em_steps, hier)
                rng_arm = np.random.default_rng(base_sim_seed + 1000)
                ex_r, mc_r = eval_single_policy_metrics(game, self_ref, est_pol, true_q, true_reach, budgets, n_repeats, rng_arm)
                cfg_exact[cname].append(ex_r)
                for n in budgets:
                    cfg_mc[cname][n].append(mc_r[n])

        d00 = [oracle_regs[384][i] - oracle_regs[24][i] for i in range(n_batches)]
        map96 = cfg_mc["MAP_baseline"][96]
        opp_cfg_summary = {}
        for cname, _, _, _, _ in configs:
            r24, r96, r384 = cfg_mc[cname][24], cfg_mc[cname][96], cfg_mc[cname][384]
            d11 = [r384[i] - r24[i] for i in range(n_batches)]
            h_vec = [d11[i] - d00[i] for i in range(n_batches)]
            diff96 = [r96[i] - map96[i] for i in range(n_batches)]
            opp_cfg_summary[cname] = {
                "exact_regret_mean": round(float(np.mean(cfg_exact[cname])), 6),
                "R24_mean": round(float(np.mean(r24)), 6),
                "R96": paired_bootstrap_ci(r96),
                "R384_mean": round(float(np.mean(r384)), 6),
                "D11": paired_bootstrap_ci(d11),
                "H_D11_minus_D00": paired_bootstrap_ci(h_vec),
                "diff_N96_vs_MAP": paired_bootstrap_ci(diff96),
            }

        results_by_opp[opp_name] = {
            "group": opp_group,
            "oracle00_N24": round(float(np.mean(oracle_regs[24])), 6),
            "oracle00_N96": round(float(np.mean(oracle_regs[96])), 6),
            "oracle00_N384": round(float(np.mean(oracle_regs[384])), 6),
            "D00_mean": round(float(np.mean(d00)), 6),
            "configs": opp_cfg_summary,
        }
    # Cross-opponent panel summaries (ALL_7, OOL_5, NAT_OOL_4, IN_LIB_2)
    panels = {
        "ALL_7": [o[0] for o in opponents],
        "OOL_5": [o[0] for o in opponents if o[1] != "in_library_control"],
        "NAT_OOL_4": ["cfr_temp_0.5", "cfr_temp_2.0", "dev_mccfr_1", "dev_handcrafted_v1"],
        "IN_LIB_2": ["call_biased", "raise_biased"],
    }
    panel_summary: Dict[str, object] = {}
    for pname, names in panels.items():
        map_n96_mean = float(np.mean([results_by_opp[k]["configs"]["MAP_baseline"]["R96"]["mean"] for k in names]))
        ora_n96_mean = float(np.mean([results_by_opp[k]["oracle00_N96"] for k in names]))
        p_cfgs = {}
        for cname, _, _, _, _ in configs:
            ex_m = float(np.mean([results_by_opp[k]["configs"][cname]["exact_regret_mean"] for k in names]))
            n96_m = float(np.mean([results_by_opp[k]["configs"][cname]["R96"]["mean"] for k in names]))
            h_m = float(np.mean([results_by_opp[k]["configs"][cname]["H_D11_minus_D00"]["mean"] for k in names]))
            abs_red = map_n96_mean - n96_m
            rel_red = (abs_red / map_n96_mean) if map_n96_mean > 0 else 0.0
            p_cfgs[cname] = {
                "exact_mean": round(ex_m, 6),
                "N96_mean": round(n96_m, 6),
                "abs_reduction_vs_MAP": round(abs_red, 6),
                "rel_reduction_vs_MAP_pct": round(100.0 * rel_red, 2),
                "H_mean": round(h_m, 6),
                "meets_10pct_and_001_gate": bool(rel_red >= 0.10 and abs_red >= 0.01),
            }
        panel_summary[pname] = {
            "oracle00_N96_mean": round(ora_n96_mean, 6),
            "MAP_N96_mean": round(map_n96_mean, 6),
            "configs": p_cfgs,
        }

    total_wall_s = time.perf_counter() - t0
    script_sha256 = hashlib.sha256(open(__file__, "rb").read()).hexdigest()
    receipt = {
        "status": "CALIBRATION_ONLY_NOT_CONFIRMATORY",
        "arm": "orthogonal_fallback_B_empirical_shrinkage",
        "sealed_opponents_touched": False,
        "provenance": {
            "script": os.path.basename(__file__),
            "script_sha256": script_sha256,
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "game": str(game),
            "n_batches": n_batches,
            "n_repeats": n_repeats,
            "budgets": list(budgets),
            "total_wall_sec": round(total_wall_s, 3),
        },
        "panel_summary": panel_summary,
        "opponents": results_by_opp,
    }
    out_path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/shrinkage_calibration_2026-12-13.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2, ensure_ascii=False)

    print(f"WROTE SHRINKAGE RECEIPT: {out_path} ({total_wall_s:.2f}s)")
    for pname in ("OOL_5", "NAT_OOL_4", "IN_LIB_2", "ALL_7"):
        ps = panel_summary[pname]
        print(f"\n=== PANEL {pname} (Oracle00_N96={ps['oracle00_N96_mean']:.4f}, MAP_N96={ps['MAP_N96_mean']:.4f}) ===")
        print(f"{'Config':<18} | {'Exact':<7} | {'N96':<7} | {'dN96(MAP-C)':<11} | {'Rel%':<7} | {'H_mean':<8} | {'Gate(>=10%&.01)'}")
        print("-" * 86)
        for cname, cv in ps["configs"].items():
            print(
                f"{cname:<18} | {cv['exact_mean']:.4f}  | {cv['N96_mean']:.4f}  "
                f"| {cv['abs_reduction_vs_MAP']:+.4f}     | {cv['rel_reduction_vs_MAP_pct']:+6.2f}% "
                f"| {cv['H_mean']:+.4f}  | {cv['meets_10pct_and_001_gate']}"
            )


if __name__ == "__main__":
    main()
