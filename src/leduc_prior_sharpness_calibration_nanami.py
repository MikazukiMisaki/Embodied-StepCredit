#!/usr/bin/env python3
"""Local Windows CPU Calibration: Prior Sharpness (beta) x Shrinkage (kappa) Sweep.

100% local CPU-only (0 GPU), non-sealed opponents only (`sealed_opponents_touched = False`).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import pyspiel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leduc_cpu_gate import (
    ACTION_CALL,
    ACTION_FOLD,
    ACTION_RAISE,
    TabularPolicyDict,
    compute_exact_reach_and_q,
    enumerate_game_structure,
    exact_visible_game_marginal_likelihoods,
    extract_policy_table,
    make_biased_policy,
    make_handcrafted_policy,
    make_temp_policy,
    normalized_entropy,
    posterior_from_logliks,
    simulate_visible_game,
)
from leduc_calibration_pilot import (
    compute_exact_payoff_pmfs,
    eval_flat_mc_prefixes,
    paired_bootstrap_ci,
)
from leduc_shrinkage_em_nanami import (
    blend_library_prior,
    eval_single_policy_metrics,
    fit_em_shrinkage,
    preextract_visible_game_branches,
)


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
        fn=lambda _i, l: {a: (0.30 / len(l)) + (0.70 if a == ACTION_FOLD else 0.0) for a in l}
        if ACTION_FOLD in l
        else {a: 1.0 / len(l) for a in l},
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

    betas = (4.0, 6.0, 8.0, 10.0, 12.0, 16.0)
    kappas = (2.0, 5.0)
    configs: List[Tuple[str, str, float, int]] = [("MAP_baseline", "map", 0.0, 0)]
    for b in betas:
        for k in kappas:
            configs.append((f"B_b{int(b)}_k{int(k)}", f"b{int(b)}", k, 3))
    configs.append(("B_map_k2", "map", 2.0, 3))
    configs.append(("B_map_k5", "map", 5.0, 3))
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
        beta_entropy: Dict[str, List[float]] = {f"b{int(b)}": [] for b in betas}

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
            priors: Dict[str, TabularPolicyDict] = {"map": lib_models[int(np.argmax(w_std))]}
            for b in betas:
                wb = posterior_from_logliks(cum_ll, eta=b / 256.0)
                key = f"b{int(b)}"
                beta_entropy[key].append(normalized_entropy(wb))
                priors[key] = blend_library_prior(f"prior_{key}", lib_models, wb, legal_iso)

            for cname, pkind, kappa, em_steps in configs:
                if em_steps == 0:
                    est_pol = priors[pkind]
                else:
                    est_pol = fit_em_shrinkage(cname, batch_branches, priors[pkind], legal_iso, kappa, em_steps, False)
                rng_arm = np.random.default_rng(base_sim_seed + 1000)
                ex_r, mc_r = eval_single_policy_metrics(game, self_ref, est_pol, true_q, true_reach, budgets, n_repeats, rng_arm)
                cfg_exact[cname].append(ex_r)
                for n in budgets:
                    cfg_mc[cname][n].append(mc_r[n])

        d00 = [oracle_regs[384][i] - oracle_regs[24][i] for i in range(n_batches)]
        map96 = cfg_mc["MAP_baseline"][96]
        opp_cfg_summary = {}
        for cname, _, _, _ in configs:
            r24, r96, r384 = cfg_mc[cname][24], cfg_mc[cname][96], cfg_mc[cname][384]
            d11 = [r384[i] - r24[i] for i in range(n_batches)]
            h_vec = [d11[i] - d00[i] for i in range(n_batches)]
            diff96 = [r96[i] - map96[i] for i in range(n_batches)]
            opp_cfg_summary[cname] = {
                "exact_regret_mean": round(float(np.mean(cfg_exact[cname])), 6),
                "R24_mean": round(float(np.mean(r24)), 6),
                "R96": paired_bootstrap_ci(r96),
                "R384_mean": round(float(np.mean(r384)), 6),
                "H_D11_minus_D00": paired_bootstrap_ci(h_vec),
                "diff_N96_vs_MAP": paired_bootstrap_ci(diff96),
            }

        results_by_opp[opp_name] = {
            "group": opp_group,
            "oracle00_N96": round(float(np.mean(oracle_regs[96])), 6),
            "prior_norm_entropy_mean": {k: round(float(np.mean(v)), 4) for k, v in beta_entropy.items()},
            "configs": opp_cfg_summary,
        }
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
        for cname, _, _, _ in configs:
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
        "arm": "prior_sharpness_sweep_flat_em3",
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
            "betas": list(betas),
            "kappas": list(kappas),
            "total_wall_sec": round(total_wall_s, 3),
        },
        "panel_summary": panel_summary,
        "opponents": results_by_opp,
    }
    out_path = sys.argv[1]
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2, ensure_ascii=False)

    print(f"WROTE RECEIPT: {out_path} ({total_wall_s:.2f}s) | SHA256={hashlib.sha256(open(out_path,'rb').read()).hexdigest()}")
    print(f"\n{'Config':<14} | {'OOL_5%':<8} | {'NAT4%':<8} | {'IN2_d96':<8} | {'mccfr_1 d96 [95% CI]':<28} | {'handcr d96 [95% CI]':<28} | {'TRIPLE_GREEN'}")
    print("-" * 116)
    for cname, _, _, _ in configs:
        p5 = panel_summary["OOL_5"]["configs"][cname]
        p4 = panel_summary["NAT_OOL_4"]["configs"][cname]
        pi = panel_summary["IN_LIB_2"]["configs"][cname]
        mc = results_by_opp["dev_mccfr_1"]["configs"][cname]["diff_N96_vs_MAP"]
        hc = results_by_opp["dev_handcrafted_v1"]["configs"][cname]["diff_N96_vs_MAP"]
        no_mc_reg = mc["ci95_lo"] <= 0.0
        triple = bool(p5["meets_10pct_and_001_gate"] and p4["meets_10pct_and_001_gate"] and no_mc_reg)
        mc_s = f"{mc['mean']:+.4f} [{mc['ci95_lo']:+.4f},{mc['ci95_hi']:+.4f}]"
        hc_s = f"{hc['mean']:+.4f} [{hc['ci95_lo']:+.4f},{hc['ci95_hi']:+.4f}]"
        print(
            f"{cname:<14} | {p5['rel_reduction_vs_MAP_pct']:+6.2f}%  | {p4['rel_reduction_vs_MAP_pct']:+6.2f}%  "
            f"| {-pi['abs_reduction_vs_MAP']:+.4f}  | {mc_s:<28} | {hc_s:<28} | {triple}"
        )


if __name__ == "__main__":
    main()
