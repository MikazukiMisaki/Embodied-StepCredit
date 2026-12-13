#!/usr/bin/env python3
"""Sol B+C Orthogonal Fallback Arm (B): Empirical Action-Count Shrinkage Calibration.

CPU-only (0 GPU), non-sealed opponents only (sealed_opponents_touched = False).
Uses the exact same 7 non-sealed calibration/dev opponents and exact same T=256
history RNG streams as `leduc_calibration_pilot.py` so every comparison against
MAP_N96 and O(1/T) tempering is strictly paired.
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
from leduc_calibration_pilot import (
    compute_exact_payoff_pmfs,
    eval_exact_mixture_regret,
    eval_finite_n96_aggregation,
    paired_bootstrap_ci,
)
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

OPP_INFO_RE = re.compile(
    r"\[Observer: (\d+)\]\[Private: (\d+)\]\[Round (\d+)\].*?"
    r"(?:\[Public: (\d+)\])?"
)


def infoset_context_key(info: str, legal: Tuple[int, ...]) -> Tuple[int, int, int, int]:
    """Coarse observable context bucket for 2-level hierarchical shrinkage:
    (round, facing_bet, has_pair, private_card_rank).
    """
    m = OPP_INFO_RE.search(info)
    if m is None:
        return (0, int(ACTION_FOLD in legal), 0, -1)
    priv = int(m.group(2))
    rnd = int(m.group(3))
    pub = int(m.group(4)) if m.group(4) is not None else -1
    facing_bet = int(ACTION_FOLD in legal)
    has_pair = int(pub >= 0 and priv == pub)
    return (rnd, facing_bet, has_pair, priv)

def accumulate_visible_opp_action_counts(
    game: pyspiel.Game,
    records: Sequence[VisibleGameRecord],
    prior_policy: TabularPolicyDict,
    showdown_only: bool = False,
) -> Tuple[Dict[str, Dict[int, float]], Dict[str, float]]:
    """Accumulate opponent action counts from visible history without leaking hidden cards."""
    counts: Dict[str, Dict[int, float]] = defaultdict(lambda: defaultdict(float))
    n_showdowns = 0
    n_non_showdowns = 0

    for rec in records:
        opp_seat = 1 - rec.self_seat
        if rec.showdown and rec.opp_card_if_showdown is not None:
            n_showdowns += 1
            cand_cards = [rec.opp_card_if_showdown]
        else:
            n_non_showdowns += 1
            if showdown_only:
                continue
            cand_cards = [0, 1, 2]

        card_paths: List[Tuple[float, List[Tuple[str, int]]]] = []
        total_w = 0.0
        for opp_c in cand_cards:
            cards = [0, 0]
            cards[rec.self_seat] = rec.self_card
            cards[opp_seat] = opp_c
            st = game.new_initial_state()
            prob = 1.0
            valid = True
            for p_idx in (0, 1):
                cmap = dict(st.chance_outcomes())
                c_val = cards[p_idx]
                if c_val not in cmap or cmap[c_val] <= 0.0:
                    valid = False
                    break
                prob *= cmap[c_val]
                st.apply_action(c_val)
            if not valid:
                continue

            visited: List[Tuple[str, int]] = []
            for pl, act in rec.actions:
                if st.is_chance_node():
                    if rec.public_card is None:
                        valid = False
                        break
                    cmap = dict(st.chance_outcomes())
                    if rec.public_card not in cmap or cmap[rec.public_card] <= 0.0:
                        valid = False
                        break
                    prob *= cmap[rec.public_card]
                    st.apply_action(rec.public_card)
                if st.is_terminal() or st.current_player() != pl:
                    valid = False
                    break
                legal = st.legal_actions()
                if act not in legal:
                    valid = False
                    break
                if pl == opp_seat:
                    info = st.information_state_string(opp_seat)
                    prob *= prior_policy.probs(info, legal).get(act, 0.0)
                    visited.append((info, act))
                st.apply_action(act)

            if valid and prob > 0.0:
                card_paths.append((prob, visited))
                total_w += prob

        if total_w > 0.0:
            for prob, visited in card_paths:
                gamma = prob / total_w
                for info, act in visited:
                    counts[info][act] += gamma

    diag = {
        "n_games": float(len(records)),
        "n_showdowns": float(n_showdowns),
        "n_non_showdowns": float(n_non_showdowns),
        "total_opp_obs": float(sum(sum(d.values()) for d in counts.values())),
        "visited_infosets": float(len(counts)),
    }
    return counts, diag

def make_library_mixture_policy(
    name: str,
    lib_models: Sequence[TabularPolicyDict],
    weights: Sequence[float],
    legal_by_infoset: Mapping[str, Tuple[int, ...]],
) -> TabularPolicyDict:
    table: Dict[str, Dict[int, float]] = {}
    for info, legal in legal_by_infoset.items():
        probs = {a: 0.0 for a in legal}
        for m, w in zip(lib_models, weights):
            if w <= 0.0:
                continue
            mp = m.probs(info, legal)
            for a in legal:
                probs[a] += w * mp[a]
        s = sum(probs.values())
        table[info] = {a: probs[a] / s for a in legal} if s > 0.0 else {a: 1.0 / len(legal) for a in legal}
    return TabularPolicyDict(name, table)


def build_shrunk_single_policy(
    name: str,
    legal_by_infoset: Mapping[str, Tuple[int, ...]],
    prior_policy: TabularPolicyDict,
    counts: Mapping[str, Mapping[int, float]],
    kappa_info: float,
    kappa_ctx: float | None = None,
    uniform_floor_eps: float = 0.01,
) -> TabularPolicyDict:
    """Empirical Bayes shrinkage of empirical action counts toward prior_policy.

    - If kappa_ctx is None: 1-level flat Dirichlet shrinkage per infoset:
        pi_hat(a | I) = (n(I, a) + kappa_info * pi_0(a | I)) / (N(I) + kappa_info)
    - If kappa_ctx is not None: 2-level hierarchical shrinkage pooling by
      (round, facing_bet, has_pair, private_card_rank) before infoset shrinkage.
    """
    ctx_counts: Dict[Tuple[int, int, int, int], Dict[int, float]] = defaultdict(lambda: defaultdict(float))
    if kappa_ctx is not None:
        for info, legal in legal_by_infoset.items():
            ck = infoset_context_key(info, legal)
            ic = counts.get(info, {})
            for a in legal:
                ctx_counts[ck][a] += float(ic.get(a, 0.0))

    table: Dict[str, Dict[int, float]] = {}
    for info, legal in legal_by_infoset.items():
        p0 = prior_policy.probs(info, legal)
        if kappa_ctx is not None:
            ck = infoset_context_key(info, legal)
            cc = ctx_counts[ck]
            n_ctx = sum(cc.get(a, 0.0) for a in legal)
            base_prior = {
                a: (cc.get(a, 0.0) + kappa_ctx * p0[a]) / (n_ctx + kappa_ctx)
                for a in legal
            }
        else:
            base_prior = {a: p0[a] for a in legal}

        ic = counts.get(info, {})
        n_info = sum(float(ic.get(a, 0.0)) for a in legal)
        raw = {
            a: (float(ic.get(a, 0.0)) + kappa_info * base_prior[a]) / (n_info + kappa_info)
            for a in legal
        }
        u = 1.0 / len(legal)
        blended = {a: (1.0 - uniform_floor_eps) * raw[a] + uniform_floor_eps * u for a in legal}
        s = sum(blended.values())
        table[info] = {a: blended[a] / s for a in legal}
    return TabularPolicyDict(name, table)

def eval_single_fused_policy(
    game: pyspiel.Game,
    self_ref: TabularPolicyDict,
    fused_pol: TabularPolicyDict,
    true_q: Mapping[int, Mapping[str, Mapping[int, float]]],
    true_reach: Mapping[int, Mapping[str, float]],
    sim_rng: np.random.Generator,
    n_budget: int = 96,
    n_repeats: int = 4,
) -> Tuple[float, float]:
    """Return (exact_regret, finite_N96_regret) using 100% of N=96 budget on fused_pol."""
    est_b, est_q, est_pmf = {}, {}, {}
    for seat in (0, 1):
        _, b, q, _ = compute_exact_reach_and_q(game, seat, self_ref, fused_pol)
        est_b[seat], est_q[seat] = b, q
        est_pmf[seat] = compute_exact_payoff_pmfs(seat, b, self_ref, fused_pol)
    ex_reg = eval_exact_mixture_regret(true_q, true_reach, [est_q], [1.0], "weighted_q")
    n96_reg = eval_finite_n96_aggregation(
        true_q, true_reach, [est_pmf], [1.0], "weighted_q", n_budget, n_repeats, sim_rng
    )
    return ex_reg, n96_reg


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
    uniform_pol = extract_policy_table("uniform", legal_iso, fn=lambda _i, l: {a: 1.0 / len(l) for a in l})

    lib_models = [
        uniform_pol,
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

    # Strictly non-sealed calibration/dev opponents ONLY (sealed_opponents_touched = False)
    opponents: List[Tuple[str, str, TabularPolicyDict]] = [
        ("call_biased", "in_library_control", lib_by_name["call_biased"]),
        ("raise_biased", "in_library_control", lib_by_name["raise_biased"]),
        ("cfr_temp_0.5", "calibration_ool", make_temp_policy("cfr_temp_0.5", cfr_raw_tab, 0.5, legal_iso)),
        ("cfr_temp_2.0", "calibration_ool", make_temp_policy("cfr_temp_2.0", cfr_raw_tab, 2.0, legal_iso)),
        ("dev_fold_biased", "dev_ool", dev_fold_biased),
        ("dev_mccfr_1", "dev_ool", dev_mccfr_1),
        ("dev_handcrafted_v1", "dev_ool_downgraded", dev_handcrafted_v1),
    ]
    # Pre-registered candidate configurations for Arm (B) calibration (all output a SINGLE fused policy):
    # (arm_id, prior_source, kappa_info, kappa_ctx, showdown_only)
    arms: List[Tuple[str, str, float, float | None, bool]] = [
        ("B1_beta4_flat_k5", "beta4_lib", 5.0, None, False),
        ("B1_beta4_flat_k10", "beta4_lib", 10.0, None, False),
        ("B2_beta4_hier_k2_c5", "beta4_lib", 2.0, 5.0, False),
        ("B2_beta4_hier_k4_c10", "beta4_lib", 4.0, 10.0, False),
        ("B2_beta4_hier_k2_c5_sdonly", "beta4_lib", 2.0, 5.0, True),
        ("B2_selfref_hier_k2_c5", "self_ref", 2.0, 5.0, False),
        ("B2_unif_hier_k2_c5", "uniform", 2.0, 5.0, False),
    ]

    with open("D:/Repositories/Embodied-StepCredit/results/calibration_pilot_2026-12-13.json", "r", encoding="utf-8") as f:
        pilot_ref = json.load(f)

    n_batches = 8
    results_by_opp: Dict[str, object] = {}

    for opp_idx, (opp_name, opp_group, opp_pol) in enumerate(opponents):
        true_q, true_reach = {}, {}
        for seat in (0, 1):
            _, _, q, rm = compute_exact_reach_and_q(game, seat, self_ref, opp_pol)
            true_q[seat], true_reach[seat] = q, rm

        arm_metrics = {a[0]: {"exact": [], "n96": [], "obs": [], "visited": []} for a in arms}
        for batch_id in range(n_batches):
            # Bit-for-bit identical history stream as leduc_calibration_pilot.py
            hist_rng = random.Random(202612130 + opp_idx * 10000 + batch_id * 100)
            sim_rng_base = 952612130 + opp_idx * 10000 + batch_id * 100

            records: List[VisibleGameRecord] = []
            cum_ll = [0.0] * 4
            for g_idx in range(1, 257):
                rec = simulate_visible_game(game, g_idx % 2, self_ref, opp_pol, hist_rng)
                records.append(rec)
                liks = exact_visible_game_marginal_likelihoods(game, rec, lib_models)
                for m_idx, lik in enumerate(liks):
                    cum_ll[m_idx] += math.log(max(lik, 1e-300))

            w_beta4 = posterior_from_logliks(cum_ll, eta=4.0 / 256.0)
            beta4_prior = make_library_mixture_policy("beta4_prior", lib_models, w_beta4, legal_iso)

            # Precompute counts once per prior_source & showdown_only mode
            counts_cache: Dict[Tuple[str, bool], Tuple[Dict[str, Dict[int, float]], Dict[str, float]]] = {}
            for _, p_src, _, _, sd_only in arms:
                key = (p_src, sd_only)
                if key not in counts_cache:
                    p_pol = beta4_prior if p_src == "beta4_lib" else (self_ref if p_src == "self_ref" else uniform_pol)
                    counts_cache[key] = accumulate_visible_opp_action_counts(game, records, p_pol, showdown_only=sd_only)

            for a_idx, (arm_id, p_src, k_info, k_ctx, sd_only) in enumerate(arms):
                p_pol = beta4_prior if p_src == "beta4_lib" else (self_ref if p_src == "self_ref" else uniform_pol)
                cnts, diag = counts_cache[(p_src, sd_only)]
                fused = build_shrunk_single_policy(arm_id, legal_iso, p_pol, cnts, k_info, k_ctx)
                sim_rng = np.random.default_rng(sim_rng_base + a_idx)
                ex_r, n96_r = eval_single_fused_policy(game, self_ref, fused, true_q, true_reach, sim_rng)
                arm_metrics[arm_id]["exact"].append(ex_r)
                arm_metrics[arm_id]["n96"].append(n96_r)
                arm_metrics[arm_id]["obs"].append(diag["total_opp_obs"])
                arm_metrics[arm_id]["visited"].append(diag["visited_infosets"])
        ref_pb = pilot_ref["opponents"][opp_name]["part_b_remedy_T256"]
        results_by_opp[opp_name] = {
            "group": opp_group,
            "oracle_00_N96": ref_pb["oracle_00_N96"],
            "map_N96": ref_pb["map_N96"],
            "beta4_wQ_exact": ref_pb["o_inv_T_betas"]["4.0"]["exact_weighted_q"],
            "beta4_wQ_N96": ref_pb["o_inv_T_betas"]["4.0"]["N96_weighted_q"],
            "arms": {
                arm_id: {
                    "exact_regret_mean": round(float(np.mean(arm_metrics[arm_id]["exact"])), 6),
                    "N96_regret_mean": round(float(np.mean(arm_metrics[arm_id]["n96"])), 6),
                    "N96_regret_ci": paired_bootstrap_ci(arm_metrics[arm_id]["n96"]),
                    "mean_opp_obs": round(float(np.mean(arm_metrics[arm_id]["obs"])), 1),
                    "mean_visited_infosets": round(float(np.mean(arm_metrics[arm_id]["visited"])), 1),
                }
                for arm_id, _, _, _, _ in arms
            },
        }

    nat_ool = ("cfr_temp_0.5", "cfr_temp_2.0", "dev_mccfr_1", "dev_handcrafted_v1")
    ool_5 = ("cfr_temp_0.5", "cfr_temp_2.0", "dev_fold_biased", "dev_mccfr_1", "dev_handcrafted_v1")
    in_lib = ("call_biased", "raise_biased")
    all_7 = tuple(o[0] for o in opponents)

    def panel_avg(names: Sequence[str], arm_id: str, field: str) -> float:
        return round(float(np.mean([results_by_opp[n]["arms"][arm_id][field] for n in names])), 6)

    def ref_avg(names: Sequence[str], field: str) -> float:
        return round(float(np.mean([results_by_opp[n][field] for n in names])), 6)
    panel_summary = {}
    for pname, pnames in (("NAT_OOL_4", nat_ool), ("OOL_5", ool_5), ("IN_LIB_2", in_lib), ("ALL_7", all_7)):
        base_map = ref_avg(pnames, "map_N96")
        base_b4 = ref_avg(pnames, "beta4_wQ_N96")
        oracle_00 = ref_avg(pnames, "oracle_00_N96")
        arm_rows = {}
        for arm_id, _, _, _, _ in arms:
            n96 = panel_avg(pnames, arm_id, "N96_regret_mean")
            ex = panel_avg(pnames, arm_id, "exact_regret_mean")
            diff_map = round(base_map - n96, 6)
            rel_map = round((base_map - n96) / max(base_map, 1e-12), 4)
            diff_b4 = round(base_b4 - n96, 6)
            rel_b4 = round((base_b4 - n96) / max(base_b4, 1e-12), 4)
            passed_gate = bool(diff_map >= 0.01 and rel_map >= 0.10 and diff_b4 >= 0.01 and rel_b4 >= 0.10)
            arm_rows[arm_id] = {
                "exact_regret": ex,
                "N96_regret": n96,
                "gain_vs_MAP96": diff_map,
                "rel_gain_vs_MAP96": rel_map,
                "gain_vs_beta4_wQ96": diff_b4,
                "rel_gain_vs_beta4_wQ96": rel_b4,
                "passes_10pct_and_001_gate": passed_gate,
            }
        panel_summary[pname] = {
            "oracle_00_N96": oracle_00,
            "MAP_N96": base_map,
            "beta4_wQ_N96": base_b4,
            "arms": arm_rows,
        }

    total_wall_s = time.perf_counter() - t0
    script_sha256 = hashlib.sha256(open(__file__, "rb").read()).hexdigest()
    receipt = {
        "status": "CALIBRATION_ONLY_NOT_CONFIRMATORY",
        "sealed_opponents_touched": False,
        "provenance": {
            "script": os.path.basename(__file__),
            "script_sha256": script_sha256,
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "game": str(game),
            "n_batches": n_batches,
            "total_wall_sec": round(total_wall_s, 3),
        },
        "panel_summary": panel_summary,
        "opponents": results_by_opp,
    }
    out_path = sys.argv[1] if len(sys.argv) > 1 else "D:/Repositories/Embodied-StepCredit/results/shrinkage_calibration_2026-12-13.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2, ensure_ascii=False)
    print(f"WROTE ARM (B) RECEIPT: {out_path} ({total_wall_s:.2f}s)")
    for pname in ("NAT_OOL_4", "OOL_5", "IN_LIB_2", "ALL_7"):
        ps = panel_summary[pname]
        print(f"\n=== PANEL {pname} (Oracle00={ps['oracle_00_N96']:.4f} | MAP96={ps['MAP_N96']:.4f} | beta4_wQ96={ps['beta4_wQ_N96']:.4f}) ===")
        for arm_id, r in ps["arms"].items():
            print(f"  {arm_id:<28} | ex={r['exact_regret']:.4f} | N96={r['N96_regret']:.4f} | vsMAP={r['gain_vs_MAP96']:+.4f} ({r['rel_gain_vs_MAP96']*100:+.1f}%) | vsB4={r['gain_vs_beta4_wQ96']:+.4f} ({r['rel_gain_vs_beta4_wQ96']*100:+.1f}%) | GATE={r['passes_10pct_and_001_gate']}")


if __name__ == "__main__":
    main()