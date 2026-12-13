#!/usr/bin/env python3
"""Sol B+C Single Confirmatory Evaluation on Frozen Sealed Opponents (CPU-only, 0 GPU).

Executes the single pre-registered confirmatory run (`sealed_test_run_count = 1`) on two
never-before-evaluated sealed opponent families:
  1. `mccfr_ext_family`: Independent OpenSpiel ExternalSamplingMCCFRSolver (10,000 iters,
     seeds 201..205) + 5% uniform mix (reported per-seed and as one family mean).
  2. `heuristic_family`: Blind-written independent 5-tier hand-rank & pot-odds rule
     policy (`sealed_heuristic_v2`) + 5% uniform mix.
Pre-registered candidate method (`B1_beta4_flat_k5`):
  Single fused policy formed by flat per-infoset empirical action-count shrinkage (kappa=5.0,
  uniform floor eps=0.01) toward the beta=4 tempered 4-model library prior on T=256 visible
  history games, allocating 100% of N=96 rollouts to the single fused model.
"""

from __future__ import annotations

import json
import math
import os
import platform
import random
import re
import sys
import time
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pyspiel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leduc_calibration_pilot import (
    compute_exact_payoff_pmfs,
    eval_exact_mixture_regret,
    eval_flat_mc_prefixes,
    eval_finite_n96_aggregation,
    paired_bootstrap_ci,
    sample_pmf_vec,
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
    has_future_opp_action,
    make_biased_policy,
    posterior_from_logliks,
    rollout_from_belief,
    simulate_visible_game,
)
from leduc_shrinkage_calibration import (
    accumulate_visible_opp_action_counts,
    build_shrunk_single_policy,
    eval_single_fused_policy,
    make_library_mixture_policy,
)

SEALED_INFO_RE = re.compile(
    r"\[Observer: (\d+)\]\[Private: (\d+)\]\[Round (\d+)\].*?"
    r"(?:\[Public: (\d+)\])?\[Round1: ([^\]]*)\]\[Round2: ([^\]]*)\]"
)

def make_sealed_heuristic_v2(legal_by_infoset: Mapping[str, Tuple[int, ...]]) -> TabularPolicyDict:
    """Blind-written independent 5-tier hand-rank & pot-odds rule policy (v2) + 5% uniform."""
    def fn(info: str, legal: Sequence[int]) -> Dict[int, float]:
        m = SEALED_INFO_RE.search(info)
        assert m is not None, f"Parse fail: {info}"
        priv, rnd = int(m.group(2)), int(m.group(3))
        pub = int(m.group(4)) if m.group(4) is not None else None
        r1 = [int(x) for x in m.group(5).split()] if m.group(5).strip() else []
        r2 = [int(x) for x in m.group(6).split()] if m.group(6).strip() else []
        cur = r1 if rnd == 1 else r2
        facing_bet = ACTION_FOLD in legal
        raises = cur.count(ACTION_RAISE)

        if pub is not None and priv == pub:
            tier = 4
        elif priv == 2:
            tier = 3
        elif priv == 1 and (pub is None or pub == 0):
            tier = 2
        elif priv == 1:
            tier = 1
        else:
            tier = 0

        if tier == 4:
            pref = {ACTION_RAISE: 0.90, ACTION_CALL: 0.10, ACTION_FOLD: 0.0}
        elif tier == 3:
            if not facing_bet:
                pref = {ACTION_RAISE: 0.55 if rnd == 1 else 0.75, ACTION_CALL: 0.45 if rnd == 1 else 0.25, ACTION_FOLD: 0.0}
            elif raises >= 2:
                pref = {ACTION_RAISE: 0.10, ACTION_CALL: 0.80, ACTION_FOLD: 0.10}
            else:
                pref = {ACTION_RAISE: 0.40, ACTION_CALL: 0.55, ACTION_FOLD: 0.05}
        elif tier == 2:
            if not facing_bet:
                pref = {ACTION_RAISE: 0.30, ACTION_CALL: 0.70, ACTION_FOLD: 0.0}
            elif raises >= 2:
                pref = {ACTION_RAISE: 0.0, ACTION_CALL: 0.20, ACTION_FOLD: 0.80}
            else:
                pref = {ACTION_RAISE: 0.20, ACTION_CALL: 0.55, ACTION_FOLD: 0.25}
        elif tier == 1:
            if not facing_bet:
                pref = {ACTION_RAISE: 0.10, ACTION_CALL: 0.90, ACTION_FOLD: 0.0}
            else:
                pref = {ACTION_RAISE: 0.0, ACTION_CALL: 0.30 if raises == 1 else 0.10, ACTION_FOLD: 0.70 if raises == 1 else 0.90}
        else:
            if not facing_bet:
                pref = {ACTION_RAISE: 0.28 if rnd == 2 and len(cur) == 0 else 0.12, ACTION_CALL: 0.72 if rnd == 2 and len(cur) == 0 else 0.88, ACTION_FOLD: 0.0}
            else:
                pref = {ACTION_RAISE: 0.12 if (rnd == 1 and raises == 1) else 0.0, ACTION_CALL: 0.08, ACTION_FOLD: 0.80 if (rnd == 1 and raises == 1) else 0.92}

        raw = {a: pref.get(a, 0.0) for a in legal}
        s = sum(raw.values())
        return {a: raw[a] / s for a in legal} if s > 0.0 else {a: 1.0 / len(legal) for a in legal}

    return extract_policy_table("sealed_heuristic_v2", legal_by_infoset, fn=fn, mix_eps=0.05)

def evaluate_four_cell_for_opponent(
    game: pyspiel.Game,
    self_ref: TabularPolicyDict,
    true_opp: TabularPolicyDict,
    misspec_opp: TabularPolicyDict,
    n_grid: Tuple[int, ...] = (24, 96, 384),
    n_repeats: int = 16,
    rng_seed: int = 77777,
) -> Dict[str, object]:
    """Four-cell (00, 10, 01, 11) decomposition at N in {24, 96, 384}, seat-equal-weighted."""
    rng = np.random.default_rng(rng_seed)
    cells = ("00", "10", "01", "11")
    seat_cell_n = {s: {c: {n: 0.0 for n in n_grid} for c in cells} for s in (0, 1)}
    seat_ctrl_n = {s: {c: {n: 0.0 for n in n_grid} for c in ("00", "01")} for s in (0, 1)}
    misrank_fracs: List[float] = []

    for seat in (0, 1):
        _, bel_0, q_0, reach_0 = compute_exact_reach_and_q(game, seat, self_ref, true_opp)
        _, bel_1, q_1, _ = compute_exact_reach_and_q(game, seat, self_ref, misspec_opp)
        pmfs = {
            "00": compute_exact_payoff_pmfs(seat, bel_0, self_ref, true_opp),
            "10": compute_exact_payoff_pmfs(seat, bel_1, self_ref, true_opp),
            "01": compute_exact_payoff_pmfs(seat, bel_0, self_ref, misspec_opp),
            "11": compute_exact_payoff_pmfs(seat, bel_1, self_ref, misspec_opp),
        }
        tot_r = sum(reach_0.values())
        misrank_r = 0.0
        for info, r in reach_0.items():
            if r <= 1e-15:
                continue
            w_norm = r / tot_r
            q0_map, q1_map = q_0[info], q_1[info]
            acts = sorted(q0_map.keys())
            if len(acts) >= 2:
                if max(acts, key=lambda a: (q0_map[a], -a)) != max(acts, key=lambda a: (q1_map[a], -a)):
                    misrank_r += w_norm
            fut_opp = any(has_future_opp_action(st, seat) for st, _ in bel_0[info])
            for c in cells:
                regs = eval_flat_mc_prefixes(pmfs[c][info], q0_map, n_grid, n_repeats, rng)
                for n in n_grid:
                    seat_cell_n[seat][c][n] += w_norm * regs[n]
                    if not fut_opp and c in ("00", "01"):
                        seat_ctrl_n[seat][c][n] += w_norm * regs[n]
        misrank_fracs.append(misrank_r)

    cell_n = {
        c: {n: round(0.5 * (seat_cell_n[0][c][n] + seat_cell_n[1][c][n]), 6) for n in n_grid}
        for c in cells
    }
    d_cell = {c: round(cell_n[c][384] - cell_n[c][24], 6) for c in cells}
    h_val = round(d_cell["11"] - d_cell["00"], 6)
    d_bel = round(d_cell["10"] - d_cell["00"], 6)
    d_resp = round(d_cell["01"] - d_cell["00"], 6)
    ctrl_diff = round(
        max(
            abs(0.5 * (seat_ctrl_n[0]["01"][n] + seat_ctrl_n[1]["01"][n])
                - 0.5 * (seat_ctrl_n[0]["00"][n] + seat_ctrl_n[1]["00"][n]))
            for n in n_grid
        ),
        9,
    )
    return {
        "R_by_cell": {c: {str(n): cell_n[c][n] for n in n_grid} for c in cells},
        "D_384_minus_24": d_cell,
        "H_D11_minus_D00": h_val,
        "belief_component": d_bel,
        "response_component": d_resp,
        "interaction": round(h_val - d_bel - d_resp, 6),
        "misranking_reach_frac": round(float(np.mean(misrank_fracs)), 6),
        "no_future_opp_control_max_diff": ctrl_diff,
    }

def play_closed_loop_paired_batch(
    game: pyspiel.Game,
    self_ref: TabularPolicyDict,
    true_opp: TabularPolicyDict,
    method_specs: Mapping[str, Sequence[Tuple[float, Dict[int, Mapping[str, Mapping[int, Tuple[np.ndarray, np.ndarray]]]]]]],
    n_deal_pairs: int = 64,
    rollouts_per_decision: int = 96,
    max_rollouts_per_game: int = 576,
    rng_seed: int = 90001,
) -> Dict[str, Dict[str, float]]:
    """Seat-swapped paired closed-loop game evaluation (chips/game, max 576 rollouts/game)."""
    rng = np.random.default_rng(rng_seed)
    deck = [0, 0, 1, 1, 2, 2]
    deals: List[Tuple[int, int, int]] = []
    for _ in range(n_deal_pairs):
        perm = rng.permutation(deck)
        deals.append((int(perm[0]), int(perm[1]), int(perm[2])))

    stats = {
        m: {
            "attempted_games": 0,
            "completed_games": 0,
            "infra_failures": 0,
            "budget_fallbacks": 0,
            "total_rollouts": 0,
            "total_chips": 0.0,
        }
        for m in method_specs
    }
    for d_idx, (c0, c1, c_pub) in enumerate(deals):
        for ego_seat in (0, 1):
            for m_name, m_sup in method_specs.items():
                st = stats[m_name]
                st["attempted_games"] += 1
                game_rng = np.random.default_rng(rng_seed + 100000 * d_idx + 10000 * ego_seat)
                state = game.new_initial_state()
                state.apply_action(c0)
                state.apply_action(c1)
                rollouts_used = 0
                while not state.is_terminal():
                    if state.is_chance_node():
                        state.apply_action(c_pub)
                        continue
                    cur = state.current_player()
                    info = state.information_state_string(cur)
                    legal = sorted(state.legal_actions())
                    k = len(legal)
                    if cur != ego_seat:
                        probs = np.array([true_opp.probs(info, legal)[a] for a in legal], dtype=np.float64)
                        state.apply_action(int(legal[int(game_rng.choice(k, p=probs))]))
                        continue
                    if k == 1:
                        state.apply_action(int(legal[0]))
                        continue
                    if not m_sup or (rollouts_used + rollouts_per_decision > max_rollouts_per_game):
                        if m_sup:
                            st["budget_fallbacks"] += 1
                        probs = np.array([self_ref.probs(info, legal)[a] for a in legal], dtype=np.float64)
                        state.apply_action(int(legal[int(game_rng.choice(k, p=probs))]))
                        continue
                    perm = list(game_rng.permutation(k))
                    active = [i for i, (w, _) in enumerate(m_sup) if w >= 0.01] or [int(np.argmax([w for w, _ in m_sup]))]
                    w_sub = np.array([m_sup[i][0] for i in active], dtype=np.float64)
                    w_sub /= w_sub.sum()
                    m_budgets = np.maximum(k, np.round(w_sub * rollouts_per_decision).astype(int))
                    diff = int(rollouts_per_decision - m_budgets.sum())
                    order_m = np.argsort(-w_sub)
                    step = 0
                    while diff != 0 and step < 500:
                        mi = int(order_m[step % len(active)])
                        if diff > 0:
                            m_budgets[mi] += 1
                            diff -= 1
                        elif m_budgets[mi] > k:
                            m_budgets[mi] -= 1
                            diff += 1
                        step += 1
                    q_est = {a: 0.0 for a in legal}
                    for pos, mi in enumerate(active):
                        base, rem = divmod(int(m_budgets[pos]), k)
                        pmf_a = m_sup[mi][1][ego_seat][info]
                        for ai, a in enumerate(legal):
                            cnt = base + (1 if perm.index(ai) < rem else 0)
                            vals, cdf = pmf_a[a]
                            q_est[a] += float(w_sub[pos]) * float(sample_pmf_vec(game_rng, vals, cdf, cnt).mean())
                    rollouts_used += rollouts_per_decision
                    st["total_rollouts"] += rollouts_per_decision
                    chosen = max(legal, key=lambda a: (q_est[a], -perm.index(legal.index(a))))
                    state.apply_action(int(chosen))
                st["completed_games"] += 1
                st["total_chips"] += float(state.returns()[ego_seat])
    return {
        m_name: {
            "attempted_games": st["attempted_games"],
            "completed_games": st["completed_games"],
            "infra_failures": st["infra_failures"],
            "budget_fallbacks": st["budget_fallbacks"],
            "mean_rollouts_per_game": round(st["total_rollouts"] / max(st["completed_games"], 1), 3),
            "chips_per_game": round(st["total_chips"] / max(st["completed_games"], 1), 6),
        }
        for m_name, st in stats.items()
    }


def benchmark_single_core_latency(
    game: pyspiel.Game,
    self_ref: TabularPolicyDict,
    opp_pol: TabularPolicyDict,
    n_rollouts: int = 96,
    n_samples: int = 200,
) -> Dict[str, float]:
    """Direct wall-clock single-core CPU rollout latency (p50/p95 ms/decision)."""
    _, bel_0, q_0, reach_0 = compute_exact_reach_and_q(game, 0, self_ref, opp_pol)
    nodes = [(info, bel_0[info]) for info, r in reach_0.items() if r > 1e-12 and len(q_0[info]) >= 2]
    rng = random.Random(20261213)
    lat_ms: List[float] = []
    for i in range(n_samples):
        info, bel = nodes[i % len(nodes)]
        legal = sorted(q_0[info].keys())
        k = len(legal)
        base, rem = divmod(n_rollouts, k)
        t_start = time.perf_counter()
        for ai, a in enumerate(legal):
            _ = rollout_from_belief(bel, a, 0, self_ref, opp_pol, base + (1 if ai < rem else 0), rng)
        lat_ms.append((time.perf_counter() - t_start) * 1000.0)
    arr = np.array(lat_ms, dtype=np.float64)
    return {
        "n_decisions_benchmarked": n_samples,
        "rollouts_per_decision": n_rollouts,
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "mean_ms": round(float(np.mean(arr)), 4),
    }

def main() -> None:
    t0 = time.perf_counter()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    game = pyspiel.load_game("leduc_poker", {"players": 2, "suit_isomorphism": True})
    infosets_iso, legal_iso, inv = enumerate_game_structure(game)
    assert len(infosets_iso[0]) + len(infosets_iso[1]) == 288 and not inv

    # 1. Fixed self reference & fixed 4-model library (identical to calibration)
    cfr = pyspiel.CFRSolver(game)
    for _ in range(1000):
        cfr.evaluate_and_update_policy()
    cfr_avg = cfr.average_policy()
    self_ref = extract_policy_table("self_ref", legal_iso, pyspiel_policy=cfr_avg, mix_eps=0.05)
    uniform_pol = extract_policy_table("uniform", legal_iso, fn=lambda _i, l: {a: 1.0 / len(l) for a in l})
    lib_models = [
        uniform_pol,
        make_biased_policy("call_biased", ACTION_CALL, legal_iso),
        make_biased_policy("raise_biased", ACTION_RAISE, legal_iso),
        self_ref,
    ]
    lib_names = [m.name for m in lib_models]

    # 2. Generate and FREEZE all sealed opponents BEFORE running any evaluation
    sealed_specs: List[Tuple[str, str, TabularPolicyDict]] = []
    for seed in (201, 202, 203, 204, 205):
        mc = pyspiel.ExternalSamplingMCCFRSolver(game, seed)
        for _ in range(10000):
            mc.run_iteration()
        pol = extract_policy_table(f"mccfr_{seed}", legal_iso, pyspiel_policy=mc.average_policy(), mix_eps=0.05)
        sealed_specs.append((f"mccfr_{seed}", "mccfr_ext_family", pol))
    sealed_specs.append(("sealed_heuristic_v2", "heuristic_family", make_sealed_heuristic_v2(legal_iso)))

    frozen_sealed_hashes = {
        opp_name: {"family": fam, "policy_sha256": pol.sha256()}
        for opp_name, fam, pol in sealed_specs
    }
    print("Frozen sealed opponent hashes:", json.dumps(frozen_sealed_hashes), flush=True)
    # Precompute exact Q and PMFs for the 4 fixed library models
    lib_q_by_m: List[Dict[int, Dict[str, Dict[int, float]]]] = [{}, {}]
    lib_pmf_by_m: List[Dict[int, Dict[str, Dict[int, Tuple[np.ndarray, np.ndarray]]]]] = [{}, {}]
    lib_q_list = []
    lib_pmf_list = []
    for m in lib_models:
        qm, pm = {}, {}
        for seat in (0, 1):
            _, b, q, _ = compute_exact_reach_and_q(game, seat, self_ref, m)
            qm[seat] = q
            pm[seat] = compute_exact_payoff_pmfs(seat, b, self_ref, m)
        lib_q_list.append(qm)
        lib_pmf_list.append(pm)
    unif4_sup = [(0.25, pm) for pm in lib_pmf_list]

    n_batches = 8
    t_hist = 256
    results_by_opp: Dict[str, Dict[str, object]] = {}

    for o_idx, (opp_name, opp_fam, true_opp) in enumerate(sealed_specs):
        print(f"[{o_idx + 1}/{len(sealed_specs)}] Evaluating sealed opponent: {opp_name} ({opp_fam})...", flush=True)
        four_cell = evaluate_four_cell_for_opponent(
            game, self_ref, true_opp, uniform_pol, n_grid=(24, 96, 384), n_repeats=16, rng_seed=71000 + o_idx * 97
        )
        true_q, true_reach, oracle_pmf = {}, {}, {}
        for seat in (0, 1):
            _, b, q, rm = compute_exact_reach_and_q(game, seat, self_ref, true_opp)
            true_q[seat], true_reach[seat] = q, rm
            oracle_pmf[seat] = compute_exact_payoff_pmfs(seat, b, self_ref, true_opp)
        oracle_sup = [(1.0, oracle_pmf)]

        dec_methods = (
            "Oracle_00",
            "MAP_single",
            "Beta4_weighted_Q",
            "Uniform4_weighted_Q",
            "Uniform_prior_shrink_k5",
            "B1_beta4_flat_k5",
        )
        dec_exact: Dict[str, List[float]] = {m: [] for m in dec_methods}
        dec_n96: Dict[str, List[float]] = {m: [] for m in dec_methods}
        b1_diag_obs: List[float] = []
        b1_diag_vis: List[float] = []

        cl_methods = ("self_ref", "MAP_N96", "Beta4_weighted_Q_N96", "B1_beta4_flat_k5_N96", "Oracle_00_N96")
        cl_batch_rows: List[Dict[str, Dict[str, float]]] = []
        for b_idx in range(n_batches):
            hist_rng = random.Random(302612130 + o_idx * 10000 + b_idx * 100)
            sim_rng = np.random.default_rng(852612130 + o_idx * 10000 + b_idx * 100)

            records: List[VisibleGameRecord] = []
            cum_ll = [0.0] * 4
            for g_idx in range(1, t_hist + 1):
                rec = simulate_visible_game(game, g_idx % 2, self_ref, true_opp, hist_rng)
                records.append(rec)
                liks = exact_visible_game_marginal_likelihoods(game, rec, lib_models)
                for m_idx, lik in enumerate(liks):
                    cum_ll[m_idx] += math.log(max(lik, 1e-300))

            w_map = posterior_from_logliks(cum_ll, eta=1.0)
            map_idx = int(np.argmax(w_map))
            w_beta4 = posterior_from_logliks(cum_ll, eta=4.0 / t_hist)
            beta4_prior = make_library_mixture_policy("beta4_prior", lib_models, w_beta4, legal_iso)

            cnt_b1, diag_b1 = accumulate_visible_opp_action_counts(game, records, beta4_prior, showdown_only=False)
            cnt_unif, _ = accumulate_visible_opp_action_counts(game, records, uniform_pol, showdown_only=False)
            fused_b1 = build_shrunk_single_policy("B1_beta4_flat_k5", legal_iso, beta4_prior, cnt_b1, kappa_info=5.0)
            fused_unif = build_shrunk_single_policy("Uniform_prior_shrink_k5", legal_iso, uniform_pol, cnt_unif, kappa_info=5.0)

            b1_diag_obs.append(diag_b1["total_opp_obs"])
            b1_diag_vis.append(diag_b1["visited_infosets"])

            # Decision-level exact & N=96 evaluation
            dec_exact["Oracle_00"].append(0.0)
            dec_n96["Oracle_00"].append(
                eval_finite_n96_aggregation(true_q, true_reach, [oracle_pmf], [1.0], "weighted_q", 96, 4, sim_rng)
            )
            w_one_hot = [1.0 if i == map_idx else 0.0 for i in range(4)]
            dec_exact["MAP_single"].append(eval_exact_mixture_regret(true_q, true_reach, lib_q_list, w_one_hot, "weighted_q"))
            dec_n96["MAP_single"].append(
                eval_finite_n96_aggregation(true_q, true_reach, lib_pmf_list, w_one_hot, "weighted_q", 96, 4, sim_rng)
            )
            dec_exact["Beta4_weighted_Q"].append(eval_exact_mixture_regret(true_q, true_reach, lib_q_list, w_beta4, "weighted_q"))
            dec_n96["Beta4_weighted_Q"].append(
                eval_finite_n96_aggregation(true_q, true_reach, lib_pmf_list, w_beta4, "weighted_q", 96, 4, sim_rng)
            )
            dec_exact["Uniform4_weighted_Q"].append(eval_exact_mixture_regret(true_q, true_reach, lib_q_list, [0.25] * 4, "weighted_q"))
            dec_n96["Uniform4_weighted_Q"].append(
                eval_finite_n96_aggregation(true_q, true_reach, lib_pmf_list, [0.25] * 4, "weighted_q", 96, 4, sim_rng)
            )
            ex_u, n96_u = eval_single_fused_policy(game, self_ref, fused_unif, true_q, true_reach, sim_rng)
            dec_exact["Uniform_prior_shrink_k5"].append(ex_u)
            dec_n96["Uniform_prior_shrink_k5"].append(n96_u)

            ex_b1, n96_b1 = eval_single_fused_policy(game, self_ref, fused_b1, true_q, true_reach, sim_rng)
            dec_exact["B1_beta4_flat_k5"].append(ex_b1)
            dec_n96["B1_beta4_flat_k5"].append(n96_b1)
            # Closed-loop seat-swapped paired game batch (64 deal-pairs = 128 games/batch -> 1,024 games/opp)
            b1_pmf = {}
            for seat in (0, 1):
                _, b_f, _, _ = compute_exact_reach_and_q(game, seat, self_ref, fused_b1)
                b1_pmf[seat] = compute_exact_payoff_pmfs(seat, b_f, self_ref, fused_b1)
            beta4_sup = [(float(w_beta4[i]), lib_pmf_list[i]) for i in range(4)]
            map_sup = [(1.0, lib_pmf_list[map_idx])]
            b1_sup = [(1.0, b1_pmf)]

            cl_res = play_closed_loop_paired_batch(
                game,
                self_ref,
                true_opp,
                {
                    "self_ref": [],
                    "MAP_N96": map_sup,
                    "Beta4_weighted_Q_N96": beta4_sup,
                    "B1_beta4_flat_k5_N96": b1_sup,
                    "Oracle_00_N96": oracle_sup,
                },
                n_deal_pairs=64,
                rollouts_per_decision=96,
                max_rollouts_per_game=576,
                rng_seed=9100000 + o_idx * 10000 + b_idx * 100,
            )
            cl_batch_rows.append(cl_res)
        # Aggregate per-opponent decision & closed-loop metrics
        dec_summary = {
            m: {
                "exact_regret_mean": round(float(np.mean(dec_exact[m])), 6),
                "N96_regret_mean": round(float(np.mean(dec_n96[m])), 6),
                "N96_regret_ci": paired_bootstrap_ci(dec_n96[m]),
            }
            for m in dec_methods
        }
        diff_vs_map = [dec_n96["B1_beta4_flat_k5"][i] - dec_n96["MAP_single"][i] for i in range(n_batches)]
        diff_vs_b4 = [dec_n96["B1_beta4_flat_k5"][i] - dec_n96["Beta4_weighted_Q"][i] for i in range(n_batches)]

        cl_summary = {}
        for cm in cl_methods:
            chips_vec = [row[cm]["chips_per_game"] for row in cl_batch_rows]
            cl_summary[cm] = {
                "attempted_games": sum(int(row[cm]["attempted_games"]) for row in cl_batch_rows),
                "completed_games": sum(int(row[cm]["completed_games"]) for row in cl_batch_rows),
                "infra_failures": sum(int(row[cm]["infra_failures"]) for row in cl_batch_rows),
                "budget_fallbacks": sum(int(row[cm]["budget_fallbacks"]) for row in cl_batch_rows),
                "mean_rollouts_per_game": round(float(np.mean([row[cm]["mean_rollouts_per_game"] for row in cl_batch_rows])), 3),
                "chips_per_game_ci": paired_bootstrap_ci(chips_vec),
            }
        cl_diff_vs_map = [row["B1_beta4_flat_k5_N96"]["chips_per_game"] - row["MAP_N96"]["chips_per_game"] for row in cl_batch_rows]
        cl_diff_vs_b4 = [row["B1_beta4_flat_k5_N96"]["chips_per_game"] - row["Beta4_weighted_Q_N96"]["chips_per_game"] for row in cl_batch_rows]

        results_by_opp[opp_name] = {
            "family": opp_fam,
            "policy_sha256": frozen_sealed_hashes[opp_name]["policy_sha256"],
            "four_cell_decomposition": four_cell,
            "decision_level_T256": dec_summary,
            "decision_paired_deltas_N96": {
                "B1_minus_MAP": paired_bootstrap_ci(diff_vs_map),
                "B1_minus_Beta4_wQ": paired_bootstrap_ci(diff_vs_b4),
            },
            "shrinkage_diagnostics": {
                "mean_opp_obs_T256": round(float(np.mean(b1_diag_obs)), 1),
                "mean_visited_infosets_T256": round(float(np.mean(b1_diag_vis)), 1),
            },
            "closed_loop_1024_games": cl_summary,
            "closed_loop_paired_deltas_chips": {
                "B1_minus_MAP": paired_bootstrap_ci(cl_diff_vs_map),
                "B1_minus_Beta4_wQ": paired_bootstrap_ci(cl_diff_vs_b4),
            },
        }
    # Family-level aggregation (mccfr_ext_family mean across 5 seeds; heuristic_family direct)
    mccfr_names = [f"mccfr_{s}" for s in (201, 202, 203, 204, 205)]
    family_summary = {
        "mccfr_ext_family": {
            "n_seeds": 5,
            "seeds": [201, 202, 203, 204, 205],
            "mean_H_D11_minus_D00": round(float(np.mean([results_by_opp[n]["four_cell_decomposition"]["H_D11_minus_D00"] for n in mccfr_names])), 6),
            "mean_belief_component": round(float(np.mean([results_by_opp[n]["four_cell_decomposition"]["belief_component"] for n in mccfr_names])), 6),
            "mean_response_component": round(float(np.mean([results_by_opp[n]["four_cell_decomposition"]["response_component"] for n in mccfr_names])), 6),
            "decision_N96_regret_mean": {
                m: round(float(np.mean([results_by_opp[n]["decision_level_T256"][m]["N96_regret_mean"] for n in mccfr_names])), 6)
                for m in dec_methods
            },
            "closed_loop_chips_per_game_mean": {
                cm: round(float(np.mean([results_by_opp[n]["closed_loop_1024_games"][cm]["chips_per_game_ci"]["mean"] for n in mccfr_names])), 6)
                for cm in cl_methods
            },
        },
        "heuristic_family": {
            "opponent": "sealed_heuristic_v2",
            "H_D11_minus_D00": results_by_opp["sealed_heuristic_v2"]["four_cell_decomposition"]["H_D11_minus_D00"],
            "belief_component": results_by_opp["sealed_heuristic_v2"]["four_cell_decomposition"]["belief_component"],
            "response_component": results_by_opp["sealed_heuristic_v2"]["four_cell_decomposition"]["response_component"],
            "decision_N96_regret_mean": {
                m: results_by_opp["sealed_heuristic_v2"]["decision_level_T256"][m]["N96_regret_mean"]
                for m in dec_methods
            },
            "closed_loop_chips_per_game_mean": {
                cm: results_by_opp["sealed_heuristic_v2"]["closed_loop_1024_games"][cm]["chips_per_game_ci"]["mean"]
                for cm in cl_methods
            },
        },
    }

    latency_bench = benchmark_single_core_latency(game, self_ref, sealed_specs[0][2], n_rollouts=96, n_samples=200)
    elapsed_sec = round(time.perf_counter() - t0, 2)

    artifact = {
        "schema_version": "1.0.0",
        "experiment": "sol_bc_sealed_confirmatory_evaluation",
        "sealed_test_run_count": 1,
        "sealed_opponents_touched": True,
        "preregistered_candidate": "B1_beta4_flat_k5",
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "pyspiel_version": getattr(pyspiel, "__version__", "unknown"),
            "numpy_version": np.__version__,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "gpu_hours": 0.0,
            "wall_clock_seconds": elapsed_sec,
        },
        "frozen_sealed_opponents": frozen_sealed_hashes,
        "latency_benchmark_N96": latency_bench,
        "family_summary": family_summary,
        "opponents": results_by_opp,
    }
    out_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "sealed_confirmatory_2026-12-13.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(artifact, f, indent=2, ensure_ascii=False)
    print(f"DONE in {elapsed_sec}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()