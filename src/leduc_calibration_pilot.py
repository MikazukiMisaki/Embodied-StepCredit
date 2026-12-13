#!/usr/bin/env python3
"""Sol B+C Calibration Pilot (CPU-only, 0 GPU, non-sealed opponents only)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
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
    compute_exact_reach_and_q,
    enumerate_game_structure,
    exact_visible_game_marginal_likelihoods,
    extract_policy_table,
    make_biased_policy,
    make_handcrafted_policy,
    make_temp_policy,
    normalized_entropy,
    posterior_from_logliks,
    rollout_from_belief,
    simulate_visible_game,
)


def compute_exact_payoff_pmfs(
    self_seat: int,
    beliefs: Mapping[str, Sequence[Tuple[pyspiel.State, float]]],
    self_policy: TabularPolicyDict,
    opp_policy: TabularPolicyDict,
) -> Dict[str, Dict[int, Tuple[np.ndarray, np.ndarray]]]:
    """Exact terminal payoff PMF (vals, cdf) per (infoset, action)."""
    memo_pmf: Dict[Tuple[int, ...], Dict[float, float]] = {}

    def state_pmf(st: pyspiel.State, hist: Tuple[int, ...]) -> Dict[float, float]:
        if hist in memo_pmf:
            return memo_pmf[hist]
        if st.is_terminal():
            res = {float(st.returns()[self_seat]): 1.0}
            memo_pmf[hist] = res
            return res
        out: Dict[float, float] = defaultdict(float)
        if st.is_chance_node():
            for a, p in st.chance_outcomes():
                if p > 0.0:
                    nxt = st.clone()
                    nxt.apply_action(a)
                    for val, pv in state_pmf(nxt, hist + (a,)).items():
                        out[val] += p * pv
        else:
            pl = st.current_player()
            legal = st.legal_actions()
            pol = self_policy if pl == self_seat else opp_policy
            probs = pol.probs(st.information_state_string(pl), legal)
            for a in legal:
                pa = probs[a]
                if pa > 0.0:
                    nxt = st.clone()
                    nxt.apply_action(a)
                    for val, pv in state_pmf(nxt, hist + (a,)).items():
                        out[val] += pa * pv
        res = dict(out)
        memo_pmf[hist] = res
        return res

    result: Dict[str, Dict[int, Tuple[np.ndarray, np.ndarray]]] = {}
    for info, entries in beliefs.items():
        legal = entries[0][0].legal_actions()
        result[info] = {}
        for a in legal:
            acc: Dict[float, float] = defaultdict(float)
            for st, w in entries:
                nxt = st.clone()
                nxt.apply_action(a)
                for val, pv in state_pmf(nxt, tuple(nxt.history())).items():
                    acc[val] += w * pv
            vals = np.array(sorted(acc.keys()), dtype=np.float64)
            probs = np.array([acc[v] for v in vals], dtype=np.float64)
            probs /= probs.sum()
            cdf = np.cumsum(probs)
            cdf[-1] = 1.0
            result[info][a] = (vals, cdf)
    return result

def pmf_mean_var(vals: np.ndarray, cdf: np.ndarray) -> Tuple[float, float]:
    probs = np.diff(np.concatenate(([0.0], cdf)))
    mu = float(np.dot(vals, probs))
    var = float(np.dot((vals - mu) ** 2, probs))
    return mu, var


def sample_pmf_vec(rng: np.random.Generator, vals: np.ndarray, cdf: np.ndarray, size: int) -> np.ndarray:
    u = rng.random(size)
    idx = np.searchsorted(cdf, u, side="left")
    idx = np.minimum(idx, len(vals) - 1)
    return vals[idx]


def eval_flat_mc_prefixes(
    pmf_map: Mapping[int, Tuple[np.ndarray, np.ndarray]],
    q_true: Mapping[int, float],
    budgets: Sequence[int],
    n_repeats: int,
    rng: np.random.Generator,
) -> Dict[int, float]:
    """Prefix-coupled uniform allocation across legal actions for budgets (e.g. 24, 96, 384).

    Remainder slots and tie-breaking use the same predetermined random permutation per repeat.
    Returns mean regret across n_repeats for each budget.
    """
    legal = sorted(pmf_map.keys())
    k = len(legal)
    max_n = max(budgets)
    best_q = max(q_true.values())
    regrets = {n: 0.0 for n in budgets}

    for _ in range(n_repeats):
        perm = list(rng.permutation(k))
        # Generate prefix samples per action up to ceil(max_n / k)
        max_per_act = (max_n + k - 1) // k
        draws = [sample_pmf_vec(rng, pmf_map[a][0], pmf_map[a][1], max_per_act) for a in legal]
        csums = [np.cumsum(d) for d in draws]

        for n in budgets:
            base, rem = divmod(n, k)
            counts = [base] * k
            for r_idx in range(rem):
                counts[perm[r_idx]] += 1
            means = [csums[i][counts[i] - 1] / counts[i] for i in range(k)]
            # Break ties by perm order
            best_i = max(range(k), key=lambda i: (means[i], -perm.index(i)))
            chosen_a = legal[best_i]
            regrets[n] += best_q - q_true[chosen_a]

    return {n: regrets[n] / n_repeats for n in budgets}


def eval_root_ucb1_prefixes(
    pmf_map: Mapping[int, Tuple[np.ndarray, np.ndarray]],
    q_true: Mapping[int, float],
    budgets: Sequence[int],
    n_repeats: int,
    rng: np.random.Generator,
    c_ucb: float = 0.5,
) -> Dict[int, float]:
    """Root-level UCB1 adaptive allocation (payoffs normalized from [-13, 13] to [0, 1])."""
    legal = sorted(pmf_map.keys())
    k = len(legal)
    max_n = max(budgets)
    budget_set = set(budgets)
    best_q = max(q_true.values())
    regrets = {n: 0.0 for n in budgets}

    for _ in range(n_repeats):
        perm = list(rng.permutation(k))
        # Pre-draw pool of max_n samples per action so UCB1 indexing is O(1)
        pools = [sample_pmf_vec(rng, pmf_map[a][0], pmf_map[a][1], max_n) for a in legal]
        counts = [0] * k
        sums = [0.0] * k

        for t in range(1, max_n + 1):
            if t <= k:
                idx = perm[t - 1]
            else:
                log_t = math.log(t)
                best_score = -1e18
                idx = perm[0]
                for i in perm:
                    mean_norm = ((sums[i] / counts[i]) + 13.0) / 26.0
                    score = mean_norm + c_ucb * math.sqrt(log_t / counts[i])
                    if score > best_score:
                        best_score = score
                        idx = i
            val = float(pools[idx][counts[idx]])
            counts[idx] += 1
            sums[idx] += val

            if t in budget_set:
                means = [sums[i] / counts[i] for i in range(k)]
                best_i = max(range(k), key=lambda i: (means[i], -perm.index(i)))
                regrets[t] += best_q - q_true[legal[best_i]]

    return {n: regrets[n] / n_repeats for n in budgets}

def paired_bootstrap_ci(vals: Sequence[float], n_boot: int = 10000, seed: int = 20261213) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean": round(float(arr.mean()), 6),
        "sd": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 6),
        "ci95_lo": round(float(lo), 6),
        "ci95_hi": round(float(hi), 6),
    }


def eval_exact_mixture_regret(
    q_true_by_seat,
    reach_by_seat,
    q_models_by_seat,
    weights: Sequence[float],
    mode: str = "weighted_q",
    support_floor: float = 0.05,
) -> float:
    seat_regs = []
    for seat in (0, 1):
        reach = reach_by_seat[seat]
        tot_r = sum(reach.values())
        reg_sum = 0.0
        for info, r in reach.items():
            qt = q_true_by_seat[seat][info]
            legal = sorted(qt.keys())
            best_t = max(qt.values())
            if mode == "weighted_q":
                scores = {a: sum(weights[m] * q_models_by_seat[m][seat][info][a] for m in range(len(weights))) for a in legal}
                chosen = max(legal, key=lambda a: scores[a])
            elif mode == "minimax_regret_all":
                worst = {a: max(max(q_models_by_seat[m][seat][info].values()) - q_models_by_seat[m][seat][info][a] for m in range(len(weights))) for a in legal}
                chosen = min(legal, key=lambda a: worst[a])
            elif mode == "minimax_regret_support":
                active = [m for m, w in enumerate(weights) if w >= support_floor] or [int(np.argmax(weights))]
                worst = {a: max(max(q_models_by_seat[m][seat][info].values()) - q_models_by_seat[m][seat][info][a] for m in active) for a in legal}
                chosen = min(legal, key=lambda a: worst[a])
            elif mode == "weighted_minimax":
                worst = {a: max(weights[m] * (max(q_models_by_seat[m][seat][info].values()) - q_models_by_seat[m][seat][info][a]) for m in range(len(weights))) for a in legal}
                chosen = min(legal, key=lambda a: worst[a])
            else:
                raise ValueError(mode)
            reg_sum += (r / tot_r) * (best_t - qt[chosen])
        seat_regs.append(reg_sum)
    return float(np.mean(seat_regs))

def eval_finite_n96_aggregation(
    q_true_by_seat,
    reach_by_seat,
    pmf_models_by_seat,
    weights: Sequence[float],
    mode: str,
    n_total: int,
    n_repeats: int,
    rng: np.random.Generator,
    support_floor: float = 0.05,
) -> float:
    n_models = len(weights)
    seat_regs = []
    for seat in (0, 1):
        reach = reach_by_seat[seat]
        tot_r = sum(reach.values())
        reg_sum = 0.0
        for info, r in reach.items():
            qt = q_true_by_seat[seat][info]
            legal = sorted(qt.keys())
            k = len(legal)
            best_t = max(qt.values())
            info_reg = 0.0
            for _ in range(n_repeats):
                perm = list(rng.permutation(k))
                if mode == "weighted_q":
                    active = [m for m, w in enumerate(weights) if w >= 0.01] or [int(np.argmax(weights))]
                    w_sub = np.array([weights[m] for m in active], dtype=np.float64)
                    w_sub /= w_sub.sum()
                    m_budgets = np.maximum(k, np.round(w_sub * n_total).astype(int))
                    diff = int(n_total - m_budgets.sum())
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
                    q_hat = {a: 0.0 for a in legal}
                    for pos, m in enumerate(active):
                        base, rem = divmod(int(m_budgets[pos]), k)
                        for ai, a in enumerate(legal):
                            cnt = base + (1 if perm.index(ai) < rem else 0)
                            vals, cdf = pmf_models_by_seat[m][seat][info][a]
                            q_hat[a] += float(w_sub[pos]) * float(sample_pmf_vec(rng, vals, cdf, cnt).mean())
                    chosen = max(legal, key=lambda a: (q_hat[a], -perm.index(legal.index(a))))
                else:
                    if mode == "minimax_regret_all":
                        active = list(range(n_models))
                    else:
                        active = [m for m, w in enumerate(weights) if w >= support_floor] or [int(np.argmax(weights))]
                    bm_base, bm_rem = divmod(n_total, len(active))
                    q_by_m = {}
                    for pos, m in enumerate(active):
                        bm = bm_base + (1 if pos < bm_rem else 0)
                        base, rem = divmod(bm, k)
                        qm = {}
                        for ai, a in enumerate(legal):
                            cnt = max(1, base + (1 if perm.index(ai) < rem else 0))
                            vals, cdf = pmf_models_by_seat[m][seat][info][a]
                            qm[a] = float(sample_pmf_vec(rng, vals, cdf, cnt).mean())
                        q_by_m[m] = qm
                    if mode == "weighted_minimax":
                        worst = {a: max(weights[m] * (max(q_by_m[m].values()) - q_by_m[m][a]) for m in active) for a in legal}
                    else:
                        worst = {a: max(max(q_by_m[m].values()) - q_by_m[m][a] for m in active) for a in legal}
                    chosen = min(legal, key=lambda a: (worst[a], perm.index(legal.index(a))))
                info_reg += best_t - qt[chosen]
            reg_sum += (r / tot_r) * (info_reg / n_repeats)
        seat_regs.append(reg_sum)
    return float(np.mean(seat_regs))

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
    lib_beliefs, lib_exact_q, lib_pmfs = [], [], []
    for m in lib_models:
        b_map, q_map, pmf_map = {}, {}, {}
        for seat in (0, 1):
            _, b, q, _ = compute_exact_reach_and_q(game, seat, self_ref, m)
            b_map[seat], q_map[seat] = b, q
            pmf_map[seat] = compute_exact_payoff_pmfs(seat, b, self_ref, m)
        lib_beliefs.append(b_map)
        lib_exact_q.append(q_map)
        lib_pmfs.append(pmf_map)

    max_pmf_q_err = 0.0
    for m_idx in range(len(lib_models)):
        for seat in (0, 1):
            for info, amap in lib_pmfs[m_idx][seat].items():
                for a, (vals, cdf) in amap.items():
                    mu, _ = pmf_mean_var(vals, cdf)
                    max_pmf_q_err = max(max_pmf_q_err, abs(mu - lib_exact_q[m_idx][seat][info][a]))
    assert max_pmf_q_err < 1e-12, f"PMF vs exact Q mismatch: {max_pmf_q_err}"

    chk_info = sorted(lib_beliefs[3][0].keys())[0]
    chk_act = sorted(lib_pmfs[3][0][chk_info].keys())[0]
    direct_mc = rollout_from_belief(lib_beliefs[3][0][chk_info], chk_act, 0, self_ref, lib_models[3], 20000, random.Random(777))
    pmf_mu, pmf_var = pmf_mean_var(*lib_pmfs[3][0][chk_info][chk_act])
    z_score = abs(direct_mc - pmf_mu) / math.sqrt(max(pmf_var, 1e-12) / 20000.0)
    assert z_score < 4.0, f"Direct rollout vs PMF z-score: {z_score}"

    n_batches = 8
    n_repeats = 8
    budgets = (24, 96, 384)
    betas = (1.0, 2.0, 4.0, 8.0, 16.0)
    pilot_results: Dict[str, object] = {}
    for opp_idx, (opp_name, opp_group, opp_pol) in enumerate(opponents):
        # True beliefs, exact Q*, reach mass, and cell '00' PMFs
        true_b, true_q, true_reach, pmf_00 = {}, {}, {}, {}
        for seat in (0, 1):
            _, b, q, rm = compute_exact_reach_and_q(game, seat, self_ref, opp_pol)
            true_b[seat], true_q[seat], true_reach[seat] = b, q, rm
            pmf_00[seat] = compute_exact_payoff_pmfs(seat, b, self_ref, opp_pol)

        # Precompute cross-cell PMFs (10 and 01) for each of the 4 library models
        pmf_10_by_m, pmf_01_by_m = [], []
        for m_idx, m in enumerate(lib_models):
            p10, p01 = {}, {}
            for seat in (0, 1):
                p10[seat] = compute_exact_payoff_pmfs(seat, lib_beliefs[m_idx][seat], self_ref, opp_pol)
                p01[seat] = compute_exact_payoff_pmfs(seat, true_b[seat], self_ref, m)
            pmf_10_by_m.append(p10)
            pmf_01_by_m.append(p01)

        # Per-library exact regret oracle for Astra's dual criterion
        lib_exact_regs = {
            lib_models[m_idx].name: round(
                eval_exact_mixture_regret(true_q, true_reach, lib_exact_q, [1.0 if i == m_idx else 0.0 for i in range(4)], "weighted_q"),
                6,
            )
            for m_idx in range(4)
        }
        best_in_lib_reg = min(lib_exact_regs.values())

        # Batch accumulators for Part A (4 cells + UCB1) and Part B (O(1/T) & minimax)
        cell_regs = {c: {n: [] for n in budgets} for c in ("00", "10", "01", "11", "00_ucb", "11_ucb")}
        map_models_256: List[str] = []
        beta_stats = {
            str(b): {"h": [], "map_w": [], "exact_wq": [], "exact_mm_sup": [], "n96_wq": [], "n96_mm_sup": []}
            for b in betas
        }
        uni4_exact_list, uni4_n96_list = [], []
        mm_all_exact_list, mm_all_n96_list = [], []
        for batch_id in range(n_batches):
            # Disjoint RNG streams: history stream vs simulation stream
            hist_rng = random.Random(202612130 + opp_idx * 10000 + batch_id * 100)
            sim_rng = np.random.default_rng(902612130 + opp_idx * 10000 + batch_id * 100)

            cum_ll = [0.0] * 4
            for g_idx in range(1, 257):
                rec = simulate_visible_game(game, g_idx % 2, self_ref, opp_pol, hist_rng)
                liks = exact_visible_game_marginal_likelihoods(game, rec, lib_models)
                for m_idx, lik in enumerate(liks):
                    cum_ll[m_idx] += math.log(max(lik, 1e-300))

            w_std = posterior_from_logliks(cum_ll, eta=1.0)
            map_idx = int(np.argmax(w_std))
            map_models_256.append(lib_models[map_idx].name)

            # Part A: 4-cell simulator intervention (00, 10, 01, 11) + Root-UCB1 (00_ucb, 11_ucb)
            cell_pmfs = {
                "00": pmf_00,
                "10": pmf_10_by_m[map_idx],
                "01": pmf_01_by_m[map_idx],
                "11": lib_pmfs[map_idx],
            }
            for cname in ("00", "10", "01", "11"):
                seat_totals = {n: [] for n in budgets}
                for seat in (0, 1):
                    reach = true_reach[seat]
                    tot_r = sum(reach.values())
                    acc = {n: 0.0 for n in budgets}
                    for info, r in reach.items():
                        res_n = eval_flat_mc_prefixes(cell_pmfs[cname][seat][info], true_q[seat][info], budgets, n_repeats, sim_rng)
                        w = r / tot_r
                        for n in budgets:
                            acc[n] += w * res_n[n]
                    for n in budgets:
                        seat_totals[n].append(acc[n])
                for n in budgets:
                    cell_regs[cname][n].append(float(np.mean(seat_totals[n])))

            for cname, base_c in (("00_ucb", "00"), ("11_ucb", "11")):
                seat_totals = {n: [] for n in budgets}
                for seat in (0, 1):
                    reach = true_reach[seat]
                    tot_r = sum(reach.values())
                    acc = {n: 0.0 for n in budgets}
                    for info, r in reach.items():
                        res_n = eval_root_ucb1_prefixes(cell_pmfs[base_c][seat][info], true_q[seat][info], budgets, n_repeats, sim_rng)
                        w = r / tot_r
                        for n in budgets:
                            acc[n] += w * res_n[n]
                    for n in budgets:
                        seat_totals[n].append(acc[n])
                for n in budgets:
                    cell_regs[cname][n].append(float(np.mean(seat_totals[n])))
            for beta in betas:
                w_b = posterior_from_logliks(cum_ll, eta=beta / 256.0)
                st_b = beta_stats[str(beta)]
                st_b["h"].append(normalized_entropy(w_b))
                st_b["map_w"].append(max(w_b))
                st_b["exact_wq"].append(eval_exact_mixture_regret(true_q, true_reach, lib_exact_q, w_b, "weighted_q"))
                st_b["exact_mm_sup"].append(eval_exact_mixture_regret(true_q, true_reach, lib_exact_q, w_b, "minimax_regret_support", 0.05))
                st_b["n96_wq"].append(eval_finite_n96_aggregation(true_q, true_reach, lib_pmfs, w_b, "weighted_q", 96, 4, sim_rng))
                st_b["n96_mm_sup"].append(eval_finite_n96_aggregation(true_q, true_reach, lib_pmfs, w_b, "minimax_regret_support", 96, 4, sim_rng, 0.05))

            uni_w = [0.25, 0.25, 0.25, 0.25]
            uni4_exact_list.append(eval_exact_mixture_regret(true_q, true_reach, lib_exact_q, uni_w, "weighted_q"))
            uni4_n96_list.append(eval_finite_n96_aggregation(true_q, true_reach, lib_pmfs, uni_w, "weighted_q", 96, 4, sim_rng))
            mm_all_exact_list.append(eval_exact_mixture_regret(true_q, true_reach, lib_exact_q, uni_w, "minimax_regret_all"))
            mm_all_n96_list.append(eval_finite_n96_aggregation(true_q, true_reach, lib_pmfs, uni_w, "minimax_regret_all", 96, 4, sim_rng))

        d00 = [cell_regs["00"][384][i] - cell_regs["00"][24][i] for i in range(n_batches)]
        d10 = [cell_regs["10"][384][i] - cell_regs["10"][24][i] for i in range(n_batches)]
        d01 = [cell_regs["01"][384][i] - cell_regs["01"][24][i] for i in range(n_batches)]
        d11 = [cell_regs["11"][384][i] - cell_regs["11"][24][i] for i in range(n_batches)]
        h_primary = [d11[i] - d00[i] for i in range(n_batches)]
        belief_eff = [d10[i] - d00[i] for i in range(n_batches)]
        resp_eff = [d01[i] - d00[i] for i in range(n_batches)]
        inter_eff = [d11[i] - d10[i] - d01[i] + d00[i] for i in range(n_batches)]
        d00_ucb = [cell_regs["00_ucb"][384][i] - cell_regs["00_ucb"][24][i] for i in range(n_batches)]
        d11_ucb = [cell_regs["11_ucb"][384][i] - cell_regs["11_ucb"][24][i] for i in range(n_batches)]
        h_ucb = [d11_ucb[i] - d00_ucb[i] for i in range(n_batches)]
        map_counts: Dict[str, int] = defaultdict(int)
        for nm in map_models_256:
            map_counts[nm] += 1
        pilot_results[opp_name] = {
            "group": opp_group,
            "map_counts_T256": dict(map_counts),
            "library_exact_regrets": lib_exact_regs,
            "best_in_library_exact_regret": best_in_lib_reg,
            "part_a_4cell": {
                "R_by_cell": {
                    c: {str(n): round(float(np.mean(cell_regs[c][n])), 6) for n in budgets}
                    for c in ("00", "10", "01", "11", "00_ucb", "11_ucb")
                },
                "D00": paired_bootstrap_ci(d00),
                "D10": paired_bootstrap_ci(d10),
                "D01": paired_bootstrap_ci(d01),
                "D11": paired_bootstrap_ci(d11),
                "H_D11_minus_D00": paired_bootstrap_ci(h_primary),
                "belief_D10_minus_D00": paired_bootstrap_ci(belief_eff),
                "response_D01_minus_D00": paired_bootstrap_ci(resp_eff),
                "interaction": paired_bootstrap_ci(inter_eff),
                "D00_ucb": paired_bootstrap_ci(d00_ucb),
                "D11_ucb": paired_bootstrap_ci(d11_ucb),
                "H_ucb": paired_bootstrap_ci(h_ucb),
            },
            "part_b_remedy_T256": {
                "map_N96": round(float(np.mean(cell_regs["11"][96])), 6),
                "oracle_00_N96": round(float(np.mean(cell_regs["00"][96])), 6),
                "uniform4_exact": round(float(np.mean(uni4_exact_list)), 6),
                "uniform4_N96": round(float(np.mean(uni4_n96_list)), 6),
                "minimax_all4_exact": round(float(np.mean(mm_all_exact_list)), 6),
                "minimax_all4_N96": round(float(np.mean(mm_all_n96_list)), 6),
                "o_inv_T_betas": {
                    str(b): {
                        "norm_entropy": round(float(np.mean(beta_stats[str(b)]["h"])), 6),
                        "map_weight": round(float(np.mean(beta_stats[str(b)]["map_w"])), 6),
                        "exact_weighted_q": round(float(np.mean(beta_stats[str(b)]["exact_wq"])), 6),
                        "exact_minimax_support": round(float(np.mean(beta_stats[str(b)]["exact_mm_sup"])), 6),
                        "N96_weighted_q": round(float(np.mean(beta_stats[str(b)]["n96_wq"])), 6),
                        "N96_minimax_support": round(float(np.mean(beta_stats[str(b)]["n96_mm_sup"])), 6),
                    }
                    for b in betas
                },
            },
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
            "n_repeats_4cell": n_repeats,
            "budgets": list(budgets),
            "betas_o_inv_T": list(betas),
            "pmf_vs_exact_q_max_err": max_pmf_q_err,
            "direct_rollout_vs_pmf_zscore": round(z_score, 4),
            "total_wall_sec": round(total_wall_s, 3),
        },
        "opponents": pilot_results,
    }
    out_path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/calibration_pilot_2026-12-13.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2, ensure_ascii=False)

    print(f"WROTE CALIBRATION RECEIPT: {out_path} ({total_wall_s:.2f}s) | PMF_err={max_pmf_q_err:.1e} | z={z_score:.2f}")
    print("\n=== PART A: 4-CELL MECHANISM (chips/decision, N=24 -> 384, 8 batches x 8 reps) ===")
    print(f"{'Opponent':<18} | {'R00(24->384)':<15} | {'R11(24->384)':<15} | {'D11':<8} | {'H=D11-D00 [95% CI]':<27} | {'Belief':<8} | {'Resp':<8} | {'D11_UCB':<8}")
    print("-" * 124)
    for opp_name, _, _ in opponents:
        pa = pilot_results[opp_name]["part_a_4cell"]
        r00 = f"{pa['R_by_cell']['00']['24']:.3f}->{pa['R_by_cell']['00']['384']:.3f}"
        r11 = f"{pa['R_by_cell']['11']['24']:.3f}->{pa['R_by_cell']['11']['384']:.3f}"
        h = pa["H_D11_minus_D00"]
        h_str = f"{h['mean']:+.4f} [{h['ci95_lo']:+.3f},{h['ci95_hi']:+.3f}]"
        print(
            f"{opp_name:<18} | {r00:<15} | {r11:<15} | {pa['D11']['mean']:+.4f}  | {h_str:<27} "
            f"| {pa['belief_D10_minus_D00']['mean']:+.4f}  | {pa['response_D01_minus_D00']['mean']:+.4f}  | {pa['D11_ucb']['mean']:+.4f}"
        )

    print("\n=== PART B: O(1/T) TEMPERING & MINIMAX-REGRET CALIBRATION AT T=256 (N=96 chips/decision) ===")
    print(f"{'Opponent':<18} | {'BestLib':<7} | {'MAP96':<7} | {'Uni4_96':<7} | {'MM4_96':<7} | {'b=4 H(w)':<12} | {'b4_wQ96':<7} | {'b4_MM96':<7} | {'b=8 H(w)':<12} | {'b8_wQ96':<7} | {'b8_MM96':<7}")
    print("-" * 126)
    for opp_name, _, _ in opponents:
        pb = pilot_results[opp_name]["part_b_remedy_T256"]
        b4 = pb["o_inv_T_betas"]["4.0"]
        b8 = pb["o_inv_T_betas"]["8.0"]
        print(
            f"{opp_name:<18} | {pilot_results[opp_name]['best_in_library_exact_regret']:.4f}  "
            f"| {pb['map_N96']:.4f}  | {pb['uniform4_N96']:.4f}  | {pb['minimax_all4_N96']:.4f}  "
            f"| {b4['norm_entropy']:.2f}({b4['map_weight']:.2f})   | {b4['N96_weighted_q']:.4f}  | {b4['N96_minimax_support']:.4f}  "
            f"| {b8['norm_entropy']:.2f}({b8['map_weight']:.2f})   | {b8['N96_weighted_q']:.4f}  | {b8['N96_minimax_support']:.4f}"
        )


if __name__ == "__main__":
    main()
