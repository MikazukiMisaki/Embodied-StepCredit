"""P2 Stage 1 fast exact tree DP, 4-cell Flat MC evaluation, and paired bootstrap effect gate.

Implements:
- Vectorized depth-leveled O(H) bottom-up and top-down DP over CompiledTree for exact
  Q_{ij}(I, a), exact terminal payoff PMFs pmf_{ij}(I, a), and exact closed-loop return V.
- Strict numerical checks on policies and PMFs before any clipping/normalization (no silent NaNs).
- Exact Gauss-Legendre Binomial Flat MC tie integration using math.lgamma (handles arbitrary n).
- Stage 1 primary estimands (R_{ij}, D_{ij}, H, I, closed-loop Delta V), exact unrounded
  10,000-replicate within-seed paired bootstrap (seed 31099), and independent receipt
  recomputation verifier.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import lgamma
from typing import Any

import numpy as np

from src.p2_opponents import check_policy
from src.p2_stage1_engine import CELLS, CompiledTree

STAGE1_BUDGETS = (64, 256, 1024)
STAGE1_EFFECT_DELTAS = {
    "univ_6r2s": 0.005,
    "liars_dice_1x6": 0.002,
}


@dataclass
class FastTreeDP:
    """Depth-leveled index over CompiledTree enabling vectorized O(H) exact DP."""

    ctree: CompiledTree
    max_depth: int
    payoff_values: np.ndarray              # [P] float64 sorted unique player-0 terminal payoffs
    term_payoff_bin: np.ndarray            # [H] int32 (-1 if non-terminal)
    term_by_depth: list[np.ndarray]        # per depth: terminal hids
    chance_by_depth: list[np.ndarray]      # per depth: chance hids
    dec_by_depth_seat: list[list[np.ndarray]]  # [depth][seat]: decision hids
    all_dec_by_seat: list[np.ndarray]      # [seat]: all decision hids for that seat
    all_dec_info_by_seat: list[np.ndarray] # [seat]: info_idx for each decision hid
    info_seat: np.ndarray                  # [num_infos] int32


def build_fast_tree_dp(ctree: CompiledTree) -> FastTreeDP:
    num_h = len(ctree.hist_is_terminal)
    depths = np.full(num_h, -1, dtype=np.int32)
    depths[0] = 0
    queue = [0]
    head = 0
    while head < len(queue):
        hid = queue[head]
        head += 1
        d_next = int(depths[hid]) + 1
        if ctree.hist_is_terminal[hid]:
            continue
        if ctree.hist_is_chance[hid]:
            for slot in range(ctree.chance_width):
                ch = int(ctree.hist_chance_to_child[hid, slot])
                if ch >= 0 and depths[ch] < 0:
                    depths[ch] = d_next
                    queue.append(ch)
        else:
            for ai in range(ctree.num_actions):
                ch = int(ctree.hist_action_to_child[hid, ai])
                if ch >= 0 and depths[ch] < 0:
                    depths[ch] = d_next
                    queue.append(ch)

    if int(depths.min()) < 0:
        raise ValueError("Unreachable history found in CompiledTree")
    max_depth = int(depths.max())

    term_mask = ctree.hist_is_terminal
    payoff_values = np.unique(ctree.hist_returns0[term_mask])
    val_to_bin = {float(v): idx for idx, v in enumerate(payoff_values)}
    term_payoff_bin = np.full(num_h, -1, dtype=np.int32)
    for hid in np.flatnonzero(term_mask):
        term_payoff_bin[hid] = val_to_bin[float(ctree.hist_returns0[hid])]

    term_by_depth: list[np.ndarray] = []
    chance_by_depth: list[np.ndarray] = []
    dec_by_depth_seat: list[list[np.ndarray]] = []
    for d in range(max_depth + 1):
        at_d = depths == d
        term_by_depth.append(np.flatnonzero(at_d & ctree.hist_is_terminal).astype(np.int32))
        chance_by_depth.append(np.flatnonzero(at_d & ctree.hist_is_chance).astype(np.int32))
        dec_d = at_d & (~ctree.hist_is_terminal) & (~ctree.hist_is_chance)
        dec_by_depth_seat.append(
            [np.flatnonzero(dec_d & (ctree.hist_player == s)).astype(np.int32) for s in (0, 1)]
        )

    all_dec_by_seat = [np.flatnonzero(ctree.hist_player == s).astype(np.int32) for s in (0, 1)]
    all_dec_info_by_seat = [ctree.hist_info_idx[hids].astype(np.int32) for hids in all_dec_by_seat]
    info_seat = np.array([seat for seat, _ in ctree.info_keys], dtype=np.int32)

    return FastTreeDP(
        ctree=ctree,
        max_depth=max_depth,
        payoff_values=payoff_values,
        term_payoff_bin=term_payoff_bin,
        term_by_depth=term_by_depth,
        chance_by_depth=chance_by_depth,
        dec_by_depth_seat=dec_by_depth_seat,
        all_dec_by_seat=all_dec_by_seat,
        all_dec_info_by_seat=all_dec_info_by_seat,
        info_seat=info_seat,
    )


def fast_exact_ev0(dp: FastTreeDP, pol0: np.ndarray, pol1: np.ndarray) -> float:
    """Vectorized O(H) exact player-0 expected return."""
    ct = dp.ctree
    check_policy(ct, pol0)
    check_policy(ct, pol1)
    ev = np.zeros(len(ct.hist_is_terminal), dtype=np.float64)
    pols = (np.asarray(pol0, dtype=np.float64), np.asarray(pol1, dtype=np.float64))

    for d in range(dp.max_depth, -1, -1):
        t_hids = dp.term_by_depth[d]
        if t_hids.size:
            ev[t_hids] = ct.hist_returns0[t_hids]

        c_hids = dp.chance_by_depth[d]
        if c_hids.size:
            ch = ct.hist_chance_to_child[c_hids]
            pr = ct.hist_chance_prob[c_hids]
            valid = ch >= 0
            ch_safe = np.where(valid, ch, 0)
            ev[c_hids] = np.sum(np.where(valid, pr * ev[ch_safe], 0.0), axis=1)

        for s in (0, 1):
            d_hids = dp.dec_by_depth_seat[d][s]
            if d_hids.size:
                ch = ct.hist_action_to_child[d_hids]
                ii = ct.hist_info_idx[d_hids]
                valid = ch >= 0
                ch_safe = np.where(valid, ch, 0)
                probs = pols[s][ii]
                ev[d_hids] = np.sum(np.where(valid, probs * ev[ch_safe], 0.0), axis=1)

    val = float(ev[0])
    if not np.isfinite(val):
        raise ValueError(f"Non-finite fast_exact_ev0: {val}")
    return val


def fast_seat_averaged_return(dp: FastTreeDP, player_pol: np.ndarray, opp_pol: np.ndarray) -> float:
    """Exact equal-seat expected return for player_pol against opp_pol."""
    ev_seat0 = fast_exact_ev0(dp, player_pol, opp_pol)
    ev_seat1 = -fast_exact_ev0(dp, opp_pol, player_pol)
    return 0.5 * (ev_seat0 + ev_seat1)


def _bottom_up_pmf_and_ev(dp: FastTreeDP, pol0: np.ndarray, pol1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact player-0 terminal payoff PMF [H, P] and EV [H] at every node."""
    ct = dp.ctree
    num_h = len(ct.hist_is_terminal)
    num_p = len(dp.payoff_values)
    pmf = np.zeros((num_h, num_p), dtype=np.float64)
    pols = (np.asarray(pol0, dtype=np.float64), np.asarray(pol1, dtype=np.float64))

    for d in range(dp.max_depth, -1, -1):
        t_hids = dp.term_by_depth[d]
        if t_hids.size:
            pmf[t_hids, dp.term_payoff_bin[t_hids]] = 1.0

        c_hids = dp.chance_by_depth[d]
        if c_hids.size:
            ch = ct.hist_chance_to_child[c_hids]
            pr = ct.hist_chance_prob[c_hids]
            valid = ch >= 0
            ch_safe = np.where(valid, ch, 0)
            w = np.where(valid, pr, 0.0)
            pmf[c_hids] = np.einsum("ij,ijp->ip", w, pmf[ch_safe])

        for s in (0, 1):
            d_hids = dp.dec_by_depth_seat[d][s]
            if d_hids.size:
                ch = ct.hist_action_to_child[d_hids]
                ii = ct.hist_info_idx[d_hids]
                valid = ch >= 0
                ch_safe = np.where(valid, ch, 0)
                w = np.where(valid, pols[s][ii], 0.0)
                pmf[d_hids] = np.einsum("ij,ijp->ip", w, pmf[ch_safe])

    ev0 = pmf @ dp.payoff_values
    return pmf, ev0


def _top_down_reach(dp: FastTreeDP, pol0: np.ndarray, pol1: np.ndarray) -> np.ndarray:
    """Compute exact reach probability [H] for every node under (pol0, pol1)."""
    ct = dp.ctree
    reach = np.zeros(len(ct.hist_is_terminal), dtype=np.float64)
    reach[0] = 1.0
    pols = (np.asarray(pol0, dtype=np.float64), np.asarray(pol1, dtype=np.float64))

    for d in range(dp.max_depth):
        c_hids = dp.chance_by_depth[d]
        if c_hids.size:
            ch = ct.hist_chance_to_child[c_hids]
            pr = ct.hist_chance_prob[c_hids]
            valid = ch >= 0
            r_parent = reach[c_hids][:, None] * pr
            reach[ch[valid]] = r_parent[valid]

        for s in (0, 1):
            d_hids = dp.dec_by_depth_seat[d][s]
            if d_hids.size:
                ch = ct.hist_action_to_child[d_hids]
                ii = ct.hist_info_idx[d_hids]
                valid = ch >= 0
                r_parent = reach[d_hids][:, None] * pols[s][ii]
                reach[ch[valid]] = r_parent[valid]

    return reach


def validate_legal_pmfs(ct: CompiledTree, pmfs: np.ndarray, label: str = "pmfs") -> None:
    """Reject non-finite, negative, or unnormalized legal action PMFs before any sampling."""
    if pmfs.shape[:2] != ct.legal_masks.shape:
        raise ValueError(f"{label}: shape mismatch {pmfs.shape[:2]} != {ct.legal_masks.shape}")
    legal_slice = pmfs[ct.legal_masks]
    if not np.isfinite(legal_slice).all():
        raise ValueError(f"{label}: non-finite PMF entries")
    if float(np.min(legal_slice)) < -1e-12:
        raise ValueError(f"{label}: negative PMF entry {float(np.min(legal_slice))}")
    masses = legal_slice.sum(axis=-1)
    max_mass_err = float(np.max(np.abs(masses - 1.0)))
    if max_mass_err > 1e-9:
        raise ValueError(f"{label}: legal PMF mass error {max_mass_err} > 1e-9")


def compute_four_cell_pmfs_and_truth(
    dp: FastTreeDP,
    ref_pol: np.ndarray,
    true_opp: np.ndarray,
    fitted_opp: np.ndarray,
) -> dict[str, Any]:
    """Compute exact Q_{00}, normalized seat reach weights w_s(I), and 4-cell player-payoff PMFs."""
    ct = dp.ctree
    check_policy(ct, ref_pol, full_support=True)
    check_policy(ct, true_opp, full_support=True)
    check_policy(ct, fitted_opp, full_support=True)
    if not np.allclose(dp.payoff_values, -dp.payoff_values[::-1], atol=1e-12):
        raise ValueError("Payoff support must be symmetric around zero")

    num_i = len(ct.info_keys)
    num_a = ct.num_actions
    num_p = len(dp.payoff_values)
    opps = (true_opp, fitted_opp)

    pmf_by_sj: dict[tuple[int, int], np.ndarray] = {}
    reach_by_si: dict[tuple[int, int], np.ndarray] = {}
    for s in (0, 1):
        for k in (0, 1):
            pol0, pol1 = (ref_pol, opps[k]) if s == 0 else (opps[k], ref_pol)
            pmf_k, _ = _bottom_up_pmf_and_ev(dp, pol0, pol1)
            pmf_by_sj[(s, k)] = pmf_k if s == 0 else pmf_k[:, ::-1]
            reach_by_si[(s, k)] = _top_down_reach(dp, pol0, pol1)

    cell_pmfs: dict[str, np.ndarray] = {}
    q00 = np.zeros((num_i, num_a), dtype=np.float64)
    seat_weights = np.zeros((2, num_i), dtype=np.float64)

    for cell in CELLS:
        i_bit, j_bit = int(cell[0]), int(cell[1])
        out_pmf = np.zeros((num_i, num_a, num_p), dtype=np.float64)
        for s in (0, 1):
            hids = dp.all_dec_by_seat[s]
            infos = dp.all_dec_info_by_seat[s]
            r_vec = reach_by_si[(s, i_bit)][hids]
            w_info = np.zeros(num_i, dtype=np.float64)
            np.add.at(w_info, infos, r_vec)
            if cell == "00":
                tot = float(w_info.sum())
                if tot <= 0.0 or not np.isfinite(tot):
                    raise ValueError(f"Invalid total seat {s} reach mass: {tot}")
                seat_weights[s] = w_info / tot

            pmf_j = pmf_by_sj[(s, j_bit)]
            ch_mat = ct.hist_action_to_child[hids]
            for a in range(num_a):
                ch_a = ch_mat[:, a]
                valid = ch_a >= 0
                if not np.any(valid):
                    continue
                v_infos = infos[valid]
                weighted = r_vec[valid, None] * pmf_j[ch_a[valid]]
                np.add.at(out_pmf[:, a, :], v_infos, weighted)

            reached = (dp.info_seat == s) & (w_info > 0.0)
            if not np.all(reached[dp.info_seat == s]):
                raise ValueError(f"Unreached infoset in cell {cell} seat {s} under full-support policies")
            out_pmf[reached] /= w_info[reached, None, None]

        validate_legal_pmfs(ct, out_pmf, label=f"cell_{cell}_pmf")
        cell_pmfs[cell] = out_pmf
        if cell == "00":
            q00 = out_pmf @ dp.payoff_values

    return {
        "cell_pmfs": cell_pmfs,
        "q00": q00,
        "seat_weights": seat_weights,
    }


def exact_binary_flat_mc_row(p_win: np.ndarray, n_per_action: int) -> np.ndarray:
    """Exact Flat MC recommendation probabilities for binary {-1, +1} payoffs with equal draws n.

    Uses log-gamma binomial coefficients (safe for arbitrary n) and 7-point Gauss-Legendre
    quadrature on [0, 1] (exact for polynomials of degree up to 13, covering k <= 14 actions).
    """
    k = len(p_win)
    n = int(n_per_action)
    s_vals = np.arange(n + 1, dtype=np.int64)
    lg_n = lgamma(n + 1)
    log_c = np.array([lg_n - lgamma(int(s) + 1) - lgamma(n - int(s) + 1) for s in s_vals], dtype=np.float64)

    pmfs = np.zeros((k, n + 1), dtype=np.float64)
    cdfs = np.zeros((k, n + 1), dtype=np.float64)
    for a in range(k):
        p = float(p_win[a])
        if not np.isfinite(p) or p < -1e-12 or p > 1.0 + 1e-12:
            raise ValueError(f"Invalid win probability: {p}")
        p = float(np.clip(p, 0.0, 1.0))
        if p == 0.0:
            pmfs[a, 0] = 1.0
        elif p == 1.0:
            pmfs[a, n] = 1.0
        else:
            log_p = log_c + s_vals * np.log(p) + (n - s_vals) * np.log(1.0 - p)
            pmfs[a] = np.exp(log_p)
        cdfs[a, 1:] = np.cumsum(pmfs[a, :-1])

    gl_x, gl_w = np.polynomial.legendre.leggauss(7)
    t_nodes = 0.5 * (gl_x + 1.0)
    w_nodes = 0.5 * gl_w

    gtp = cdfs[:, :, None] + pmfs[:, :, None] * t_nodes[None, None, :]
    probs = np.zeros(k, dtype=np.float64)
    for a in range(k):
        others = np.delete(gtp, a, axis=0)
        prod_other = np.prod(others, axis=0)
        integral = prod_other @ w_nodes
        probs[a] = float(np.dot(pmfs[a], integral))
    return probs / probs.sum()


def flat_mc_policy_from_pmfs(
    dp: FastTreeDP,
    pmfs: np.ndarray,
    total_budget: int,
    seed: int,
    repeats: int = 256,
) -> np.ndarray:
    """Vectorized Flat MC recommendation law from exact per-action terminal PMFs.

    Allocates total_budget evenly across k legal actions with remainder distributed uniformly
    without replacement, breaking sample-mean ties uniformly at random. Forced single-action
    infosets (k=1) take 0 draws and select the unique legal action deterministically.
    """
    ct = dp.ctree
    validate_legal_pmfs(ct, pmfs, label="flat_mc_input")
    num_i = len(ct.info_keys)
    num_a = ct.num_actions
    num_p = len(dp.payoff_values)
    rng = np.random.default_rng(int(seed))
    out = np.zeros((num_i, num_a), dtype=np.float64)

    legal_counts = ct.legal_masks.sum(axis=1)
    is_binary = (num_p == 2) and np.allclose(dp.payoff_values, [-1.0, 1.0], atol=1e-12)

    for k in np.unique(legal_counts):
        k_int = int(k)
        if k_int <= 0:
            continue
        idxs = np.flatnonzero(legal_counts == k_int)
        if k_int == 1:
            for ii in idxs:
                a0 = int(np.flatnonzero(ct.legal_masks[ii])[0])
                out[ii, a0] = 1.0
            continue

        m_cnt = len(idxs)
        leg_acts = np.array([np.flatnonzero(ct.legal_masks[ii]) for ii in idxs], dtype=np.int32)
        sub_pmf = pmfs[idxs[:, None], leg_acts]  # [M, k, P]

        base_n = total_budget // k_int
        rem = total_budget % k_int

        n_mat = np.full((m_cnt, repeats, k_int), base_n, dtype=np.int32)
        if rem > 0:
            keys = rng.random((m_cnt, repeats, k_int))
            top_rem = np.argpartition(keys, -rem, axis=2)[:, :, -rem:]
            np.put_along_axis(n_mat, top_rem, base_n + 1, axis=2)

        if is_binary:
            p_raw = sub_pmf[:, :, 1]
            if not np.isfinite(p_raw).all() or np.any(p_raw < -1e-12) or np.any(p_raw > 1.0 + 1e-12):
                raise ValueError("Invalid binary win probabilities in flat_mc_policy_from_pmfs")
            p_win = np.clip(p_raw, 0.0, 1.0)[:, None, :]
            wins = rng.binomial(n_mat, np.broadcast_to(p_win, n_mat.shape))
            means = (2.0 * wins - n_mat) / n_mat.astype(np.float64)
        else:
            means = np.zeros((m_cnt, repeats, k_int), dtype=np.float64)
            payoffs = dp.payoff_values
            for ii_loc in range(m_cnt):
                for a_loc in range(k_int):
                    p_raw = sub_pmf[ii_loc, a_loc]
                    s_p = float(p_raw.sum())
                    if not np.isfinite(p_raw).all() or float(np.min(p_raw)) < -1e-12 or abs(s_p - 1.0) > 1e-9:
                        raise ValueError(f"Invalid PMF at loc ({ii_loc},{a_loc}): min={np.min(p_raw)}, sum={s_p}")
                    p_vec = np.clip(p_raw, 0.0, 1.0)
                    p_vec = p_vec / float(p_vec.sum())
                    n_col = n_mat[ii_loc, :, a_loc]
                    if rem == 0:
                        counts = rng.multinomial(base_n, p_vec, size=repeats)
                        means[ii_loc, :, a_loc] = (counts @ payoffs) / float(base_n)
                    else:
                        mask_hi = n_col == (base_n + 1)
                        n_hi = int(mask_hi.sum())
                        n_lo = repeats - n_hi
                        if n_hi > 0:
                            c_hi = rng.multinomial(base_n + 1, p_vec, size=n_hi)
                            means[ii_loc, mask_hi, a_loc] = (c_hi @ payoffs) / float(base_n + 1)
                        if n_lo > 0:
                            c_lo = rng.multinomial(base_n, p_vec, size=n_lo)
                            means[ii_loc, ~mask_hi, a_loc] = (c_lo @ payoffs) / float(base_n)

        max_val = np.max(means, axis=2, keepdims=True)
        is_max = np.abs(means - max_val) <= 1e-12
        tie_noise = rng.random(means.shape)
        chosen_loc = np.argmax(np.where(is_max, tie_noise + 1.0, -1.0), axis=2)

        for a_loc in range(k_int):
            freq = np.mean(chosen_loc == a_loc, axis=1)
            out[idxs, leg_acts[:, a_loc]] = freq

    check_policy(ct, out, full_support=False)
    return out


def compute_reference_simple_regret(
    dp: FastTreeDP,
    q00: np.ndarray,
    seat_weights: np.ndarray,
    rec_pol: np.ndarray,
) -> float:
    """Equal-seat reference simple regret R(N) = 0.5 * sum_s sum_I w_s(I) (max_a Q00 - sum_a P Q00)."""
    ct = dp.ctree
    check_policy(ct, rec_pol, full_support=False)
    q_masked = np.where(ct.legal_masks, q00, -np.inf)
    q_star = np.max(q_masked, axis=1)
    q_play = np.sum(np.where(ct.legal_masks, rec_pol * q00, 0.0), axis=1)
    local_regret = np.maximum(0.0, q_star - q_play)
    r0 = float(np.dot(seat_weights[0], local_regret))
    r1 = float(np.dot(seat_weights[1], local_regret))
    val = 0.5 * (r0 + r1)
    if not np.isfinite(val):
        raise ValueError(f"Non-finite simple regret: {val}")
    return val


def evaluate_four_cells_batch(
    dp: FastTreeDP,
    ref_pol: np.ndarray,
    true_opp: np.ndarray,
    fitted_opp: np.ndarray,
    budgets: tuple[int, ...] = STAGE1_BUDGETS,
    mc_seed: int = 0,
    mc_repeats: int = 256,
) -> dict[str, Any]:
    """Evaluate all 4 cells across budgets: exact R_{ij}(N), D_{ij}, H, I, and closed-loop Delta V."""
    bundle = compute_four_cell_pmfs_and_truth(dp, ref_pol, true_opp, fitted_opp)
    q00 = bundle["q00"]
    seat_weights = bundle["seat_weights"]
    cell_pmfs = bundle["cell_pmfs"]

    legal_counts = dp.ctree.legal_masks.sum(axis=1)
    forced_infosets = int(np.sum(legal_counts == 1))
    non_forced_infosets = int(np.sum(legal_counts > 1))

    lo_b, hi_b = budgets[0], budgets[-1]
    regrets: dict[str, dict[str, float]] = {c: {} for c in CELLS}
    values: dict[str, dict[str, float]] = {c: {} for c in CELLS}
    eval_substreams: dict[str, dict[str, int]] = {c: {} for c in CELLS}

    for ci, cell in enumerate(CELLS):
        for bi, b in enumerate(budgets):
            seed_cb = int(mc_seed) + ci * 1009 + bi * 37
            eval_substreams[cell][str(b)] = seed_cb
            rec_pol = flat_mc_policy_from_pmfs(dp, cell_pmfs[cell], b, seed=seed_cb, repeats=mc_repeats)
            regrets[cell][str(b)] = float(compute_reference_simple_regret(dp, q00, seat_weights, rec_pol))
            values[cell][str(b)] = float(fast_seat_averaged_return(dp, rec_pol, true_opp))

    D = {c: float(regrets[c][str(hi_b)] - regrets[c][str(lo_b)]) for c in CELLS}
    dV = {c: float(values[c][str(hi_b)] - values[c][str(lo_b)]) for c in CELLS}
    H = float(D["11"] - D["00"])
    I_inter = float(D["11"] - D["10"] - D["01"] + D["00"])

    return {
        "budgets": list(budgets),
        "mc_repeats": int(mc_repeats),
        "forced_action_infosets_zero_draws": forced_infosets,
        "non_forced_infosets": non_forced_infosets,
        "eval_substreams": eval_substreams,
        "R": regrets,
        "V": values,
        "D": D,
        "dV": dV,
        "H": H,
        "I": I_inter,
    }


def paired_seed_bootstrap_gate(
    per_seed_records: dict[str, list[dict[str, Any]]],
    delta_threshold: float,
    replicates: int = 10000,
    bootstrap_seed: int = 31099,
) -> dict[str, Any]:
    """Within-seed paired bootstrap across seeds with equal seed weighting (unrounded floats)."""
    seed_keys = sorted(per_seed_records.keys())
    num_seeds = len(seed_keys)
    if num_seeds < 1:
        raise ValueError("At least one seed is required for bootstrap gate")
    h_arrs = [np.array([float(r["H"]) for r in per_seed_records[k]], dtype=np.float64) for k in seed_keys]
    i_arrs = [np.array([float(r["I"]) for r in per_seed_records[k]], dtype=np.float64) for k in seed_keys]
    dv_arrs = [np.array([float(r["dV11"]) for r in per_seed_records[k]], dtype=np.float64) for k in seed_keys]

    for arr in (*h_arrs, *i_arrs, *dv_arrs):
        if arr.size == 0 or not np.isfinite(arr).all():
            raise ValueError("Non-finite or empty batch values in paired_seed_bootstrap_gate")

    h_mean = float(np.mean([a.mean() for a in h_arrs]))
    i_mean = float(np.mean([a.mean() for a in i_arrs]))
    dv_mean = float(np.mean([a.mean() for a in dv_arrs]))

    rng = np.random.default_rng(int(bootstrap_seed))
    boot_h = np.zeros(replicates, dtype=np.float64)
    boot_i = np.zeros(replicates, dtype=np.float64)
    boot_dv = np.zeros(replicates, dtype=np.float64)

    for s_idx in range(num_seeds):
        n_b = len(h_arrs[s_idx])
        draw = rng.integers(0, n_b, size=(replicates, n_b))
        boot_h += h_arrs[s_idx][draw].mean(axis=1) / num_seeds
        boot_i += i_arrs[s_idx][draw].mean(axis=1) / num_seeds
        boot_dv += dv_arrs[s_idx][draw].mean(axis=1) / num_seeds

    h_ci = [float(np.percentile(boot_h, 2.5)), float(np.percentile(boot_h, 97.5))]
    i_ci = [float(np.percentile(boot_i, 2.5)), float(np.percentile(boot_i, 97.5))]
    dv_ci = [float(np.percentile(boot_dv, 2.5)), float(np.percentile(boot_dv, 97.5))]

    pass_h = (h_ci[0] > 0.0) and (h_mean >= delta_threshold)
    pass_i = ((i_ci[0] > 0.0) or (i_ci[1] < 0.0)) and (abs(i_mean) >= delta_threshold)

    return {
        "replicates": int(replicates),
        "bootstrap_seed": int(bootstrap_seed),
        "delta_threshold": float(delta_threshold),
        "H": {"mean": h_mean, "ci95": h_ci, "passes": bool(pass_h)},
        "I": {"mean": i_mean, "ci95": i_ci, "passes": bool(pass_i)},
        "dV11": {"mean": dv_mean, "ci95": dv_ci},
        "passes_effect_gate": bool(pass_h or pass_i),
    }


def verify_stage1_receipt_math(receipt: dict[str, Any]) -> None:
    """Recompute every batch's D, dV, H, I and each config's bootstrap gate from raw R/V."""
    cfg = receipt["config"]
    budgets = [str(b) for b in cfg["budgets"]]
    lo_b, hi_b = budgets[0], budgets[-1]
    expected_seeds = [str(s) for s in cfg["pilot_seeds"]]
    expected_batches = int(cfg["batches_per_seed"])

    for cfg_key, entry in receipt["results"].items():
        gk = entry["game"]
        per_seed = entry["per_seed"]
        if sorted(per_seed.keys()) != sorted(expected_seeds):
            raise ValueError(f"{cfg_key}: seed mismatch {sorted(per_seed.keys())} != {sorted(expected_seeds)}")
        recomputed_per_seed: dict[str, list[dict[str, Any]]] = {}
        for sd in expected_seeds:
            batches = per_seed[sd]
            if len(batches) != expected_batches:
                raise ValueError(f"{cfg_key} seed {sd}: expected {expected_batches} batches, got {len(batches)}")
            reps = [int(b["rep"]) for b in batches]
            if reps != list(range(expected_batches)):
                raise ValueError(f"{cfg_key} seed {sd}: duplicate or missing batch indices {reps}")
            re_list = []
            for b in batches:
                R = b["R"]
                V = b["V"]
                for cell in CELLS:
                    if set(R[cell].keys()) != set(budgets) or set(V[cell].keys()) != set(budgets):
                        raise ValueError(f"{cfg_key} seed {sd} rep {b['rep']} cell {cell}: missing budget keys")
                    for bk in budgets:
                        if not (np.isfinite(R[cell][bk]) and np.isfinite(V[cell][bk])):
                            raise ValueError(f"{cfg_key} seed {sd} rep {b['rep']}: non-finite R/V")
                D = {c: float(R[c][hi_b] - R[c][lo_b]) for c in CELLS}
                dV = {c: float(V[c][hi_b] - V[c][lo_b]) for c in CELLS}
                H = float(D["11"] - D["00"])
                I_val = float(D["11"] - D["10"] - D["01"] + D["00"])
                if abs(H - float(b["H"])) > 1e-12 or abs(I_val - float(b["I"])) > 1e-12:
                    raise ValueError(f"{cfg_key} seed {sd} rep {b['rep']}: H/I recomputation mismatch")
                if abs(dV["11"] - float(b["dV11"])) > 1e-12:
                    raise ValueError(f"{cfg_key} seed {sd} rep {b['rep']}: dV11 recomputation mismatch")
                re_list.append({"H": H, "I": I_val, "dV11": dV["11"]})
            recomputed_per_seed[sd] = re_list

        re_gate = paired_seed_bootstrap_gate(
            per_seed_records=recomputed_per_seed,
            delta_threshold=STAGE1_EFFECT_DELTAS[gk],
            replicates=int(cfg["bootstrap_reps"]),
            bootstrap_seed=int(cfg["bootstrap_seed"]),
        )
        stored = entry["gate"]
        for metric in ("H", "I", "dV11"):
            if abs(re_gate[metric]["mean"] - stored[metric]["mean"]) > 1e-12:
                raise ValueError(f"{cfg_key} {metric} mean mismatch")
            for idx in (0, 1):
                if abs(re_gate[metric]["ci95"][idx] - stored[metric]["ci95"][idx]) > 1e-12:
                    raise ValueError(f"{cfg_key} {metric} ci95[{idx}] mismatch")
        if re_gate["passes_effect_gate"] != stored["passes_effect_gate"]:
            raise ValueError(f"{cfg_key}: passes_effect_gate mismatch")
