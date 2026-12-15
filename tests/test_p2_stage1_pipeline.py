"""Unit tests for P2 Stage 1 marginal-NLL trainer, vectorized tree DP, and 4-cell Flat MC gate."""
from __future__ import annotations

import math
import unittest

import numpy as np
import pyspiel

from src.p2_stage1_engine import (
    HAS_TORCH,
    OpponentModelNet,
    apply_legal_smoothing,
    compile_tree,
    exact_closed_loop_ev0,
    exact_root_q_values,
)
from src.p2_stage1_eval import (
    build_fast_tree_dp,
    compute_four_cell_pmfs_and_truth,
    evaluate_four_cells_batch,
    exact_binary_flat_mc_row,
    fast_exact_ev0,
    fast_seat_averaged_return,
    flat_mc_policy_from_pmfs,
    paired_seed_bootstrap_gate,
)
from src.p2_stage1_train import (
    build_history_index,
    evaluate_marginal_nll,
    hash_visible_hands,
    sample_visible_hands,
    train_neural_opponent,
)

HAS_UNIVERSAL_POKER = any(g.short_name == "universal_poker" for g in pyspiel.registered_games())


def _bruteforce_marginal_nll(probs_table: np.ndarray, records) -> float:
    total = 0.0
    for rec in records:
        branch_lls = []
        for lp, steps in zip(rec.compat_log_priors, rec.compat_steps):
            ll = float(lp)
            for ii, act in steps:
                ll += math.log(max(float(probs_table[ii, act]), 1e-30))
            branch_lls.append(ll)
        m = max(branch_lls)
        hand_ll = m + math.log(sum(math.exp(x - m) for x in branch_lls))
        total -= hand_ll
    return total / len(records)


class P2Stage1PipelineTests(unittest.TestCase):
    def test_fast_dp_matches_recursive_exact_ev_and_q0(self):
        games = ("liars_dice_1x6", "univ_6r2s") if HAS_UNIVERSAL_POKER else ("liars_dice_1x6",)
        rng = np.random.default_rng(12345)
        for gk in games:
            ctree = compile_tree(gk)
            dp = build_fast_tree_dp(ctree)
            pol0 = apply_legal_smoothing(ctree, rng.random((len(ctree.info_keys), ctree.num_actions)), smooth=0.1)
            pol1 = apply_legal_smoothing(ctree, rng.random((len(ctree.info_keys), ctree.num_actions)), smooth=0.1)

            ev_fast = fast_exact_ev0(dp, pol0, pol1)
            ev_ref = exact_closed_loop_ev0(ctree, pol0, pol1)
            self.assertAlmostEqual(ev_fast, ev_ref, places=12)

            bundle = compute_four_cell_pmfs_and_truth(dp, pol0, pol1, pol1)
            q00 = bundle["q00"]
            q0_ref = exact_root_q_values(ctree, pol0, pol1)
            seat0_mask = (dp.info_seat == 0)[:, None] & ctree.legal_masks
            max_q_err = float(np.max(np.abs(q00[seat0_mask] - q0_ref[seat0_mask])))
            self.assertLess(max_q_err, 1e-11)

            # Seat-averaged return of symmetric identical policy vs itself must be 0.0
            self.assertAlmostEqual(fast_seat_averaged_return(dp, pol0, pol0), 0.0, places=12)

    def test_exact_binary_flat_mc_matches_vectorized_sampler(self):
        p_win = np.array([0.42, 0.55, 0.50, 0.61])
        exact = exact_binary_flat_mc_row(p_win, n_per_action=16)
        self.assertAlmostEqual(float(exact.sum()), 1.0, places=12)
        self.assertGreater(exact[3], exact[1])
        self.assertGreater(exact[1], exact[2])
        self.assertGreater(exact[2], exact[0])

        # Verify against vectorized sampler on a synthetic binary-payoff check via liars_dice_1x6
        ctree = compile_tree("liars_dice_1x6")
        dp = build_fast_tree_dp(ctree)
        unif = apply_legal_smoothing(ctree, ctree.legal_masks.astype(np.float64), smooth=0.0)
        bundle = compute_four_cell_pmfs_and_truth(dp, unif, unif, unif)
        pmf00 = bundle["cell_pmfs"]["00"]
        rec = flat_mc_policy_from_pmfs(dp, pmf00, total_budget=64, seed=77, repeats=2000)

        # Pick an infoset with k=4 legal actions (64 % 4 == 0 => exact n=16 draws per action)
        k4_idxs = np.flatnonzero(ctree.legal_masks.sum(axis=1) == 4)
        self.assertGreater(len(k4_idxs), 0)
        ii = int(k4_idxs[0])
        leg = np.flatnonzero(ctree.legal_masks[ii])
        exact_row = exact_binary_flat_mc_row(pmf00[ii, leg, 1], n_per_action=16)
        mc_row = rec[ii, leg]
        self.assertLess(float(np.max(np.abs(mc_row - exact_row))), 0.035)

    def test_four_cell_algebra_and_bootstrap_gate(self):
        ctree = compile_tree("liars_dice_1x6")
        dp = build_fast_tree_dp(ctree)
        rng = np.random.default_rng(2026)
        ref = apply_legal_smoothing(ctree, ctree.legal_masks.astype(np.float64), smooth=0.0)
        opp_true = apply_legal_smoothing(ctree, rng.random((len(ctree.info_keys), ctree.num_actions)), smooth=0.05)
        opp_fit = apply_legal_smoothing(ctree, rng.random((len(ctree.info_keys), ctree.num_actions)), smooth=0.05)

        ev = evaluate_four_cells_batch(dp, ref, opp_true, opp_fit, budgets=(64, 256), mc_seed=99, mc_repeats=32)
        self.assertAlmostEqual(ev["H"], ev["D"]["11"] - ev["D"]["00"], places=12)
        self.assertAlmostEqual(
            ev["I"], ev["D"]["11"] - ev["D"]["10"] - ev["D"]["01"] + ev["D"]["00"], places=12
        )

        # Deterministic bootstrap gate check
        synth = {
            "31001": [{"H": 0.012 + 0.001 * i, "I": 0.006, "dV11": -0.02} for i in range(16)],
            "31002": [{"H": 0.010 + 0.001 * i, "I": 0.005, "dV11": -0.01} for i in range(16)],
        }
        g1 = paired_seed_bootstrap_gate(synth, delta_threshold=0.005, replicates=2000, bootstrap_seed=31099)
        g2 = paired_seed_bootstrap_gate(synth, delta_threshold=0.005, replicates=2000, bootstrap_seed=31099)
        self.assertEqual(g1, g2)
        self.assertTrue(g1["passes_effect_gate"])
        self.assertTrue(g1["H"]["passes"])

    @unittest.skipUnless(HAS_TORCH, "PyTorch required for marginal NLL and neural trainer tests")
    def test_exact_marginal_nll_and_training_descent(self):
        import torch

        games = ("liars_dice_1x6", "univ_6r2s") if HAS_UNIVERSAL_POKER else ("liars_dice_1x6",)
        for gk in games:
            ctree = compile_tree(gk)
            hindex = build_history_index(ctree)
            unif = apply_legal_smoothing(ctree, ctree.legal_masks.astype(np.float64), smooth=0.0)
            rng = np.random.default_rng(777)
            opp = apply_legal_smoothing(ctree, rng.random((len(ctree.info_keys), ctree.num_actions)), smooth=0.05)

            for masked in (False, True):
                recs = sample_visible_hands(ctree, hindex, unif, opp, num_hands=32, seed=42, masked=masked)
                self.assertEqual(len(recs), 32)
                self.assertEqual(len(hash_visible_hands(recs)), 64)
                if masked:
                    expected_len = 6 if gk == "liars_dice_1x6" else None
                    for r in recs:
                        if expected_len is not None:
                            self.assertEqual(len(r.compat_types), expected_len)
                        else:
                            self.assertIn(len(r.compat_types), (10, 11))

                torch.manual_seed(11)
                net = OpponentModelNet(ctree.info_dim, ctree.num_actions, capacity="S")
                x = torch.from_numpy(ctree.info_tensors)
                m = torch.from_numpy(ctree.legal_masks)
                with torch.no_grad():
                    logits = net(x)
                    probs = torch.softmax(torch.where(m, logits, torch.tensor(-1e9)), dim=-1).numpy()
                nll_vec = evaluate_marginal_nll(net, ctree, recs, torch.device("cpu"))
                nll_ref = _bruteforce_marginal_nll(probs, recs)
                self.assertAlmostEqual(nll_vec, nll_ref, places=5)

            # Check training descent on S and M
            train_recs = sample_visible_hands(ctree, hindex, unif, opp, num_hands=64, seed=101, masked=False)
            val_recs = sample_visible_hands(ctree, hindex, unif, opp, num_hands=32, seed=102, masked=False)
            for cap in ("S", "M"):
                _, fitted_pol, metrics = train_neural_opponent(
                    ctree=ctree,
                    train_records=train_recs,
                    val_records=val_recs,
                    capacity=cap,
                    train_seed=202,
                    device_str="cpu",
                    lr=3e-3,
                    batch_size=32,
                    epochs=8,
                    smooth=0.05,
                )
                self.assertLess(metrics["final_train_nll"], metrics["initial_train_nll"])
                self.assertIsNotNone(metrics["val_nll"])
                self.assertTrue(np.allclose(fitted_pol.sum(axis=1), 1.0, atol=1e-12))


if __name__ == "__main__":
    unittest.main()
