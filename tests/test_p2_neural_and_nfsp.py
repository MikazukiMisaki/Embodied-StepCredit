"""Unit tests for P2 causal prefix features, S/M/L neural models, and NFSP opponent generator."""
from __future__ import annotations

import unittest

import numpy as np
import pyspiel

from src.p2_neural_models import (
    ALL_CAPACITIES,
    benchmark_p2_batch_inference,
    build_p2_model,
    build_prefix_features,
    count_parameters,
    train_p2_neural_opponent,
)
from src.p2_nfsp import ReservoirBuffer, train_nfsp_opponent
from src.p2_stage1_engine import HAS_TORCH, apply_legal_smoothing, compile_tree
from src.p2_stage1_train import build_history_index, sample_visible_hands

HAS_UNIVERSAL_POKER = any(g.short_name == "universal_poker" for g in pyspiel.registered_games())


class P2NeuralAndNFSPTests(unittest.TestCase):
    def test_prefix_features_zero_collisions_and_valid_lengths(self):
        games = ("liars_dice_1x6", "univ_6r2s") if HAS_UNIVERSAL_POKER else ("liars_dice_1x6",)
        for gk in games:
            ctree = compile_tree(gk)
            feats = build_prefix_features(ctree)
            self.assertEqual(feats.seq_tokens.shape[0], len(ctree.info_keys))
            self.assertTrue(np.all(feats.seq_lens >= 2))
            self.assertTrue(np.all(feats.seq_lens <= feats.max_seq_len))
            # All positions beyond seq_len must be PAD (0)
            for i in range(0, len(ctree.info_keys), max(1, len(ctree.info_keys) // 200)):
                L = int(feats.seq_lens[i])
                self.assertTrue(np.all(feats.seq_tokens[i, :L] > 0))
                if L < feats.max_seq_len:
                    self.assertTrue(np.all(feats.seq_tokens[i, L:] == 0))

    def test_reservoir_buffer_bounds(self):
        rng = np.random.default_rng(123)
        buf = ReservoirBuffer(capacity=16)
        for i in range(100):
            buf.add(rng, i, i % 3)
        self.assertEqual(buf.size, 16)
        self.assertEqual(buf.seen, 100)
        si, sa = buf.sample(rng, 8)
        self.assertEqual(len(si), 8)
        self.assertEqual(len(sa), 8)

    @unittest.skipUnless(HAS_TORCH, "PyTorch required for S/M/L model and causality tests")
    def test_sml_architectures_causality_and_training_descent(self):
        import torch

        gk = "univ_6r2s" if HAS_UNIVERSAL_POKER else "liars_dice_1x6"
        ctree = compile_tree(gk)
        hindex = build_history_index(ctree)
        feats = build_prefix_features(ctree, hindex)

        # Verify parameter scaling S < M < L and strict causality of M and L
        param_counts = {}
        for cap in ALL_CAPACITIES:
            torch.manual_seed(42)
            model = build_p2_model(cap, feats).eval()
            param_counts[cap] = count_parameters(model)

            # Causality check on short sequences (< max_seq_len)
            short_idxs = np.flatnonzero(feats.seq_lens < feats.max_seq_len)[:16]
            self.assertGreater(len(short_idxs), 0)
            ix = torch.from_numpy(feats.info_tensors[short_idxs])
            mk = torch.from_numpy(feats.legal_masks[short_idxs])
            st = torch.from_numpy(feats.seq_tokens[short_idxs])
            sl = torch.from_numpy(feats.seq_lens[short_idxs])

            st_perturbed = st.clone()
            for r in range(len(short_idxs)):
                L = int(sl[r].item())
                st_perturbed[r, L:] = feats.vocab_size - 1

            with torch.no_grad():
                out_orig = model(ix, mk, st, sl)
                out_pert = model(ix, mk, st_perturbed, sl)
            max_diff = float(torch.max(torch.abs(out_orig - out_pert)).item())
            self.assertLess(max_diff, 1e-6, f"Future token leakage detected in {cap}: {max_diff}")

            bench = benchmark_p2_batch_inference(model, feats, batch_size=64, warmup=1, repeats=2, use_cuda=False)
            self.assertGreater(bench["median_ms"], 0.0)

        self.assertLess(param_counts["S"], param_counts["M"])
        self.assertLess(param_counts["M"], param_counts["L"])

        # Training descent on S, M, L
        rng = np.random.default_rng(777)
        unif = apply_legal_smoothing(ctree, ctree.legal_masks.astype(np.float64), smooth=0.0)
        opp = apply_legal_smoothing(ctree, rng.random((len(ctree.info_keys), ctree.num_actions)), smooth=0.05)
        train_recs = sample_visible_hands(ctree, hindex, unif, opp, num_hands=64, seed=301, masked=False)
        val_recs = sample_visible_hands(ctree, hindex, unif, opp, num_hands=32, seed=302, masked=False)

        for cap in ALL_CAPACITIES:
            _, pol, m = train_p2_neural_opponent(
                ctree=ctree,
                feats=feats,
                train_records=train_recs,
                val_records=val_recs,
                capacity=cap,
                train_seed=401,
                device_str="cpu",
                lr=3e-3 if cap != "L" else 1e-3,
                batch_size=32,
                epochs=6,
                smooth=0.05,
            )
            self.assertLess(m["final_train_nll"], m["initial_train_nll"])
            self.assertIsNotNone(m["val_nll"])
            self.assertTrue(np.allclose(pol.sum(axis=1), 1.0, atol=1e-12))

    @unittest.skipUnless(HAS_TORCH, "PyTorch required for NFSP opponent generator tests")
    def test_nfsp_determinism_smoothing_and_seed_distinctness(self):
        games = ("univ_6r2s", "liars_dice_1x6") if HAS_UNIVERSAL_POKER else ("liars_dice_1x6",)
        for gk in games:
            ctree = compile_tree(gk)
            pol1, meta1, _ = train_nfsp_opponent(
                ctree=ctree, seed=31001, num_episodes=1024, eta=0.1, device_str="cpu", smooth=0.05
            )
            pol1_b, meta1_b, _ = train_nfsp_opponent(
                ctree=ctree, seed=31001, num_episodes=1024, eta=0.1, device_str="cpu", smooth=0.05
            )
            pol2, meta2, _ = train_nfsp_opponent(
                ctree=ctree, seed=31002, num_episodes=1024, eta=0.1, device_str="cpu", smooth=0.05
            )
            self.assertEqual(meta1["policy_sha256"], meta1_b["policy_sha256"])
            self.assertTrue(np.array_equal(pol1, pol1_b))
            self.assertNotEqual(meta1["policy_sha256"], meta2["policy_sha256"])
            self.assertGreater(meta1["rl_updates"], 0)
            self.assertGreater(meta1["sl_reservoir_size"], 0)
            self.assertGreater(meta1["sl_updates"], 0)
            self.assertIsNotNone(meta1["last_sl_loss"])
            self.assertEqual(meta1["avg_state_sha256"], meta1_b["avg_state_sha256"])
            self.assertNotEqual(meta1["avg_state_sha256"], meta2["avg_state_sha256"])
            for i in range(len(ctree.info_keys)):
                m = ctree.legal_masks[i]
                k = int(m.sum())
                self.assertAlmostEqual(float(pol1[i, m].sum()), 1.0, places=12)
                self.assertTrue(np.all(pol1[i, m] >= 0.05 / k - 1e-12))
                self.assertTrue(np.all(pol1[i, ~m] == 0.0))


if __name__ == "__main__":
    unittest.main()
