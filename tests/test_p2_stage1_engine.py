"""Unit tests for P2 Stage 1 exact projection engine, seed isolation, and neural fitters."""
from __future__ import annotations

import unittest

import numpy as np
import pyspiel

from src.p2_stage1_engine import (
    HAS_TORCH,
    PILOT_SEEDS,
    OpponentModelNet,
    apply_legal_smoothing,
    benchmark_batch_inference,
    build_pilot_opponent_pool,
    compile_tree,
    domain_seed,
    exact_closed_loop_ev0,
    exact_root_q_values,
    predict_masked_probs_cpu,
)

HAS_UNIVERSAL_POKER = any(g.short_name == "universal_poker" for g in pyspiel.registered_games())


class P2Stage1EngineTests(unittest.TestCase):
    def test_domain_seed_isolation(self):
        s1 = domain_seed("dev", "univ_6r2s", 31001, 0, "fit")
        s2 = domain_seed("dev", "univ_6r2s", 31001, 0, "eval")
        s3 = domain_seed("test_heldout", "univ_6r2s", 31001, 0, "fit")
        self.assertNotEqual(s1, s2)
        self.assertNotEqual(s1, s3)

    def test_liars_dice_exact_projection_conservation_and_reference_parity(self):
        ctree = compile_tree("liars_dice_1x6")
        unif = apply_legal_smoothing(ctree, ctree.legal_masks.astype(np.float64), smooth=0.0)
        ev_00 = exact_closed_loop_ev0(ctree, unif, unif)
        self.assertAlmostEqual(ev_00, -0.032407407407407406, places=12)

        q0 = exact_root_q_values(ctree, unif, unif)
        self.assertEqual(q0.shape, (len(ctree.info_keys), ctree.num_actions))
        for i in range(len(ctree.info_keys)):
            seat, _ = ctree.info_keys[i]
            legal_q = q0[i, ctree.legal_masks[i]]
            if seat == 0 and len(legal_q) > 0:
                self.assertTrue(np.all(np.isfinite(legal_q)))
            elif seat == 1:
                self.assertTrue(np.all(legal_q == 0.0))

    @unittest.skipUnless(HAS_UNIVERSAL_POKER, "universal_poker not compiled in this OpenSpiel build")
    def test_univ_6r2s_exact_projection_and_pilot_pool(self):
        ctree = compile_tree("univ_6r2s")
        unif = apply_legal_smoothing(ctree, ctree.legal_masks.astype(np.float64), smooth=0.0)
        self.assertAlmostEqual(exact_closed_loop_ev0(ctree, unif, unif), -0.078125, places=12)

        pool = build_pilot_opponent_pool("univ_6r2s", seeds=PILOT_SEEDS)
        self.assertIn("uniform", pool)
        for sd in PILOT_SEEDS:
            pol = pool[f"mccfr_4k_s{sd}"]
            for i in range(len(ctree.info_keys)):
                m = ctree.legal_masks[i]
                self.assertAlmostEqual(float(pol[i, m].sum()), 1.0, places=12)
                self.assertTrue(np.all(pol[i, ~m] == 0.0))

    @unittest.skipUnless(HAS_TORCH and HAS_UNIVERSAL_POKER, "PyTorch and universal_poker required")
    def test_neural_models_cpu_smoke(self):
        import torch

        ctree = compile_tree("univ_6r2s")
        for cap in ("S", "M"):
            torch_seed = domain_seed("dev", "univ_6r2s", 31001, 0, f"net_{cap}")
            torch.manual_seed(torch_seed)
            net = OpponentModelNet(ctree.info_dim, ctree.num_actions, capacity=cap)
            probs = predict_masked_probs_cpu(net, ctree, smooth=0.05)
            self.assertEqual(probs.shape, (len(ctree.info_keys), ctree.num_actions))
            bench = benchmark_batch_inference(net, ctree, batch_size=128, warmup=1, repeats=2, use_cuda=False)
            self.assertGreater(bench["median_ms"], 0.0)


if __name__ == "__main__":
    unittest.main()
