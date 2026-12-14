"""Unit tests for P2 Stage 0 preflight receipt, 6-Rank Leduc inverses, and Liar's Dice(1,6)."""
from __future__ import annotations

from fractions import Fraction as F
from pathlib import Path
import sys
import unittest

import numpy as np
import pyspiel

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import verify_p2_stage0 as v0  # noqa: E402


class P2Stage0Tests(unittest.TestCase):
    def test_stage0_receipt_verifier_passes(self):
        summary = v0.verify()
        self.assertEqual(summary["univ_6r2s_infosets"], 4032)
        self.assertEqual(summary["liars_dice_1x6_infosets"], 24576)
        self.assertEqual(summary["routing"]["univ_6r2s"], "cpu_exact_projection")
        self.assertEqual(summary["routing"]["liars_dice_1x6"], "cpu_exact_projection")

    def test_six_rank_sherman_morrison_exact_rationals(self):
        m = [2] * 6
        A1 = np.array([[F(m[j] - (1 if i == j else 0), 11) for j in range(6)] for i in range(6)], dtype=object)
        A1_inv = np.array([[F(m[j] - (11 if i == j else 0)) for j in range(6)] for i in range(6)], dtype=object)
        self.assertTrue(np.array_equal(A1 @ A1_inv, np.eye(6, dtype=int)))
        for j in range(6):
            self.assertEqual(sum(x * x for x in A1_inv[:, j]), 101)
        self.assertAlmostEqual(float(np.linalg.cond(A1.astype(float))), 11.0, places=12)

        mb = [1, 2, 2, 2, 2, 2]
        d = np.array([F(2 - (1 if i == 0 else 0), 11) for i in range(6)], dtype=object)
        A2 = np.array([[F(mb[j] - (1 if i == j else 0), 10) for j in range(6)] for i in range(6)], dtype=object)
        A2_inv = np.array([[F(mb[j] - (10 if i == j else 0)) for j in range(6)] for i in range(6)], dtype=object)
        M2 = np.diag(d) @ A2
        M2_inv = A2_inv @ np.diag([1 / x for x in d])
        self.assertTrue(np.array_equal(M2 @ M2_inv, np.eye(6, dtype=int)))

        P1_inv = np.ones((12, 12), dtype=int) - 11 * np.eye(12, dtype=int)
        for j in range(12):
            self.assertEqual(int(np.sum(P1_inv[:, j] ** 2)), 111)
        P2_inv = 11 * (np.ones((11, 11), dtype=int) - 10 * np.eye(11, dtype=int))
        self.assertEqual(int(np.max(np.sum(np.abs(P2_inv), axis=1))), 209)

    def test_liars_dice_1x6_rank1_channel_and_witness(self):
        game = pyspiel.load_game(
            "liars_dice",
            {"players": 2, "numdice": 1, "dice_sides": 6, "bidding_rule": "reset-face"},
        )
        self.assertEqual(list(game.information_state_tensor_shape()), [21])
        s0 = game.new_initial_state()
        mat = np.zeros((6, 6), dtype=float)
        for d0, _ in s0.chance_outcomes():
            s1 = s0.child(d0)
            for d1, p1 in s1.chance_outcomes():
                mat[d0, d1] = p1
        self.assertEqual(int(np.linalg.matrix_rank(mat)), 1)
        theta_a = np.array([0.2, 0.2, 0.2, 0.8, 0.8, 0.8])
        theta_b = np.array([0.8, 0.8, 0.8, 0.2, 0.2, 0.2])
        self.assertTrue(np.allclose(mat @ theta_a, mat @ theta_b, atol=1e-15))


if __name__ == "__main__":
    unittest.main()
