"""Unit tests for Propositions 6-9 adversarial edge cases and MCCFR localization receipt.

Lightweight CPU-only tests (< 1s, 0 GPU, 0 SSH, no sealed opponents touched).
"""
from __future__ import annotations

from fractions import Fraction as F
from itertools import product
import json
import math
from math import comb
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STATES = [(x, y, x * y) for x, y in product((-1, 1), repeat=2)]


def odd_majority(n: int, q: F) -> F:
    assert n % 2 == 1 and n >= 1
    return sum(comb(n, k) * (q ** k) * ((1 - q) ** (n - k)) for k in range(n // 2 + 1, n + 1))


def even_majority_uniform_tie(n: int, q: F) -> F:
    assert n % 2 == 0 and n >= 2
    m = n // 2
    strict_win = sum(comb(n, k) * (q ** k) * ((1 - q) ** (n - k)) for k in range(m + 1, n + 1))
    tie = comb(n, m) * (q ** m) * ((1 - q) ** m)
    return strict_win + F(1, 2) * tie


class InteractionAndMccfrTests(unittest.TestCase):
    def test_prop6_span_bound_and_even_sample_identity(self):
        a, d = F(1, 5), F(1, 5)
        b0 = [F(1, 4) * (1 + 2 * a * x) for x, y, _ in STATES]
        b1 = [F(1, 4) * (1 + 2 * a * x + 2 * a * y) for x, y, _ in STATES]
        r0 = [F(1, 2) + d * x / 2 for x, y, _ in STATES]
        r1 = [F(1, 2) + d * x / 2 - d * y for x, y, _ in STATES]

        self.assertEqual(sum(b0), 1)
        self.assertEqual(sum(b1), 1)
        self.assertTrue(all(0 < p < 1 for p in b0 + b1 + r0 + r1))

        q00 = sum(p * r for p, r in zip(b0, r0))
        q10 = sum(p * r for p, r in zip(b1, r0))
        q01 = sum(p * r for p, r in zip(b0, r1))
        q11 = sum(p * r for p, r in zip(b1, r1))
        self.assertEqual((q00, q10, q01, q11), (F(27, 50), F(27, 50), F(27, 50), F(23, 50)))

        db = [u - v for u, v in zip(b1, b0)]
        dr = [u - v for u, v in zip(r1, r0)]
        self.assertEqual(sum(db), 0)
        tv = sum(abs(x) for x in db) / 2
        span_dr = max(dr) - min(dr)
        inter = q11 - q10 - q01 + q00
        self.assertEqual(inter, sum(u * v for u, v in zip(db, dr)))
        self.assertEqual(abs(inter), tv * span_dr)
        self.assertEqual(abs(inter), 2 * tv * max(abs(x) for x in dr))

        dr_shifted = [v + F(3, 20) for v in dr]
        self.assertEqual(sum(u * v for u, v in zip(db, dr_shifted)), inter)
        self.assertEqual(abs(inter), tv * (max(dr_shifted) - min(dr_shifted)))
        self.assertLess(abs(inter), 2 * tv * max(abs(x) for x in dr_shifted))

        for q in (F(23, 50), F(27, 50), F(173, 400), F(47, 100), F(53, 100)):
            for m in range(1, 9):
                self.assertEqual(even_majority_uniform_tie(2 * m, q), odd_majority(2 * m - 1, q))
            for m in range(1, 8):
                diff = even_majority_uniform_tie(2 * (m + 1), q) - even_majority_uniform_tie(2 * m, q)
                self.assertEqual(diff > 0, q > F(1, 2))
                self.assertNotEqual(diff, 0)

    def test_prop7_four_worlds_joint_25pct_and_single_module_50pct(self):
        bhat_c = (F(3, 20), F(3, 20), F(3, 20))
        ghat_c = (F(-3, 20), F(-3, 20), F(-3, 20))
        # Aligned with v5 Table 2: A=Either, B=Response (10>0.5, 01<0.5), C=Belief (10<0.5, 01>0.5), D=Neither
        worlds = {
            "A": ((F(-1, 5), F(-1, 5), F(1, 5)), (F(0), F(0), F(1, 5))),
            "B": ((F(1, 5), F(1, 5), F(-1, 5)), (F(1, 5), F(0), F(0))),
            "C": ((F(-1, 5), F(-1, 5), F(1, 5)), (F(-1, 5), F(0), F(0))),
            "D": ((F(1, 5), F(1, 5), F(-1, 5)), (F(0), F(0), F(-1, 5))),
        }
        sign_pairs = {}
        for name, (bc, gc) in worlds.items():
            for s in (1, -1):
                p_sig = [F(1, 2) * (1 + s * sum(u * c for u, c in zip(z, bc))) for z in STATES]
                r_true = [F(1, 2) + s * sum(u * c for u, c in zip(z, gc)) for z in STATES]
                p_hat = [F(1, 2) * (1 + s * sum(u * c for u, c in zip(z, bhat_c))) for z in STATES]
                r_hat = [F(1, 2) + s * sum(u * c for u, c in zip(z, ghat_c)) for z in STATES]
                self.assertTrue(all(0 < v < 1 for v in p_sig + r_true + p_hat + r_hat))
                self.assertEqual(sum(p_sig) / 4, F(1, 2))
                b_true, b_hat = [p / 2 for p in p_sig], [p / 2 for p in p_hat]
                q00 = sum(b * r for b, r in zip(b_true, r_true))
                q10 = sum(b * r for b, r in zip(b_hat, r_true))
                q01 = sum(b * r for b, r in zip(b_true, r_hat))
                q11 = sum(b * r for b, r in zip(b_hat, r_hat))
                self.assertEqual(q00, F(27, 50))
                self.assertEqual(q11, F(173, 400))
                pair = (q10 > F(1, 2), q01 > F(1, 2))
                if s == 1:
                    sign_pairs[name] = pair
                else:
                    self.assertEqual(sign_pairs[name], pair)

        self.assertEqual(len(set(sign_pairs.values())), 4)
        self.assertEqual(F(sum(1 for _, (_, s01) in sign_pairs.items() if s01), 4), F(1, 2))
        self.assertEqual(F(sum(1 for _, (s10, _) in sign_pairs.items() if s10), 4), F(1, 2))
        self.assertEqual(sign_pairs["A"], (True, True))
        self.assertEqual(sign_pairs["B"], (True, False))
        self.assertEqual(sign_pairs["C"], (False, True))
        self.assertEqual(sign_pairs["D"], (False, False))

    def test_prop8_rank_isomorphic_and_full_6card_leduc_matrices(self):
        # Full 6-card un-isomorphic Leduc Round 1: (J_6 - I_6)/5, inv = J_6 - 5 I_6
        a1_6 = np.array([[F(0) if i == j else F(1, 5) for j in range(6)] for i in range(6)], dtype=object)
        inv1_6 = np.array([[F(-4) if i == j else F(1) for j in range(6)] for i in range(6)], dtype=object)
        self.assertTrue(np.array_equal(a1_6 @ inv1_6, np.eye(6, dtype=int)))
        self.assertAlmostEqual(float(np.linalg.cond(a1_6.astype(float))), 5.0, places=10)

        # Full 6-card un-isomorphic Leduc Round 2 (5 remaining cards): (J_5 - I_5)/4
        a2_5 = np.array([[F(0) if i == j else F(1, 4) for j in range(5)] for i in range(5)], dtype=object)
        inv2_5 = np.array([[F(-3) if i == j else F(1) for j in range(5)] for i in range(5)], dtype=object)
        self.assertTrue(np.array_equal(a2_5 @ inv2_5, np.eye(5, dtype=int)))
        self.assertAlmostEqual(float(np.linalg.cond(a2_5.astype(float))), 4.0, places=10)

        # Rank-isomorphic Round 1 and Round 2 exact inverses
        a1 = np.array([[F(1, 5), F(2, 5), F(2, 5)], [F(2, 5), F(1, 5), F(2, 5)], [F(2, 5), F(2, 5), F(1, 5)]], dtype=object)
        a1_inv = np.array([[F(-3), F(2), F(2)], [F(2), F(-3), F(2)], [F(2), F(2), F(-3)]], dtype=object)
        self.assertTrue(np.array_equal(a1 @ a1_inv, np.eye(3, dtype=int)))

        mc = np.array([[F(0), F(2, 20), F(2, 20)], [F(2, 20), F(2, 20), F(4, 20)], [F(2, 20), F(4, 20), F(2, 20)]], dtype=object)
        mc_inv = np.array([[F(-15), F(5), F(5)], [F(5), F(-5), F(5)], [F(5), F(5), F(-5)]], dtype=object)
        self.assertTrue(np.array_equal(mc @ mc_inv, np.eye(3, dtype=int)))

    def test_prop9_kl_bound_horvitz_thompson_and_block_counterexample(self):
        for x in np.linspace(1e-5, 0.25, 250):
            p, q = 0.5 + x, 0.5 - x
            kl = p * math.log(p / q) + q * math.log(q / p)
            chi2 = (4.0 * x * x) / (0.25 - x * x)
            self.assertLessEqual(kl, chi2 + 1e-15)
            self.assertLessEqual(chi2, (64.0 / 3.0) * x * x + 1e-14)

        A = np.array([[1, 2, 2], [2, 1, 2], [2, 2, 1]], dtype=float) / 5.0
        A_inv = np.linalg.inv(A)
        pi = np.array([0.10, 0.25, 0.35], dtype=float)
        p_null = 1.0 - pi.sum()

        for theta in (np.array([0.5, 0.5, 0.5]), np.array([0.3, 0.5, 0.8])):
            q = A @ theta
            mean_z = p_null * np.full(3, 0.5)
            second_z = p_null * np.outer(np.full(3, 0.5), np.full(3, 0.5))
            for i in range(3):
                for y, py in ((1.0, q[i]), (0.0, 1.0 - q[i])):
                    z = np.full(3, 0.5)
                    z[i] += (y - 0.5) / pi[i]
                    prob = pi[i] * py
                    mean_z += prob * z
                    second_z += prob * np.outer(z, z)
            np.testing.assert_allclose(A_inv @ mean_z, theta, atol=1e-14)
            if np.allclose(theta, 0.5):
                cov_z_1 = second_z - np.outer(mean_z, mean_z)
                cov_theta_1 = A_inv @ cov_z_1 @ A_inv.T
                B = A_inv @ np.diag(1.0 / np.sqrt(pi))
                np.testing.assert_allclose(cov_theta_1, (B @ B.T) / 4.0, atol=1e-14)

        for eps in (0.1, 0.02, 0.005):
            H_eps = np.array([[0.5 + eps / 2, 0.5 - eps / 2], [0.5 - eps / 2, 0.5 + eps / 2]])
            M = np.block([[np.array([[1.0]]), np.zeros((1, 2))], [np.zeros((2, 1)), H_eps]])
            pi_blk = np.array([eps * eps, (1.0 - eps * eps) / 2.0, (1.0 - eps * eps) / 2.0])
            B_blk = np.linalg.inv(M) @ np.diag(1.0 / np.sqrt(pi_blk))
            self.assertLess(float(np.linalg.norm(B_blk, 2) ** 2), 5.0 / (eps * eps))
            self.assertGreater(float(np.linalg.norm(np.linalg.inv(M), np.inf) ** 2 / pi_blk.min()), 0.5 / (eps ** 4))

    def test_mccfr_local_receipt_conservation_and_hygiene(self):
        path = ROOT / "results/mccfr_local_2026-12-14.json"
        data = json.loads(path.read_bytes())
        self.assertEqual(data["status"], "DEVELOPMENT_ONLY")
        self.assertFalse(data["sealed_opponents_touched"])
        self.assertEqual(list(data["seeds"].keys()), ["1", "101", "102", "103", "104", "105"])
        self.assertEqual(len(data["infos"]), 288)
        self.assertEqual(len(data["pairs"]), 672)

        for seed, srec in data["seeds"].items():
            self.assertEqual(list(srec["cells"].keys()), ["00", "10", "01", "11"])
            for cell in ("00", "10", "01", "11"):
                for mode in ("reference", "aligned"):
                    plan = srec["cells"][cell][mode]
                    self.assertAlmostEqual(sum(plan["forward"]), plan["delta"], places=12, msg=f"{seed}/{cell}/{mode} fwd")
                    self.assertAlmostEqual(sum(plan["reverse"]), plan["delta"], places=12, msg=f"{seed}/{cell}/{mode} rev")
            for order in ("forward", "reverse"):
                loc = srec["local"][order]
                recon = (
                    np.array(loc["matched"])
                    + np.array(loc["belief"])
                    + np.array(loc["response"])
                    + np.array(loc["interaction"])
                )
                np.testing.assert_allclose(recon, np.array(loc["G11"]), atol=1e-12)

        conc = data["concentration"]["aligned_forward"]["info"]
        self.assertEqual(conc["common"], [1, 19])
        self.assertFalse(conc["passes"])


    def test_prop8_general_multistreet_sherman_morrison_and_liars_dice_rank1(self):
        # Any single-private-card without-replacement deck with remaining multiplicities m_r >= 1 (M = sum m >= 2)
        # satisfies A(m) = (1 m^T - I_K)/(M-1) with exact integer inverse A(m)^-1 = 1 m^T - (M-1) I_K.
        decks = [
            [2, 2, 2],                         # Leduc R1 (K=3, M=6)
            [1, 2, 2],                         # Leduc R2 after J (K=3, M=5)
            [2] * 6,                           # 6-rank 2-suit R1 (K=6, M=12)
            [1, 2, 2, 2, 2, 2],                # 6-rank 2-suit R2 (K=6, M=11)
            [4] * 13,                          # 52-card R1 (K=13, M=52)
            [3, 3, 3] + [4] * 10,              # 52-card Flop (3 distinct ranks, M=49)
            [2, 3] + [4] * 11,                 # 52-card Flop (pair + 1, M=49)
            [3] + [4] * 11,                    # 52-card River with 1 rank exhausted (12 active, M=47)
        ]
        for m in decks:
            K, M = len(m), sum(m)
            A = np.array([[F(m[j] - (1 if i == j else 0), M - 1) for j in range(K)] for i in range(K)], dtype=object)
            A_inv = np.array([[F(m[j] - (M - 1 if i == j else 0)) for j in range(K)] for i in range(K)], dtype=object)
            self.assertTrue(all(sum(A[i]) == 1 for i in range(K)))
            self.assertTrue(np.array_equal(A @ A_inv, np.eye(K, dtype=int)))
            self.assertTrue(np.array_equal(A_inv @ A, np.eye(K, dtype=int)))
            if len(set(m)) == 1:
                # Uniform remaining deck: exact spectral condition number is M - 1
                self.assertAlmostEqual(float(np.linalg.cond(A.astype(float))), float(M - 1), places=10)

        # Verify joint board matrix factorization M_c = diag(d) @ A(m) on Leduc (K=3, s=2)
        d_vec = np.array([F(1, 5), F(2, 5), F(2, 5)], dtype=object)
        m_r2 = [1, 2, 2]
        A_r2 = np.array([[F(m_r2[j] - (1 if i == j else 0), 4) for j in range(3)] for i in range(3)], dtype=object)
        M_c = np.diag(d_vec) @ A_r2
        M_c_inv = np.array([[F(m_r2[j] - (4 if i == j else 0)) for j in range(3)] for i in range(3)], dtype=object) @ np.diag([1 / x for x in d_vec])
        self.assertTrue(np.array_equal(M_c @ M_c_inv, np.eye(3, dtype=int)))

        # Independent-deal contrast (Liar's Dice): P(opp_die | own_die) is strictly rank-1 (non-invertible)
        for sides in (3, 6):
            A_dice = np.full((sides, sides), 1.0 / sides)
            self.assertEqual(int(np.linalg.matrix_rank(A_dice)), 1)


if __name__ == "__main__":
    unittest.main()
