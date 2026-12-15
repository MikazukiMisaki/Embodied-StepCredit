"""Independent best-response checks and controlled P2 search and inference cases."""
from __future__ import annotations

import math
from types import SimpleNamespace
import unittest

import numpy as np
import pyspiel

from src.p2_opponents import check_policy, table_sha256
from src.p2_search_baselines import (
    TreeSearch, dirichlet_em, discrete_map, exact_best_response_value, fit_dirichlet_em,
    half_blueprint, security_certificate, solve_cs_rnr, solve_rnr,
)
from src.p2_stage1_engine import compile_tree, exact_closed_loop_ev0, load_p2_game

HAS_UNIVERSAL_POKER = "universal_poker" in pyspiel.registered_names()


def uniform(tree):
    return tree.legal_masks / tree.legal_masks.sum(axis=1, keepdims=True)


def hand(seat, *branches):
    # No hidden truth, payoff or future events are accessible through this interface.
    return SimpleNamespace(obs_seat=seat, compat_steps=branches,
                           compat_log_priors=(-math.log(len(branches)),) * len(branches))


def set_probability(table, row, action, p):
    table[row, action] = 0
    table[row] *= (1 - p) / table[row].sum()
    table[row, action] = p


def native_br(tree, table):
    game = load_p2_game(tree.game_key)
    mapping = {key: [(int(a), float(table[i, a])) for a in np.flatnonzero(tree.legal_masks[i])]
               for i, (_, key) in enumerate(tree.info_keys)}
    return [pyspiel.TabularBestResponse(game, seat, mapping).value_from_state(game.new_initial_state())
            for seat in (0, 1)]


class DiceBaselines(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tree = compile_tree("liars_dice_1x6")
        cls.uniform = uniform(cls.tree)
        cls.first = [cls.tree.info_to_idx[(0, str(d))] for d in range(1, 7)]
        cls.reply = cls.tree.info_to_idx[(1, "1 1-1")]

    def test_map_marginalizes_a_whole_hand_and_uses_prior(self):
        i, j = self.first[:2]
        x, y = [self.tree.info_to_idx[(0, f"{d} 1-1 1-2")] for d in (1, 2)]
        record = hand(1, ((i, 0), (x, 12)), ((j, 0), (y, 12)))
        correlated = self.uniform.copy()
        flat = self.uniform.copy()
        for row, action, p in ((i, 0, 0.9), (j, 0, 0.1), (x, 12, 0.9), (y, 12, 0.1)):
            set_probability(correlated, row, action, p)
            set_probability(flat, row, action, 0.6)
        # 0.5*(0.81+0.01) > 0.36. Marginalizing steps independently would select flat.
        candidates = {"flat": flat, "corr": correlated}
        self.assertIn("corr", discrete_map(self.tree, [record], candidates).candidates)
        fit = discrete_map(self.tree, [record], candidates, prior={"flat": 0.8, "corr": 0.2})
        self.assertIn("flat", fit.candidates)

    def test_dirichlet_em_hidden_counts_folds_and_shrinkage(self):
        i, j = self.first[:2]
        masked = hand(1, ((i, 0),), ((j, 0),))
        revealed = hand(1, ((i, 0),))
        fit = dirichlet_em(self.tree, [masked])
        self.assertAlmostEqual(fit[i, 0], (0.5 + 2 / 12) / 2.5)
        self.assertAlmostEqual(fit[j, 1], (2 / 12) / 2.5)
        np.testing.assert_allclose(fit[self.reply], self.uniform[self.reply])
        observed = hand(0, ((self.reply, 12),))
        ensemble = fit_dirichlet_em(self.tree, [observed, masked, revealed, observed])
        self.assertEqual(len(ensemble.candidates), 5)
        self.assertAlmostEqual(ensemble.policy[i, 0], (fit[i, 0] + (1 + 2 / 12) / 3) / 2)
        half = half_blueprint(self.tree, ensemble, self.uniform)
        for key, candidate in ensemble.candidates.items():
            np.testing.assert_allclose(half.candidates[key], 0.5 * self.uniform + 0.5 * candidate)
        self.assertFalse(half.is_rnr)
        self.assertIsNone(half.safety_certificate)

    def test_root_belief_is_separate_from_response_and_uct_trees(self):
        biased = self.uniform.copy()
        for face, row in enumerate(self.first, start=1):
            set_probability(biased, row, 0, face / 10)
        ctx = TreeSearch(self.tree, self.uniform, biased, self.uniform)
        _, mass = ctx.root_distribution(self.reply)
        np.testing.assert_allclose(sorted(mass), np.arange(1, 7) / 21)
        swapped = TreeSearch(self.tree, self.uniform, self.uniform, biased)
        np.testing.assert_allclose(swapped.root_distribution(self.reply)[1], 1 / 6)
        for method in ("is_mcts", "uct"):
            runs = [ctx.search(self.reply, 256, seed, method) for seed in (710, 711, 712)]
            for r in runs:
                self.assertEqual(r.determinizations, 6)
                self.assertEqual(r.root_trees, 1 if method == "is_mcts" else 6)
                self.assertEqual(r.strategy_fusion_risk, method == "uct")
                self.assertEqual(r.simulations, 256)
                self.assertGreater(r.decision_visits, r.simulations)
                self.assertEqual(r.visits[0], 0)
                self.assertEqual(r.means[r.action], np.nanmax(r.means))
                self.assertGreaterEqual(np.nanmin(r.means), 0)
                self.assertLessEqual(np.nanmax(r.means), 1)
            report = ctx.summarize(runs)
            self.assertEqual(report["actual_simulations"], 768)
            self.assertGreaterEqual(report["online_p95_ms"], report["online_p50_ms"])
            self.assertGreater(report["online_p50_ms"], 0)

    def test_forced_challenge_payoff_and_zero_mass_rejection(self):
        belief = self.uniform.copy()
        for row in self.first:
            set_probability(belief, row, 0, 0.0)
        ctx = TreeSearch(self.tree, self.uniform, belief, self.uniform)
        with self.assertRaisesRegex(ValueError, "Zero posterior"):
            ctx.search(self.reply, 64, 1)
        # The responder holds 1. Two sixes are impossible, so challenging always wins.
        info = self.tree.info_to_idx[(1, "1 2-6")]
        result = ctx.search(info, 64, 1)
        self.assertEqual(result.action, 12)
        self.assertEqual(result.means[12], 1.0)

    def test_best_response_matches_openspiel_and_rejects_partial_tables(self):
        policy = np.random.default_rng(27).random(self.uniform.shape) * self.tree.legal_masks
        policy /= policy.sum(axis=1, keepdims=True)
        oracle = native_br(self.tree, policy)
        for seat in (0, 1):
            self.assertAlmostEqual(exact_best_response_value(self.tree, policy, seat), oracle[seat], places=12)
        cert = security_certificate(self.tree, policy)
        np.testing.assert_allclose(cert["worst_case_by_deployed_seat"], -np.array(oracle[::-1]), atol=1e-12)
        self.assertAlmostEqual(cert["exploitability"], sum(oracle) / 2)
        self.assertAlmostEqual(sum(cert["best_response_loss"]), sum(oracle))
        policy[-1] = 0
        with self.assertRaisesRegex(ValueError, "Unnormalized"):
            security_certificate(self.tree, policy)

    def test_rnr_hidden_root_coin_and_deployed_policy_bound(self):
        fit = self.uniform.copy()
        for row in self.first:
            set_probability(fit, row, 0, 0.8)
        result = solve_rnr(self.tree, fit, iterations=48)
        check_policy(self.tree, result.policy)
        self.assertEqual(result.root_probability, 0.5)
        self.assertLess(result.solver_residual, 0.2)
        cert = result.safety_certificate
        self.assertEqual(cert["policy_sha256"], table_sha256(result.policy))
        against_fit = [exact_closed_loop_ev0(self.tree, result.policy, fit),
                       -exact_closed_loop_ev0(self.tree, fit, result.policy)]
        # A single coin changes the whole opponent trajectory, including its later actions.
        worst = np.asarray(cert["worst_case_by_deployed_seat"])
        np.testing.assert_allclose(result.saddle_intervals[:, 0], 0.5 * (worst + against_fit), atol=1e-12)
        self.assertTrue(np.all(result.saddle_intervals[:, 1] >= result.saddle_intervals[:, 0]))
        self.assertGreater(np.mean(against_fit), 0)

    def test_cs_schedule_is_row_local_and_remembers_early_rejection(self):
        a, b = self.first[:2]
        balanced = [(i, j) for i in (a, b) for j in range(12)] * 40
        data = [(a, 0)] * 24 + balanced
        cs = solve_cs_rnr(self.tree, self.uniform, self.uniform, data, iterations=12)
        self.assertEqual(cs.observed_rows, 2)
        self.assertEqual(cs.detection_rate, 0.5)
        self.assertEqual(cs.row_weights[a], 0.5)
        self.assertEqual(np.count_nonzero(cs.row_weights), 1)
        self.assertGreater(cs.solver_residual, 0)
        np.testing.assert_allclose(cs.safety_certificate["best_response_values"], native_br(self.tree, cs.policy))
        null = solve_cs_rnr(self.tree, self.uniform, self.uniform, [], iterations=12)
        self.assertEqual(null.detection_rate, 0)
        self.assertEqual(null.row_weights.sum(), 0)
        np.testing.assert_allclose(null.saddle_intervals[:, 0], null.safety_certificate["worst_case_by_deployed_seat"])
        self.assertFalse(np.allclose(null.policy, cs.policy))

    def test_cs_includes_censored_hands_without_imputing_private_rows(self):
        i, j = self.first[:2]
        revealed = hand(1, ((i, 0),))
        hidden = hand(1, ((i, 1),), ((j, 1),))
        # Only seeing the revealed repeats would suggest a deviation. The
        # unlabelled hands can contain counterevidence at the very same row.
        data = [revealed] * 4 + [hidden] * 100 + [revealed] * 20
        result = solve_cs_rnr(self.tree, self.uniform, self.uniform, data, iterations=2)
        self.assertEqual(result.observed_rows, 1)
        self.assertEqual(result.detection_rate, 0)
        self.assertFalse(result.row_weights.any())


@unittest.skipUnless(HAS_UNIVERSAL_POKER, "universal_poker not compiled")
class PokerBaselines(unittest.TestCase):
    def test_board_chance_search_and_restricted_response_bounds(self):
        tree = compile_tree("univ_6r2s")
        ref = uniform(tree)
        ctx = TreeSearch(tree, ref, ref, ref)
        self.assertEqual(len(ctx.root_distribution(0)[0]), 11)
        for method in ("is_mcts", "uct"):
            result = ctx.search(0, 256, 31, method)
            self.assertEqual(result.determinizations, 11)
            self.assertEqual(result.visits[0], 0)
            self.assertGreater(result.decision_visits, 256)
            self.assertTrue(np.all((result.means[1:] >= 0) & (result.means[1:] <= 1)))
        sol = solve_rnr(tree, ref, iterations=32)
        self.assertTrue(np.isfinite(sol.solver_residual))
        np.testing.assert_allclose(sol.safety_certificate["best_response_values"], native_br(tree, sol.policy),
                                   rtol=0, atol=1e-11)


if __name__ == "__main__":
    unittest.main()
