import math
import itertools
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from leduc_budget_audit import fft_choices
from leduc_likelihood_audit import population_kl
from leduc_mixture_audit import lower_bounds
from leduc_value_selector import select
from dice_transfer_pilot import choices
from leduc_tree_pilot import search
from leduc_switch_pilot import contrast, evaluate


class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.checks = {"max_l1_correction": 0.0}

    def test_six_binary_actions_against_enumeration(self):
        p = [0., 0.1, 0.3, 0.5, 0.6, 0.9]
        wins = [0.] * len(p)
        for values in itertools.product((0, 1), repeat=len(p)):
            prob = math.prod(x if win else 1-x for x, win in zip(p, values))
            for i, v in enumerate(values):
                if v == max(values):
                    wins[i] += prob / values.count(v)
        result = choices({i: 2*x-1 for i, x in enumerate(p)}, 6)
        np.testing.assert_allclose(list(result.values()), wins, atol=1e-14)

    def test_tree_learns_beyond_reference_rollout(self):
        # The reference always takes the losing continuation. Tree expansion
        # should discover the alternative and prefer it over a safe draw.
        node = ("later", (1.,), (-13., 13.))
        root = ("now", (0.5,), (0., node))
        recommendations, hits, transitions = search([root], (), [1, 2], 5)
        self.assertEqual(recommendations[-1], 2)
        self.assertGreater(hits, 0)
        self.assertGreater(transitions, 384)

    def test_large_lattice_including_three_way_ties(self):
        # Two deterministic zeros and one sum of 4096 fair +/-13 draws.
        zero = np.array([0]), np.array([1.0])
        coin = np.array([-13, 13]), np.array([0.5, 1.0])
        p = fft_choices({0: zero, 1: coin, 2: zero}, 12288, self.checks)
        tie = math.comb(4096, 2048) / 2**4096
        self.assertAlmostEqual(p[1], (1 - tie) / 2 + tie / 3, places=11)
        self.assertAlmostEqual(p[0], (1 - tie) / 4 + tie / 3, places=11)
        self.assertEqual(p[0], p[2])

    def test_no_aliasing_at_power_of_two_degree(self):
        # The only winning sum is the largest possible and is tied with fold.
        pmfs = {1: (np.array([-2, 3]), np.array([0.01, 1.])),
                2: (np.array([3]), np.array([1.]))}
        p = fft_choices(pmfs, 512, self.checks)
        self.assertAlmostEqual(p[1], 0.99**256 / 2, places=12)

    def test_kl_orientation_and_support(self):
        p, q = {0: 0.75, 1: 0.25}, {0: 0.5, 1: 0.5}
        self.assertAlmostEqual(population_kl(p, q), 0.75 * math.log(3) - math.log(2))
        self.assertEqual(population_kl(p, p), 0)
        with self.assertRaises(ValueError):
            population_kl(p, {1: 1.0})

    def test_mixed_seat_normalization_can_reverse_both_endpoints(self):
        # Positive seat averages at both endpoints, but negative at a 50/50 mix.
        rows = {
            "handcrafted": {"linear": {"kl": 1}, "reach": [1, 4], "numerators": {"gap": [2, -4]}},
            "other": {"linear": {"kl": -1}, "reach": [4, 1], "numerators": {"gap": [-4, 2]}},
        }
        self.assertAlmostEqual(lower_bounds(rows, 0)["gap"], 0.5)
        self.assertAlmostEqual(lower_bounds(rows, 0.25)["kl"], 0.5)
        self.assertLessEqual(lower_bounds(rows, 1)["gap"], -0.4)

    def test_logged_selector_corrects_a_wrong_baseline_and_balances_seats(self):
        # The rare action earns 2 in seat one and -1 in seat two. The
        # second seat logs more decisions, but both seats have equal weight.
        hand = [([("i", 1, 0.25)], 2)] + [([("i", 0, 0.75)], 0)] * 3
        other = [([("i", 1, 0.25)], -1)] + hand[1:]
        models = {"common": {"i": {0: 1, 1: 0}}, "rare": {"i": {0: 0, 1: 1}}}
        self.assertEqual(select([hand, other * 4], {"i": {0: 1, 1: -3}}, models), "rare")

    def test_switch_penalty_clusters_repeated_decisions_by_hand(self):
        single = [("i", 1, 0.5)]
        logs = [(single, 1.), (single, -1.)]
        args = ({"i": {0: 0., 1: 0.}}, {"i": {0: 0., 1: 1.}}, {"i": {0: 1., 1: 0.}})
        gain, se = contrast([logs, logs], *args)
        self.assertAlmostEqual(gain, 0.)
        self.assertAlmostEqual(se, math.sqrt(2))
        doubled = [(single * 2, y) for _, y in logs]
        self.assertEqual(contrast([doubled, doubled], *args), (gain, se))

    def test_random_gate_integrates_eligible_subsets_only(self):
        pairs = [("a", "b"), ("a", "c"), ("a", "a")]
        metrics = evaluate({"a": 0, "b": 2, "c": -4}, pairs, {0})
        self.assertAlmostEqual(metrics["guarded"], 2/3)
        self.assertAlmostEqual(metrics["random"], -1/3)
