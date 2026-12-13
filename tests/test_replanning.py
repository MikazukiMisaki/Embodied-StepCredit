import sys
import unittest
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np
import pyspiel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import leduc_round_allocation as allocation
from leduc_replanning import two_stage


class ReplanningTests(unittest.TestCase):
    def test_counterexample_by_full_sequences(self):
        for p in (Fraction(1, 4), Fraction(2, 5)):
            for n in (1, 3, 5, 7, 9):
                entry = loss = value = 0
                for path in product((0, 1), repeat=n):
                    mass = p**sum(path) * (1-p)**path.count(0)
                    if sum(path) > n/2:
                        entry += mass
                        loss += mass * (Fraction(1, 2) - p)
                        value += mass * max(0, 1)
                    else:
                        value += mass / 2
                self.assertEqual(two_stage(n, p), (entry, loss, value))
        with self.assertRaises(ValueError):
            two_stage(2)

    def test_showdown_statistic_against_actual_deals(self):
        game = pyspiel.load_game('leduc_poker', {'players': 2, 'suit_isomorphism': True})
        scores = {}
        for own, other, board in product(range(3), repeat=3):
            if own == other == board:
                continue
            state = game.new_initial_state()
            for move in [own, other, 1, 1, board, 1, 1]:
                state.apply_action(move)
            result = (state.returns()[1]+1)/2
            self.assertEqual(allocation.score(other, own, board), result)
            scores.setdefault((own, board), []).extend([result]*(2-int(other == own)-int(other == board)))
        for hand, values in scores.items():
            np.testing.assert_allclose(allocation.null_moments(*hand), (np.mean(values), np.var(values)))

    def test_frontier_handles_slack_dominated_and_reversed_costs(self):
        points = np.array([[8., 6.], [1., 1.], [2., 3.], [7., 6.]])
        estimates, weights = allocation.frontier(np.stack([points]*3), np.array([3., 1., 10.]))
        np.testing.assert_allclose(estimates, [3.8, 1., 8.])
        self.assertAlmostEqual(weights['LL'], .4)
        self.assertAlmostEqual(weights['1536'], .6)
        with self.assertRaises(ArithmeticError):
            allocation.frontier(points[None], np.array([0.]))
