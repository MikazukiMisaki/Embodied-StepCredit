import itertools
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from leduc_flat_mc_audit import choice_probabilities


class FiniteBudgetTests(unittest.TestCase):
    def test_leduc_call_threshold(self):
        # Call pays +9 or -9. Fold pays -5. Neither sample size permits a tie.
        pmfs = {
            0: (np.array([-5]), np.array([1.0])),
            1: (np.array([-9, 9]), np.array([0.73, 1.0])),
        }
        for n in (16, 512):
            p_call = choice_probabilities(pmfs, 2 * n)[1]
            expected = sum(
                math.comb(n, x) * 0.27**x * 0.73 ** (n - x)
                for x in range(n + 1) if 18 * x > 4 * n
            )
            self.assertAlmostEqual(p_call, expected, places=12)

    def test_three_actions_against_exhaustive_rollouts_and_tie_orders(self):
        # Enumerate equiprobable individual draws, including repeated payoffs.
        outcomes = {0: [-2, 2], 1: [0], 2: [-1, -1, 1]}
        pmfs = {}
        for action, values in outcomes.items():
            vals, counts = np.unique(values, return_counts=True)
            pmfs[action] = (vals, counts.cumsum() / len(values))
        wins = dict.fromkeys(outcomes, 0)
        for draws in itertools.product(*[v for values in outcomes.values() for v in (values, values)]):
            sums = [a + b for a, b in zip(draws[::2], draws[1::2])]
            for order in itertools.permutations(outcomes):
                wins[max(order, key=sums.__getitem__)] += 1
        probabilities = choice_probabilities(pmfs, 6)
        for action, count in wins.items():
            self.assertAlmostEqual(probabilities[action], count / sum(wins.values()), places=12)

    def test_uneven_counts_are_outside_the_evaluator(self):
        deterministic = (np.array([0]), np.array([1.0]))
        with self.assertRaises(ValueError):
            choice_probabilities({1: deterministic, 2: deterministic}, 5)


if __name__ == "__main__":
    unittest.main()
