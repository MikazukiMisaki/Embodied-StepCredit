import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import leduc_ucb_sensitivity as ucb


class UcbTests(unittest.TestCase):
    def test_against_scalar_trajectories(self):
        # Each trajectory uses its own stream and a fixed random tie order.
        rng = np.random.default_rng(81)
        for k in (2, 3):
            support = np.array([[0, 0], [-9, 9], [-3, 6]])[:k]
            cdfs = np.array([[1., 1.], [.54, 1.], [.61, 1.]])[:k]
            truth = np.array([0., 1., -2.])[:k]
            uniforms = rng.random((384, 16))
            orders = np.array([rng.permutation(k) for _ in range(16)])
            result = ucb.simulate(np.tile(support, (16, 1, 1)), np.tile(cdfs, (16, 1, 1)),
                                  np.tile(truth, (16, 1)), uniforms, orders)
            for i, order in enumerate(orders):
                samples = [[] for _ in range(k)]
                def mean(a):
                    return sum(samples[a]) / len(samples[a])
                for t, u in enumerate(uniforms[:, i], 1):
                    if t <= k:
                        a = order[t - 1]
                    else:
                        def index(a):
                            return (mean(a) + 13) / 26 + 0.5 * math.sqrt(math.log(t) / len(samples[a]))
                        a = max(order, key=index)
                    samples[a].append(support[a, int(u > cdfs[a, 0])])
                    if t in ucb.flat.BUDGETS:
                        chosen = max(order, key=mean)
                        self.assertEqual(result[ucb.flat.BUDGETS.index(t), i], truth.max() - truth[chosen])
