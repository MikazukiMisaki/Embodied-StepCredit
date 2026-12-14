import sys
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'),str(ROOT/'scripts')]
import leduc_v51_ablation as experiment
from summarize_v51 import mix, weights


class PairedStudyTests(unittest.TestCase):
    def test_folds_preserve_seats_and_do_not_cross_in_bootstrap(self):
        first, second, boot1, boot2 = experiment.samples(list(range(256)))
        self.assertFalse(set(first) & set(second))
        for original, resampled in ((first,boot1),(second,boot2)):
            self.assertLess(set(resampled),set(original))
            self.assertEqual(sum(x%2 for x in resampled),64)

    def test_equal_families_after_deletion(self):
        f = {'cfr':['hot','cold'],'sampled':['m'],'manual':['h']}
        self.assertEqual(weights(f,'h'),{'hot':.25,'cold':.25,'m':.5})
        self.assertEqual(weights(f,'cold'),dict.fromkeys(('hot','m','h'),1/3))

    def test_reprice_each_replication(self):
        lo = np.array([[0.,10.],[1.,20.]])
        hi = np.array([[4.,30.],[3.,60.]])
        result,rate = mix(lo,hi,np.array([15.,50.]))
        self.assertEqual(rate,.25)
        np.testing.assert_allclose(result,[[1.,15.],[2.5,50.]])

    def test_rank_blind_tempo_and_pair_trap(self):
        info = '[Observer: 1][Private: {}][Round 2][Player: 1][Pot: 6][Money: 95 99][Public: 0][Round1: 1 1][Round2: 2]'
        def row(name,i):
            return experiment.scripts(info.format(i),(0,1,2),name)
        self.assertEqual(row('tempo',0),row('tempo',2))
        self.assertGreater(row('trap',0)[2],row('trap',2)[2])
        self.assertGreater(row('polar',2)[2],row('polar',1)[2])
