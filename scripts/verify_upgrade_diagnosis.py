"""Reconcile upgrade contributions with logged policies and direct closed-loop scores."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def verify():
    source = (ROOT / 'results/adaptive_development_2026-12-14.json').read_bytes()
    audit = (ROOT / 'results/adaptive_diagnosis_2026-12-14.json').read_bytes()
    d, a = json.loads(source), json.loads(audit)
    assert d['status'] == a['status'] == 'DEVELOPMENT_ONLY'
    assert d['sealed_opponents_touched'] is False and a['sealed_opponents_touched'] is False
    assert a['input_sha256'] == sha256(source).hexdigest()
    assert a['source_sha256'] == sha256((ROOT / 'scripts/diagnose_adaptive.py').read_bytes()).hexdigest()
    assert set(a['opponents']) == {'dev_handcrafted_v1', 'dev_mccfr_1'}
    assert len(a['infos']) == 288 and len(a['pairs']) == 672
    owner = np.asarray(a['pairs'])[:, 0]
    first = np.asarray(['[Round 1]' in i for i in a['infos']])
    for name, item in a['opponents'].items():
        batches = d['opponents'][name]
        totals = np.array(item['totals_by_batch'])
        rows = np.array(item['mean_by_info'])
        assert totals.shape == (128, 8) and rows.shape == (288, 8)
        visits = np.zeros(288)
        for actual, b in zip(totals, batches, strict=True):
            order = b['trace']['order']
            assert len(order) == len(set(order)) == actual[0]
            visits[order] += 1
            lo, hi = b['scores']['768'], b['scores']['adaptive']
            np.testing.assert_allclose(actual[[3, 7]], [hi[0]-lo[0], hi[1]-lo[1]], rtol=0, atol=1e-8)
            pred = b['trace']['predicted_gain']
            assert -1e-10 <= actual[1] <= min(pred)+1e-10 and max(pred) <= actual[2]+1e-10
            assert 0 <= actual[5] <= len(order) and actual[4] >= max(-actual[3], 0.)-1e-10
        assert int((totals[:, 3] < -1e-10).sum()) == item['negative_batches']
        assert abs(totals[:, 5].sum()/totals[:, 0].sum()-item['wrong_fraction']) < 1e-12
        np.testing.assert_array_equal(visits/128, rows[:, 0])
        np.testing.assert_allclose(rows.sum(axis=0), totals.mean(axis=0), rtol=0, atol=1e-8)
        np.testing.assert_allclose(rows.sum(axis=0), item['mean'], rtol=0, atol=1e-8)
        np.testing.assert_allclose(rows[first].sum(axis=0), item['round_one'], rtol=0, atol=1e-8)
        np.testing.assert_allclose(rows[~first].sum(axis=0), item['round_two'], rtol=0, atol=1e-8)
        projected = np.bincount(owner, weights=item['mean_by_action'])
        np.testing.assert_allclose(rows[:, 3], projected, rtol=0, atol=1e-10)
        share = np.sort(rows[:, 4])[-10:].sum()/rows[:, 4].sum()
        assert abs(share-item['top_ten_share']) < 1e-12
        print(name, 'upgrades', int(totals[:, 0].sum()), 'wrong signs', int(totals[:, 5].sum()),
              'negative batches', item['negative_batches'], 'top 10 loss share', share)
    print('SHA-256', sha256(audit).hexdigest())


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    verify()
