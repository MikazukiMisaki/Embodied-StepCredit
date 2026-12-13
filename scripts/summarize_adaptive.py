"""Paired fixed-panel bootstrap and cost frontiers for the public budget study."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np


REPS = 10000
CONSTANTS = ('768', '1536', '3072', '6144', '12288')
SCHEDULES = (*CONSTANTS, 'LH', 'HL')


def difference(a, b):
    delta = a-b
    return dict(delta=float(delta[0]), percentile95=np.percentile(delta[1:], [2.5, 97.5]).tolist())


def frontier(means, names, cap):
    # Enumerate all extreme points of the one-constraint mixture LP.
    best = np.full(len(cap), -np.inf)
    mix = {}
    for name in names:
        values, costs = means[name][:, :2].T
        take = (costs <= cap) & (values > best)
        best[take] = values[take]
        if take[0]:
            mix = {name: 1.}
    for left, right in combinations(names, 2):
        a, c = means[left][:, :2].T
        b, d = means[right][:, :2].T
        w = np.divide(cap-c, d-c, out=np.zeros_like(cap), where=c != d)
        value = a+w*(b-a)
        take = (w > 0) & (w < 1) & (value > best)
        best[take] = value[take]
        if take[0]:
            mix = {left: float(1-w[0]), right: float(w[0])}
    assert np.all(np.isfinite(best))
    return best, mix


def summarize(means):
    rule = means['adaptive']
    out = {'means': {name: m[0].tolist() for name, m in means.items()}}
    for key, names in [('constant', CONSTANTS), ('round', SCHEDULES)]:
        best, mix = frontier(means, names, rule[:, 1])
        value = sum(w*means[n][0] for n, w in mix.items())
        out[key] = dict(mixture=mix, metrics=value.tolist(), **difference(rule[:, 0], best))
    low, high = means['768'], means['12288']
    rate = (rule[:, 1]-low[:, 1])/(high[:, 1]-low[:, 1])
    assert np.all((rate >= 0) & (rate <= 1))
    random = low+rate[:, None]*(high-low)
    out['random'] = dict(rate=float(rate[0]), metrics=random[0].tolist(),
                         **difference(rule[:, 0], random[:, 0]))
    tests = [('adaptive', k) for k in ('768', '12288', 'fixed', 'masked', 'single', 'frozen')]
    tests += [(n, f'map_{n}') for n in ('768', '12288')]
    out['paired'] = {f'{a}-{b}': difference(means[a][:, 0], means[b][:, 0]) for a, b in tests}
    out['root_vs_random'] = difference(rule[:, 2], random[:, 2])
    out['root_vs_low'] = difference(rule[:, 2], low[:, 2])
    return out


def analyze(d):
    assert d['status'] == 'DEVELOPMENT_ONLY' and d['sealed_opponents_touched'] is False
    weights = {n: 1/(len(d['families'])*len(family)) for family in d['families'].values() for n in family}
    n = d['batches']
    rng = np.random.default_rng(105)
    panel = {}
    results = {}
    for name, records in d['opponents'].items():
        assert [r['number'] for r in records] == list(range(n))
        # A common row of bootstrap multiplicities for every method and metric.
        counts = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1/n), REPS)])/n
        means = {k: counts @ np.array([r['scores'][k] for r in records]) for k in records[0]['scores']}
        results[name] = summarize(means)
        actual = np.array([r['scores']['adaptive'][1] for r in records])
        results[name]['true_over_cap'] = int((actual > 12288+1e-7).sum())
        results[name]['max_true_cost'] = float(actual.max())
        results[name]['upgrades'] = float(np.mean([len(r['trace']['order']) for r in records]))
        if name in weights:
            for k, values in means.items():
                panel[k] = panel.get(k, 0.)+values*weights[name]
    total = n*len(results)
    times = d['cpu_wall_by_phase']
    cold = sum(times[k][0] for k in ('fit', '768', '12288', 'select'))/total
    return dict(stage=d['stage'], bootstrap_seed=105, replicates=REPS, weights=weights,
                panel=summarize(panel), opponents=results, main_cpu_per_fit=cold,
                amortized_ms_per_hand_1000=cold, selection_cpu_per_fit=times['select'][0]/total,
                constant_cpu_per_fit={k: (times['fit'][0]+times[k][0])/total for k in CONSTANTS},
                covered_of_96=float(np.mean([f['covered'] for rows in d['opponents'].values()
                                             for r in rows for f in r['fit']['folds']])),
                over_cap=sum(r['true_over_cap'] for r in results.values()), total=total)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    data = args.input.read_bytes()
    record = analyze(json.loads(data))
    record.update(input_sha256=sha256(data).hexdigest(), source_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    raw = (json.dumps(record, indent=2, allow_nan=False)+'\n').encode()
    with args.output.open('xb') as f:
        f.write(raw)
    print(args.output.name, sha256(raw).hexdigest())
    print({k: v for k, v in record.items() if k not in ('panel', 'opponents')})
    print(record['panel'])


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    main()
