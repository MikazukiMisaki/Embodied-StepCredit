"""Check public study inputs, refresh summaries and audit sampled policies by terminal paths."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import linprog

from summarize_adaptive import analyze, SCHEDULES
from verify_search_tables import ROOT, terminals, gate, flat
import leduc_adaptive as adaptive
import leduc_adaptive_run as runner
import leduc_budget_audit as legacy


def as_policy(tree, vector):
    table = defaultdict(dict)
    for (i, a), value in zip(tree.pairs, vector, strict=True):
        table[i][a] = float(value)
    return gate.TabularPolicyDict('candidate', dict(table))


def projected(game, rival, policy, schedule):
    chips, cost, visits = 0., 0., 0.
    for seat in (0, 1):
        total = 0.
        for w, reward, path in terminals(game, seat, rival):
            for i, a in path:
                w *= policy.table[i][a]
            total += w
            chips += w*reward/2
            cost += w*sum(schedule[i] for i, _ in path)/2
            visits += w*len(path)/2
        assert abs(total-1) < 1e-10
    return np.array([chips, cost, visits])


def verify_em(game, tree, lib, hands, stats, fixed):
    # A separate marginal-likelihood traversal verifies the library ordering.
    folds = [[] for _ in range(2)]
    for j, hand in enumerate(hands):
        folds[j//2 % 2].append(hand)
    ll = []
    for f, group in enumerate(folds):
        assert sum(h.self_seat == 0 for h in group) == len(group)//2 == 64
        ll.append(np.log([gate.exact_visible_game_marginal_likelihoods(game, h, list(lib.values()))
                          for h in group]).sum(axis=0))
        prior = lib[stats['folds'][f]['prior']]
        branches = [adaptive.visible.preextract_visible_game_branches(game, h) for h in group]
        legal = {i: list(row) for i, row in prior.table.items()}
        estimate = adaptive.visible.fit_em_shrinkage('flat', branches, prior, legal, 20.)
        np.testing.assert_allclose(tree.vector(estimate), fixed[2*f], rtol=0, atol=1e-12)
    names = list(lib)
    assert all(s['prior'] == names[ll[1-f].argmax()] for f, s in enumerate(stats['folds']))
    assert stats['map'] == names[np.add(*ll).argmax()]


def audit_one(game, tree, library, rival, stage, record, full_fft):
    ref = library['self_ref']
    hands = runner.sample(game, ref, rival, stage, record['number'])
    assert sha256(repr(hands).encode()).hexdigest() == record['history_sha256']
    lib = {k: tree.vector(p) for k, p in library.items()}
    candidates, fit = adaptive.estimate(game, tree, hands, lib)
    assert fit == record['fit']
    fixed, stats = adaptive.estimate(game, tree, hands, lib, fixed=True)
    assert stats == record['ablations']['fixed']
    verify_em(game, tree, library, hands, fit, fixed)
    checks = dict(fft_l1=0., max_swap_error=0.)
    plans = tree.plans(candidates[-1], (adaptive.LOW, adaptive.HIGH), checks)
    choice_error = 0.
    if full_fft:
        model = as_policy(tree, candidates[-1])
        for seat in (0, 1):
            beliefs = gate.compute_exact_reach_and_q(game, seat, ref, model)[1]
            pmfs = flat.pilot.compute_exact_payoff_pmfs(seat, beliefs, ref, model)
            for info, pmf in pmfs.items():
                for n, law in plans.items():
                    old = legacy.fft_choices(pmf, n, {'max_l1_correction': 0.})
                    choice_error = max(choice_error, max(abs(p-law[tree.index[info, a]]) for a, p in old.items()))
        assert choice_error < 1e-9
    policy, costs, trace = adaptive.Evaluator(tree, candidates).select(plans, checks)
    assert trace['order'] == record['trace']['order']
    schedule = dict(zip(tree.infos, costs))
    final = as_policy(tree, policy)
    result = projected(game, rival, final, schedule)
    error = abs(result-np.array(record['scores']['adaptive'])[[0, 1, 3]])
    assert np.all(error < [1e-10, 1e-7, 1e-10])
    for j, cand in enumerate(candidates):
        model = as_policy(tree, cand)
        base = projected(game, model, as_policy(tree, plans[adaptive.LOW]), dict.fromkeys(tree.infos, adaptive.LOW))
        value = projected(game, model, final, schedule)
        assert abs(value[0]-base[0]-record['trace']['predicted_gain'][j]) < 1e-10
        assert abs(value[1]-record['trace']['predicted_cost'][j]) < 1e-7
    loss = 0.
    for seat in (0, 1):
        _, _, q, reach = gate.compute_exact_reach_and_q(game, seat, ref, rival)
        loss += sum(w*sum(p*(max(q[i].values())-q[i][a]) for a, p in final.table[i].items())
                    for i, w in reach.items())/(2*sum(reach.values()))
    assert abs(loss-record['scores']['adaptive'][2]) < 1e-10
    return [choice_error, *error, abs(loss-record['scores']['adaptive'][2])]


def verify(stage):
    path = ROOT / f'results/adaptive_{stage}_2026-12-14.json'
    summary = ROOT / f'results/adaptive_{stage}_summary_2026-12-14.json'
    d, s = [json.loads(p.read_bytes()) for p in (path, summary)]
    assert d['stage'] == stage and d['batches'] == runner.SIZES[stage]
    assert sha256(path.read_bytes()).hexdigest() == s.pop('input_sha256')
    assert flat.sha256_lf(ROOT / 'scripts/summarize_adaptive.py') == s.pop('source_sha256')
    for name, digest in d['sha256_lf'].items():
        assert flat.sha256_lf(ROOT/name) == digest, name
    assert analyze(d) == s
    for row in [s['panel'], *s['opponents'].values()]:
        for label, size in [('constant', 5), ('round', 7)]:
            metrics = np.array([row['means'][n] for n in SCHEDULES[:size]])
            lp = linprog(-metrics[:, 0], A_ub=[metrics[:, 1]], b_ub=[row['means']['adaptive'][1]],
                         A_eq=[np.ones(size)], b_eq=[1], method='highs')
            assert lp.success and abs(lp.fun+row[label]['metrics'][0]) < 1e-9
    game = runner.new_game()
    tree, library, dev, families = runner.prepare(stage)
    assert d['families'] == families and set(dev) == set(d['opponents'])
    errors = []
    hashes = set()
    for j, (name, records) in enumerate(d['opponents'].items()):
        assert d['policies'][name] == dev[name].sha256()
        for r in records:
            hashes.add(r['history_sha256'])
            t = r['trace']
            assert len(t['order']) == len(set(t['order'])) and all(0 <= k < 288 for k in t['order'])
            assert max(t['predicted_cost']) <= 12288+1e-7 and min(t['predicted_gain']) >= -1e-10
            for fit in (r['fit'], *r['ablations'].values()):
                for f in fit['folds']:
                    assert min(np.diff(f['objective'])) >= -1e-9 and 0 <= f['covered'] <= 96
            for a, b, loss, visits in r['scores'].values():
                assert -13 <= a <= 13 and 768-1e-7 <= b <= 49152+1e-7 and loss >= -1e-10 and 1-1e-8 <= visits <= 4+1e-8
        errors.append(audit_one(game, tree, library, dev[name], stage, records[0], j == 0))
    assert len(hashes) == s['total']
    print(stage, 'checked', len(hashes), 'batches and', len(errors), 'terminal projections, max errors',
          np.max(errors, axis=0), 'CPU seconds', time.process_time())
    return hashes


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stages', nargs='+', choices=runner.SIZES)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Run without -O')
    used = set()
    for stage in args.stages:
        seen = verify(stage)
        assert not used.intersection(seen)
        used.update(seen)
