"""Post hoc replay of ordered upgrades on the public hand-written and MCCFR examples."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import leduc_adaptive as adaptive
import leduc_adaptive_run as runner
from leduc_adaptive import LOW, HIGH


def initialize(tree, lib, dev):
    global context
    context = runner.new_game(), tree, lib['self_ref'], {n: tree.vector(p) for n, p in lib.items()}, dev


def replay(task):
    start = time.process_time()
    name, r = task
    game, tree, ref, library, dev = context
    truth = dev[name]
    hands = runner.sample(game, ref, truth, 'development', r['number'])
    assert sha256(repr(hands).encode()).hexdigest() == r['history_sha256']
    models, fit = adaptive.estimate(game, tree, hands, library)
    assert r['fit'] == fit
    plans = tree.plans(models[-1], (LOW, HIGH), dict(fft_l1=0.))
    # Replay the recorded order. Only this evaluator gets to see the truth.
    evaluator = adaptive.Evaluator(tree, [*models, tree.vector(truth)])
    p = plans[LOW].copy()
    budgets = np.full(288, LOW)
    baseline, initial_cost, reach, q, _ = evaluator.propagate(p, budgets)
    values = baseline
    costs = initial_cost
    delta = plans[HIGH]-plans[LOW]
    changes = np.zeros((288, 8))
    action_effects = np.zeros(len(delta))
    for i in r['trace']['order']:
        idx = np.flatnonzero(tree.owner == i)
        own = reach[:, i]/evaluator.flow[:, i]
        gap = q[-1, idx]-max(q[-1, idx])
        action_effects[idx] = own[-1]*gap*delta[idx]
        gain = own*(q[:, idx] @ delta[idx])
        assert min(gain[:-1]) >= -1e-12
        p[idx] = plans[HIGH][idx]
        budgets[i] = HIGH
        before, previous_cost = values, costs
        actual_reach = reach[-1, i]
        values, costs, reach, q, _ = evaluator.propagate(p, budgets)
        assert max(abs(values-before-gain)) < 1e-10 and costs[:-1].max() <= HIGH+1e-7
        assert abs(gain[-1]-action_effects[idx].sum()) < 1e-10
        changes[i] = [1., min(gain[:-1]), max(gain[:-1]), gain[-1], max(-gain[-1], 0.),
                      float(gain[-1] < -1e-10), actual_reach, costs[-1]-previous_cost[-1]]
    np.testing.assert_allclose(values[:-1]-baseline[:-1], r['trace']['predicted_gain'], rtol=0, atol=1e-10)
    np.testing.assert_allclose(costs[:-1], r['trace']['predicted_cost'], rtol=0, atol=1e-7)
    assert abs(values[-1]-r['scores']['adaptive'][0]) < 1e-10
    assert abs(costs[-1]-r['scores']['adaptive'][1]) < 1e-7
    assert abs(baseline[-1]-r['scores']['768'][0]) < 1e-10
    assert abs(changes[:, 3].sum()-(values[-1]-baseline[-1])) < 1e-10
    return changes, action_effects, time.process_time()-start


def run(data, workers):
    cpu, wall = time.process_time(), time.perf_counter()
    assert data['stage'] == 'development' and data['batches'] == 128
    assert data['status'] == 'DEVELOPMENT_ONLY' and not data['sealed_opponents_touched']
    for name, expected in data['sha256_lf'].items():
        assert runner.flat.sha256_lf(ROOT / name) == expected
    tree, lib, dev, _ = runner.prepare('development')
    records = {}
    work = 0.
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize, initargs=(tree, lib, dev)) as pool:
        for name in ('dev_handcrafted_v1', 'dev_mccfr_1'):
            assert data['policies'][name] == dev[name].sha256()
            rows = data['opponents'][name]
            results = list(pool.map(replay, [(name, r) for r in rows]))
            work += sum(t for _, _, t in results)
            changes = np.array([x for x, _, _ in results])
            actions = np.mean([a for _, a, _ in results], axis=0)
            totals = changes.sum(axis=1)
            mean = changes.mean(axis=0)
            gross = float(mean[:, 4].sum())
            subset = np.argsort(-mean[:, 4])[:10]
            records[name] = dict(mean_by_info=mean.tolist(), mean_by_action=actions.tolist(),
                                 totals_by_batch=totals.tolist(), mean=totals.mean(axis=0).tolist(),
                                 negative_batches=int((totals[:, 3] < -1e-10).sum()),
                                 min_candidate_gain=float(np.mean([min(r['trace']['predicted_gain']) for r in rows])),
                                 wrong_fraction=float(totals[:, 5].sum()/totals[:, 0].sum()),
                                 round_one=mean[~tree.second].sum(axis=0).tolist(),
                                 round_two=mean[tree.second].sum(axis=0).tolist(),
                                 top_loss=subset.tolist(), top_ten_share=float(mean[subset, 4].sum()/gross))
    return dict(status='DEVELOPMENT_ONLY', sealed_opponents_touched=False, opponents=records, workers=workers,
                columns=['selected', 'min_increment', 'max_increment', 'chips', 'gross_loss', 'negative',
                         'seat_weighted_reach', 'cost_change'], infos=tree.infos,
                pairs=[[int(i), a] for i, (_, a) in zip(tree.owner, tree.pairs)],
                cpu_seconds=time.process_time()-cpu+work, wall_seconds=time.perf_counter()-wall)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    if not __debug__ or args.output.exists():
        raise ValueError('Use a fresh output and run without -O')
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    raw = (ROOT / 'results/adaptive_development_2026-12-14.json').read_bytes()
    study = run(json.loads(raw), args.workers)
    study.update(source_sha256=runner.flat.sha256_lf(__file__), input_sha256=sha256(raw).hexdigest())
    payload = (json.dumps(study, allow_nan=False, separators=(',', ':'))+'\n').encode()
    with args.output.open('xb') as f:
        f.write(payload)
    print(sha256(payload).hexdigest(), study['cpu_seconds'], study['wall_seconds'])
    for name, row in study['opponents'].items():
        print(name, row['mean'], row['top_loss'], row['top_ten_share'], row['wrong_fraction'])
