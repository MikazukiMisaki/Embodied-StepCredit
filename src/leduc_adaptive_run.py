"""Cost pilot, fresh development comparison and separate solver sensitivity."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import pyspiel

import leduc_adaptive as adaptive
import leduc_closed_loop as loop
import leduc_continuation_seeds as seeds
import leduc_cpu_gate as gate
import leduc_flat_mc_audit as flat


ROOT = Path(__file__).resolve().parents[1]
TRANSFER = ROOT / 'results/continuation_transfer_2026-12-13.json'
SENSITIVITY = ROOT / 'results/continuation_seeds_2026-12-13.json'
SIZES = {'pilot': 8, 'development': 128, 'sensitivity': 128}
LOW, HIGH = adaptive.LOW, adaptive.HIGH


def new_game():
    return pyspiel.load_game('leduc_poker', {'players': 2, 'suit_isomorphism': True})


def prepare(stage):
    game = new_game()
    _, legal, bad = gate.enumerate_game_structure(game)
    library, dev = flat.pilot_policies(game, legal)
    archive = json.loads(TRANSFER.read_bytes())
    assert not bad and archive['status'] == 'DEVELOPMENT_ONLY' and not archive['sealed_opponents_touched']
    for name, policy in {**library, **dev}.items():
        assert policy.sha256() == archive['opponents'][name]['policy_sha256']
    families = archive['families']
    if stage == 'sensitivity':
        assert seeds.SEEDS == (101, 102, 103, 104, 105)
        dev = {p.name: p for p in seeds.policies(game, legal)}
        base = json.loads(SENSITIVITY.read_bytes())
        assert base['status'] == 'DEVELOPMENT_ONLY' and not base['sealed_opponents_touched']
        for name, policy in dev.items():
            assert policy.sha256() == base['opponents'][name]['policy_sha256']
        families = {'public_mccfr': list(dev)}
    tree = adaptive.Tree(game, legal, library['self_ref'])
    return tree, library, dev, families


def sample(game, ref, truth, stage, number):
    stream = loop.stream_seed('adaptive-v4-'+stage, 101+number % 5, truth.name, number)
    rng = random.Random(stream)
    return [gate.simulate_visible_game(game, j % 2, ref, truth, rng) for j in range(256)]


def initialize(tree, library, dev, map_plans):
    global context
    context = (new_game(), tree, library['self_ref'], {k: tree.vector(p) for k, p in library.items()}, dev, map_plans)


def batch(arg):
    stage, name, number = arg
    game, tree, ref, library, dev, map_plans = context
    times = {}
    checks = dict(fft_l1=0., max_swap_error=0.)
    start = time.process_time(), time.perf_counter()
    last = start

    def mark(label):
        nonlocal last
        now = time.process_time(), time.perf_counter()
        times[label] = [v-u for u, v in zip(last, now)]
        last = now

    hands = sample(game, ref, dev[name], stage, number)
    digest = sha256(repr(hands).encode()).hexdigest()
    mark('history')
    candidates, fit = adaptive.estimate(game, tree, hands, library)
    mark('fit')
    plans = {}
    for n in (LOW, HIGH):
        plans.update(tree.plans(candidates[-1], [n], checks))
        mark(str(n))
    planner = adaptive.Evaluator(tree, candidates)
    rule, counts, trace = planner.select(plans, checks)
    mark('select')
    policies = {'adaptive': (rule, counts)}
    for method, evaluator, frozen in [('single', adaptive.Evaluator(tree, candidates[-1:]), False),
                                       ('frozen', planner, True)]:
        policies[method] = evaluator.select(plans, checks, frozen)[:2]
    mark('selector_ablations')
    for n in adaptive.GRID[1:-1]:
        plans.update(tree.plans(candidates[-1], [n], checks))
        mark(str(n))
    for n in adaptive.GRID:
        policies[str(n)] = (plans[n], n)
    for key, mask in (('LH', tree.second), ('HL', ~tree.second)):
        policies[key] = (np.where(mask[tree.owner], plans[HIGH], plans[LOW]), np.where(mask, HIGH, LOW))
    for n in (LOW, HIGH):
        policies[f'map_{n}'] = (map_plans[fit['map']][n], n)
    ablations = {}
    for key in ('fixed', 'masked'):
        models, detail = adaptive.estimate(game, tree, hands, library, masked=key == 'masked', fixed=key == 'fixed')
        laws = tree.plans(models[-1], (LOW, HIGH), checks)
        policies[key] = adaptive.Evaluator(tree, models).select(laws, checks)[:2]
        for n in (LOW, HIGH):
            policies[f'{key}_{n}'] = (laws[n], n)
        ablations[key] = detail
        mark(key)
    scorer = adaptive.Scorer(tree, tree.vector(dev[name]))
    scores = {key: scorer.score(*args) for key, args in policies.items()}
    mark('evaluation')
    return dict(number=number, history_sha256=digest, showdowns=sum(r.showdown for r in hands),
                fit=fit, ablations=ablations, trace=trace, scores=scores, checks=checks, times=times)


def run(stage, workers):
    cpu, wall = time.process_time(), time.perf_counter()
    tree, lib, dev, families = prepare(stage)
    setup = time.process_time()-cpu
    checks = dict(fft_l1=0.)
    map_plans = {key: tree.plans(tree.vector(p), (LOW, HIGH), checks) for key, p in lib.items()}
    map_cpu = time.process_time()-cpu-setup
    tasks = [(stage, name, b) for b in range(SIZES[stage]) for name in dev]
    rows = {name: [] for name in dev}
    options = dict(initializer=initialize, initargs=(tree, lib, dev, map_plans))
    with ProcessPoolExecutor(max_workers=workers, **options) as pool:
        for (_, name, _), row in zip(tasks, pool.map(batch, tasks)):
            rows[name].append(row)
    all_rows = [r for group in rows.values() for r in group]
    assert len(set(r['history_sha256'] for r in all_rows)) == len(tasks)
    times = {key: np.array([r['times'][key] for r in all_rows]).sum(axis=0).tolist() for key in all_rows[0]['times']}
    for key in all_rows[0]['checks']:
        checks[key] = max(checks.get(key, 0.), max(r['checks'][key] for r in all_rows))
    inputs = [Path(__file__), ROOT / 'docs/adaptive-budget-v4.md', ROOT / 'docs/adaptive-budget-run.md',
              TRANSFER, SENSITIVITY, *[Path(m.__file__) for m in (adaptive, adaptive.visible, flat, flat.pilot,
                                                                  loop, gate, seeds)]]
    return dict(status='DEVELOPMENT_ONLY', sealed_opponents_touched=False, stage=stage,
                namespace='adaptive-v4-'+stage, stream_roots=[101, 102, 103, 104, 105],
                python=sys.version.split()[0], open_spiel=pyspiel.__version__, numpy=np.__version__,
                hands=256, batches=SIZES[stage], families=families, workers=workers, checks=checks,
                policies={k: p.sha256() for k, p in {**dev, **lib}.items()},
                sha256_lf={p.relative_to(ROOT).as_posix(): flat.sha256_lf(p) for p in inputs},
                columns=['chips', 'simulations', 'root_regret', 'visits'], opponents=rows,
                cpu_wall_by_phase=times, setup_cpu=setup, map_planning_cpu=map_cpu,
                cpu_seconds=time.process_time()-cpu+sum(t[0] for t in times.values()),
                wall_seconds=time.perf_counter()-wall)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=SIZES)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if not __debug__ or args.output.exists():
        raise ValueError('Use a fresh output path and run without -O')
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    record = run(args.stage, args.workers)
    raw = (json.dumps(record, separators=(',', ':'), allow_nan=False)+'\n').encode()
    with args.output.open('xb') as f:
        f.write(raw)
    print(args.stage, len(raw), sha256(raw).hexdigest(), record['checks'], record['cpu_seconds'], record['wall_seconds'])
