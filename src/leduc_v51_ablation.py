"""Public paired and heterogeneous diagnostics for v5.1. No panel runner is needed."""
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

import leduc_adaptive as ad
import leduc_adaptive_run as run
import leduc_cpu_gate as gate
import leduc_flat_mc_audit as flat
import leduc_likelihood_audit as likelihood


ROOT = run.ROOT
BASE = ROOT / 'results/adaptive_development_2026-12-14.json'
PUBLIC = ('cfr_plus', 'trap', 'tempo', 'polar')
DEV = ('call_biased', 'raise_biased', 'cfr_temp_0.5', 'cfr_temp_2.0', 'dev_fold_biased',
       'dev_mccfr_1', 'dev_handcrafted_v1')
N = 128
GRID = (768, 1536, 12288)


def scripts(info, legal, name):
    _, rank, street, board, first, second = gate.INFO_RE.fullmatch(info).groups()
    actions = (first if street == '1' else second).split()
    if name == 'trap':
        # Slow-play pairs until a bet, check/call K, release weaker unpaired ranks.
        weights = ((1, 2, 18) if '2' in actions else (1, 15, 1)) if board == rank else (
            (1, 9, 3) if rank == '2' else (8, 4, 1))
    elif name == 'tempo':
        # Only public betting rhythm enters this policy.
        weights = (4, 7, 1) if '2' in actions else ((1, 1, 8) if actions else (1, 5, 2))
    elif name == 'polar':
        weights = (1, 2, 9) if rank == board or rank == '2' else (
            (5, 1, 7) if rank == '0' else (2, 10, 1))
    else:
        raise ValueError(name)
    total = sum(weights[a] for a in legal)
    return {a: weights[a]/total for a in legal}


def public_policies(game, legal):
    solver = pyspiel.CFRPlusSolver(game)
    for _ in range(1000):
        solver.evaluate_and_update_policy()
    policies = {'cfr_plus': gate.extract_policy_table('cfr_plus', legal, solver.average_policy(), mix_eps=.05)}
    for name in PUBLIC[1:]:
        policies[name] = gate.extract_policy_table(name, legal, fn=lambda i, a: scripts(i, a, name), mix_eps=.05)
    return policies


def history(game, ref, rival, number):
    # The archived hand-written policy's stream key is 'handcrafted',
    # while its public panel key is 'dev_handcrafted_v1'. Preserve the stream.
    if rival.name in (*DEV, 'handcrafted'):
        return run.sample(game, ref, rival, 'development', number)
    if rival.name not in PUBLIC:
        raise ValueError('Unknown public policy')
    rng = random.Random(run.loop.stream_seed('v51-public', rival.name, number))
    return [gate.simulate_visible_game(game, j % 2, ref, rival, rng) for j in range(256)]


def samples(hands):
    seed = sha256(b'v51-bootstrap'+repr(hands).encode()).digest()
    rng = random.Random(seed)
    folds = [[h for j, h in enumerate(hands) if j//2 % 2 == f] for f in (0, 1)]
    return folds + [rng.choices(group[::2], k=64)+rng.choices(group[1::2], k=64) for group in folds]


def continuous(game, tree, hands):
    k = np.bincount(tree.owner)[tree.owner]
    initial = 1./k
    fits, objectives = [], []
    for sample in samples(hands):
        data = ad.History(game, tree, sample)
        p = initial
        path = []
        for step in range(4):
            ll, mass = data.expectation(p)
            path.append(float(ll + 2*initial @ np.log(p)))
            if step < 3:
                freq = np.bincount((data.steps+1).ravel(), mass.repeat(4), minlength=len(k)+1)[1:]
                freq += 2*initial
                p = freq/np.add.reduceat(freq, tree.starts)[tree.owner]
        assert min(np.diff(path)) > -1e-9 and p.min() > 0
        fits.append(p)
        objectives.append(path)
    return np.array([*fits, (fits[0]+fits[1])/2]), objectives


def init(tree, library, policies):
    global context
    context = run.new_game(), tree, library['self_ref'], {n: tree.vector(p) for n, p in library.items()}, policies


def batch(task):
    name, number, expected = task
    game, tree, ref, lib, policies = context
    ticks = {}
    last = time.process_time()

    def charge(phase):
        nonlocal last
        now = time.process_time()
        ticks[phase] = now-last
        last = now

    rival = policies[name]
    hands = history(game, ref, rival, number)
    digest = sha256(repr(hands).encode()).hexdigest()
    if name in DEV and digest != expected:
        raise ValueError(f'Different history {name} {number}')
    charge('history')
    if name in DEV:
        a, detail = continuous(game, tree, hands)
        arms = {'A': a, 'B': .5*(a+tree.ref)}
    else:
        fits, detail = ad.estimate(game, tree, hands, lib)
        arms = {'original': np.array(fits)}
    charge('fit')
    checks = dict(fft_l1=0., max_swap_error=0.)
    rows = {}
    for key, candidates in arms.items():
        plans = tree.plans(candidates[-1], (ad.LOW, ad.HIGH), checks)
        charge(key+'_plan')
        policy, costs, trace = ad.Evaluator(tree, candidates).select(plans, checks)
        charge(key+'_select')
        plans.update(tree.plans(candidates[-1], [1536], checks))
        charge(key+'_control')
        scorer = ad.Scorer(tree, tree.vector(rival))
        scores = {str(n): scorer.score(plans[n], n) for n in GRID}
        scores['adaptive'] = scorer.score(policy, costs)
        distinct = len({p.round(12).tobytes() for p in candidates})
        rows[key] = dict(scores=scores, trace=trace, distinct=distinct,
                         model_sha256=sha256(candidates.round(12).astype('<f8').tobytes()).hexdigest())
        charge(key+'_evaluation')
    return dict(number=number, history_sha256=digest, fit=detail, arms=rows, checks=checks, cpu=ticks)


def public_cells(task):
    name, mode = task
    game, tree, ref, lib, policies = context
    start = time.process_time()
    truth = policies[name]
    library = {k: gate.TabularPolicyDict(k, {i: {a: float(p[tree.index[i,a]]) for a in truth.table[i]}
                                            for i in tree.infos}) for k, p in lib.items()}
    kl = dict.fromkeys(lib, 0.)
    for seat in (0, 1):
        mass = likelihood.visible_mass(game, seat, ref, truth)
        for k, policy in library.items():
            kl[k] += likelihood.population_kl(mass, likelihood.visible_mass(game, seat, ref, policy))/2
    small = {k: flat.four_cells(game, ref, truth, m) for k,m in library.items()}
    scorer = ad.Scorer(tree, tree.vector(truth))
    large, checks = {}, dict(fft_l1=0.)
    for c in flat.CELLS:
        # The prefix posterior and future moves may come from different policies.
        b, r = [(truth, library[mode])[int(bit)] for bit in c]
        pmfs = np.zeros((672, 27))
        for seat in (0, 1):
            beliefs = gate.compute_exact_reach_and_q(game, seat, ref, b)[1]
            for info, actions in flat.pilot.compute_exact_payoff_pmfs(seat, beliefs, ref, r).items():
                for a, (vals,cdf) in actions.items():
                    pmfs[tree.index[info,a], vals.astype(int)+13] = np.diff(cdf, prepend=0.)
        np.testing.assert_allclose(pmfs.sum(axis=1), 1., atol=1e-12, rtol=0)
        endpoints = {}
        for n in (ad.LOW, ad.HIGH):
            law = np.zeros(672)
            for support, keys in tree.groups:
                law[keys] = ad.recommendations(pmfs, keys, support, n//len(support), checks)
            endpoints[str(n)] = dict(score=scorer.score(law,n), policy=law.tolist())
        large[c] = endpoints
    return dict(kl=kl, modal=mode, small=small, large=large, checks=checks, cpu_seconds=time.process_time()-start)


def experiment(stage, workers):
    start, wall = time.process_time(), time.perf_counter()
    old = json.loads(BASE.read_bytes())
    assert old['status'] == 'DEVELOPMENT_ONLY' and old['sealed_opponents_touched'] is False
    tree, library, dev, families = run.prepare('development')
    assert tuple(dev) == DEV and all(p.sha256() == old['policies'][n] for n,p in dev.items())
    policies = dev
    if stage == 'public':
        game = run.new_game()
        policies = public_policies(game, gate.enumerate_game_structure(game)[1])
        assert not ({p.sha256() for p in policies.values()} & set(old['policies'].values()))
        families = {n: [n] for n in policies}
    tasks = [(n, j, old['opponents'][n][j]['history_sha256'] if n in DEV else None)
             for j in range(N) for n in policies]
    rows = {n: [] for n in policies}
    cells = {}
    with ProcessPoolExecutor(workers, initializer=init, initargs=(tree,library,policies)) as pool:
        for (n, j, _), row in zip(tasks,pool.map(batch,tasks),strict=True):
            assert row['number'] == j == len(rows[n])
            rows[n].append(row)
        if stage == 'public':
            modes = [(n, max(library, key=[r['fit']['map'] for r in group].count)) for n,group in rows.items()]
            cells = dict(zip(policies,pool.map(public_cells,modes),strict=True))
    records = [r for group in rows.values() for r in group]
    assert len({r['history_sha256'] for r in records}) == len(tasks)
    phase = {k: sum(r['cpu'][k] for r in records) for k in records[0]['cpu']}
    phase['public_cells'] = sum(r['cpu_seconds'] for r in cells.values())
    files = [Path(__file__), BASE, ROOT/'docs/v51-design.md', run.TRANSFER,
             *[Path(m.__file__) for m in (run, ad, flat, gate, ad.visible, flat.pilot, run.loop, likelihood)]]
    parent = time.process_time()-start
    return dict(status='DEVELOPMENT_ONLY', sealed_opponents_touched=False, stage=stage, workers=workers,
                python=sys.version.split()[0], numpy=np.__version__, open_spiel=pyspiel.__version__,
                sha256_lf={p.relative_to(ROOT).as_posix(): flat.sha256_lf(p) for p in files},
                namespace='v51-public' if stage == 'public' else old['namespace'], batches=N, hands=256,
                families=families, policies={n:p.sha256() for n,p in policies.items()}, columns=old['columns'],
                opponents=rows, cells=cells, cpu_by_phase=phase, parent_cpu_seconds=parent,
                cpu_seconds=parent+sum(phase.values()), wall_seconds=time.perf_counter()-wall)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['paired','public'])
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers',type=int,default=8)
    args = parser.parse_args()
    if not __debug__ or args.output.exists():
        raise ValueError('Run without -O with a fresh output path')
    os.environ['OPENBLAS_NUM_THREADS'] = os.environ['OMP_NUM_THREADS'] = '1'
    result = experiment(args.stage,args.workers)
    data = (json.dumps(result,allow_nan=False,separators=(',',':'))+'\n').encode()
    with args.output.open('xb') as f:
        f.write(data)
    print(args.stage,sha256(data).hexdigest(),result['cpu_seconds'],result['wall_seconds'])
