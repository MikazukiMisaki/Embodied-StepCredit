"""Test a showdown-based UCT schedule on public opponents with fresh search streams."""

import base64
import hashlib
import json
import math
import platform
import random
import subprocess
import tempfile
import time
import zlib
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from statistics import fmean, pvariance

import numpy as np
import pyspiel

import leduc_closed_loop as loop
import leduc_cpu_gate as gate
import leduc_flat_mc_audit as flat
import leduc_search_extension as search


DESIGN = search.ROOT / 'docs/round-allocation-design.md'
PREVIOUS = flat.PILOT.parent / 'round_budgets_2026-12-13.json'
HISTORY = 'round-history-dev-v1'
SEARCH = 'round-search-dev-v1'
GRID = (768, 1536, 3072, 6144, 12288)
NAMES = ('LL', '1536', '3072', '6144', 'HH', 'LH', 'HL')
INDICES = np.array([(j, j) for j in range(5)] + [(0, 4), (4, 0)]).T
REPEATS, BATCHES, HANDS = 512, 128, 256
RESAMPLES, BOOT_SEED = 10000, 2026121303
BETAS = (-4, -2, -1, 1, 2, 4)


def score(card, rival, board):
    if card == rival:
        return 0.5
    return float((card == board, card) > (rival == board, rival))


@lru_cache(None)
def null_moments(own, board):
    deck = [0, 0, 1, 1, 2, 2]
    deck.remove(own)
    deck.remove(board)
    scores = [score(card, own, board) for card in deck]
    return fmean(scores), pvariance(scores)


def equity(own, board):
    if board is not None:
        return 1 - null_moments(own, board)[0]
    deck = [0, 0, 1, 1, 2, 2]
    deck.remove(own)
    return fmean(equity(own, public) for public in deck)


def opponents(legal, lib, dev):
    cases = {'handcrafted': dev['dev_handcrafted_v1'], 'fold_stress': dev['dev_fold_biased'],
             'uniform': lib['uniform']}
    for beta in BETAS:
        def tilt(info, actions, beta=beta):
            m = gate.INFO_RE.search(info)
            e = equity(int(m[2]), int(m[4]) if m[4] is not None else None)
            weights = {a: math.exp(beta * (2*e-1) * (a-1)) for a in actions}
            return {a: w / sum(weights.values()) for a, w in weights.items()}

        name = f'beta_{beta}'
        cases[name] = gate.extract_policy_table(name, legal, fn=tilt, mix_eps=.05)
    return cases


def statistic(records):
    residual = variance = 0.
    count = 0
    for rec in records:
        if rec.showdown:
            count += 1
            mean, var = null_moments(rec.self_card, rec.public_card)
            residual += score(rec.opp_card_if_showdown, rec.self_card, rec.public_card) - mean
            variance += var
    return [count, residual, variance, residual / math.sqrt(variance) if variance else 0.]


def histories(game, name, ref, opponent):
    rows = []
    timings = []
    for batch in range(BATCHES):
        rng = random.Random(loop.stream_seed(HISTORY, name, batch))
        records = [gate.simulate_visible_game(game, h % 2, ref, opponent, rng) for h in range(HANDS)]
        start = time.perf_counter()
        rows.append(statistic(records))
        timings.append((time.perf_counter()-start)*1000)
    return rows, np.percentile(timings, [50, 95]).tolist()


def recommendations(game, ref, model, legal):
    table, cpu, counters = {}, 0., np.zeros(2, dtype=np.int64)
    versions = subprocess.check_output(['g++', '--version'], text=True).splitlines()[0]
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / 'search.exe'
        subprocess.run(['g++', *search.FLAGS, str(search.KERNEL), '-o', str(exe)], check=True)
        for seat in (0, 1):
            _, beliefs, _, _ = gate.compute_exact_reach_and_q(game, seat, ref, model)
            infos = sorted(beliefs)
            nodes = search.pilot.compile_tree(game, seat, ref, model)
            encoded = search.encode(nodes, beliefs, infos)
            seeds = np.array([[loop.stream_seed(SEARCH, seat, i, j) % (1 << 64) for j in range(REPEATS)]
                              for i in infos], dtype=np.uint64)
            if len(np.unique(seeds)) != seeds.size or any(tuple(ref.table[i]) != legal[i] for i in infos):
                raise ValueError('Unexpected stream collision or changed action order')
            actions, counts, seconds = search.simulate(exe, encoded, seeds, True, GRID)
            cpu += seconds
            counters += counts.sum(axis=(0, 1))
            table.update(zip(infos, actions, strict=True))
    raw = b''.join(table[i].tobytes() for i in sorted(legal))
    return table, {'compiler': versions, 'threads': search.THREADS, 'flags': search.FLAGS,
                   'worker_cpu_seconds': cpu, 'below_root': int(counters[0]), 'transitions': int(counters[1]),
                   'action_sha256': hashlib.sha256(raw).hexdigest(),
                   'action_indices_zlib_base64': base64.b64encode(zlib.compress(raw)).decode('ascii')}


def evaluate(game, ref, opponent, table):
    """Propagate actual visit mass, charging the budget before each ego action."""
    choices = {i: row[:, INDICES[int(gate.INFO_RE.search(i)[3])-1]] for i, row in table.items()}
    fees = np.array(GRID)[INDICES]
    mass, value, cost = [np.zeros((REPEATS, len(NAMES))) for _ in range(3)]
    for seat in (0, 1):
        root = search.pilot.compile_tree(game, seat, ref, opponent)[()]
        stack = [(root, np.full_like(mass, .5))]
        while stack:
            node, reach = stack.pop()
            if not isinstance(node, tuple):
                mass += reach
                value += reach * node
                continue
            info, thresholds, children = node
            if info is None:
                for p, child in zip(np.diff((0., *thresholds, 1.)), children, strict=True):
                    if p:
                        stack.append((child, reach*p))
            else:
                cost += reach * fees[int(gate.INFO_RE.search(info)[3])-1]
                for j, child in enumerate(children):
                    stack.append((child, reach * (choices[info] == j)))
    np.testing.assert_allclose(mass, 1., atol=1e-11, rtol=0)
    return np.stack((value, cost), axis=-1)


def frontier(means, cap):
    """Best feasible mixture in each row, allowing unused budget."""
    chips, costs = means.transpose(2, 0, 1)
    feasible = np.where(costs <= cap[:, None], chips, -np.inf)
    left = feasible.argmax(axis=1)
    right = left.copy()
    weight = np.zeros(len(cap))
    best = feasible.max(axis=1)
    for i, j in combinations(range(chips.shape[1]), 2):
        span = costs[:, j] - costs[:, i]
        w = np.divide(cap-costs[:, i], span, out=np.zeros_like(cap), where=span != 0)
        candidate = chips[:, i] + w * (chips[:, j]-chips[:, i])
        take = (w > 0) & (w < 1) & (candidate > best)
        best[take] = candidate[take]
        left[take], right[take], weight[take] = i, j, w[take]
    if not np.isfinite(best).all():
        raise ArithmeticError('No feasible schedule')
    mixture = {NAMES[left[0]]: float(1-weight[0])}
    if weight[0]:
        mixture[NAMES[right[0]]] = float(weight[0])
    return best, mixture


def summarize(data, rates):
    """First row is the observed mean. Each further row is a joint resample."""
    means = data.mean(axis=1)
    chosen = (data[:, :, 4] + rates[:, :, None] * (data[:, :, 6]-data[:, :, 4])).mean(axis=1)
    result = {'schedules': dict(zip(NAMES, means[0].tolist(), strict=True)), 'rule': chosen[0].tolist()}
    for key, size in (('constant', 5), ('scheduled', 7), ('HH', None)):
        if size:
            baseline, mixture = frontier(means[:, :size], chosen[:, 1])
        else:
            baseline, mixture = means[:, 4, 0], {'HH': 1.}
        diff = chosen[:, 0] - baseline
        cost = sum(w * result['schedules'][name][1] for name, w in mixture.items())
        row = {'mixture': mixture, 'chips': float(baseline[0]), 'cost': cost, 'delta': float(diff[0])}
        if len(diff) > 1:
            row['percentile_95'] = np.percentile(diff[1:], [2.5, 97.5]).tolist()
        result[key] = row
    return result


def panels(rows):
    rng = np.random.default_rng(BOOT_SEED)
    # A row of multinomial weights resamples complete tables across all opponents.
    weights = rng.multinomial(REPEATS, np.full(REPEATS, 1/REPEATS), size=RESAMPLES) / REPEATS
    weights = np.vstack([np.full(REPEATS, 1/REPEATS), weights])
    data, rates = [], []
    for row in rows.values():
        values = np.array(row['by_replicate'])
        data.append((weights @ values.reshape(REPEATS, -1)).reshape(-1, len(NAMES), 2))
        rate = np.mean(np.array(row['history'])[:, 3] > 2.)
        # Sampling a binary schedule indicator with replacement has this exact law.
        rates.append(np.r_[rate, rng.binomial(BATCHES, rate, size=RESAMPLES) / BATCHES])
    data, rates = np.stack(data, axis=1), np.stack(rates, axis=1)
    return {k: {'members': list(rows)[sl], **summarize(data[:, sl], rates[:, sl])}
            for k, sl in [('known', slice(0, 3)), ('tilted', slice(3, None))]}


def run():
    """Test the fixed Z > 2 rule and matched-cost baselines on two public panels."""
    cpu, wall = time.process_time(), time.perf_counter()
    previous = json.loads(PREVIOUS.read_bytes())
    if previous['status'] != 'DEVELOPMENT_ONLY' or previous['sealed_opponents_touched'] is not False:
        raise ValueError('Expected public data')
    game = pyspiel.load_game('leduc_poker', {'players': 2, 'suit_isomorphism': True})
    _, legal, violations = gate.enumerate_game_structure(game)
    if violations or len(legal) != 288:
        raise ValueError('Game structure changed')
    lib, dev = flat.pilot_policies(game, legal)
    cases = opponents(legal, lib, dev)
    ref = lib['self_ref']
    if any(cases[n].sha256() != digest for n, digest in previous['opponent_sha256'].items()):
        raise ValueError('Opponent drift')
    table, worker = recommendations(game, ref, lib['uniform'], legal)
    rows = {}
    for name, opponent in cases.items():
        history, timings = histories(game, name, ref, opponent)
        rate = float(np.mean(np.array(history)[:, 3] > 2.))
        values = evaluate(game, ref, opponent, table)
        rows[name] = {'policy_sha256': opponent.sha256(), 'history': history, 'fraction_HL': rate,
                      'score_ms_p50_p95': timings, 'by_replicate': values.tolist(),
                      **summarize(values.mean(axis=0)[None, None], np.array([[rate]]))}
    summary = panels(rows)
    inputs = [__file__, DESIGN, PREVIOUS, flat.__file__, gate.__file__, loop.__file__, search.__file__,
              search.KERNEL, search.pilot.__file__]
    return {'status': 'DEVELOPMENT_ONLY', 'sealed_opponents_touched': False,
            'python': platform.python_version(), 'numpy': np.__version__, 'open_spiel': pyspiel.__version__,
            'sha256_lf': {Path(p).name: flat.sha256_lf(p) for p in inputs}, 'reference_sha256': ref.sha256(),
            'history_namespace': HISTORY, 'search_namespace': SEARCH, 'repeats': REPEATS, 'batches': BATCHES,
            'hands': HANDS, 'resamples': RESAMPLES, 'bootstrap_seed': BOOT_SEED, 'budgets': GRID, 'worker': worker,
            'history_columns': ['showdowns', 'residual', 'variance', 'Z'], 'order': NAMES,
            'metrics': ['chips_per_hand', 'expected_simulations_per_hand'], 'opponents': rows, 'panels': summary,
            'python_cpu_seconds': time.process_time()-cpu, 'wall_seconds': time.perf_counter()-wall}


if __name__ == '__main__':
    flat.write_receipt(run)
