"""Paired large-budget Root-UCB1 and information-set UCT on the public hand-written opponent."""

import base64
import hashlib
import json
import math
import os
import platform
import struct
import subprocess
import tempfile
import time
import zlib
from itertools import accumulate
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pyspiel
import scipy
from scipy.stats import t

import leduc_budget_audit as budget
import leduc_closed_loop as loop
import leduc_cpu_gate as gate
import leduc_flat_mc_audit as flat
import leduc_tree_pilot as pilot


ROOT = flat.PILOT.parents[1]
DESIGN = ROOT / 'docs/search-extension-design.md'
KERNEL = Path(__file__).with_name('leduc_search.cpp')
FLAGS = ['-std=c++17', '-Wall', '-Wextra', '-O3', '-fopenmp', '-ffp-contract=off']
REPEATS = 512
THREADS = min(12, os.cpu_count() or 1)
GRID = budget.GRID
LOW, HIGH = GRID.index(768), GRID.index(12288)
NAMESPACE = 'search-extension-dev-v1'
NODE = struct.Struct('<6i2d')


class Stream:
    """Mirror the kernel generator for replay with the original Python tree pilot."""
    def __init__(self, seed):
        self.state = int(seed)

    def random(self):
        mask = (1 << 64) - 1
        self.state = (self.state + 0x9e3779b97f4a7c15) & mask
        z = self.state
        z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) & mask
        z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & mask
        return ((z ^ (z >> 31)) >> 11) / (1 << 53)

    def shuffle(self, order):
        for i in reversed(range(1, len(order))):
            j = int((i + 1) * self.random())
            order[i], order[j] = order[j], order[i]


def pack(info, children, cdf, payoff=0):
    k = len(children)
    if k > 3 or len(cdf) != max(k-1, 0) or int(payoff) != payoff:
        raise ValueError('Unexpected node shape')
    return NODE.pack(info, k, int(payoff), *children, *([0] * (3-k)), *cdf, *([1.] * (2-len(cdf))))


def encode(nodes, beliefs, infos):
    """Serialize the immutable pilot tree in postorder. Preserve action order."""
    indices = {info: i for i, info in enumerate(infos)}
    ids, records = {}, []

    def visit(node):
        if not isinstance(node, tuple):
            records.append(pack(-1, [], (), node))
            return len(records) - 1
        info, thresholds, children = node
        child_ids = [visit(child) for child in children]
        records.append(pack(-1 if info is None else indices[info], child_ids, thresholds))
        ids[id(node)] = len(records) - 1
        return len(records) - 1

    visit(nodes[()])
    roots = []
    for i, info in enumerate(infos):
        points = beliefs[info]
        children = [ids[id(nodes[tuple(s.history())])] for s, _ in points]
        cdf = tuple(accumulate(p for _, p in points))
        if abs(cdf[-1] - 1) > 1e-12:
            raise ArithmeticError('Invalid root belief')
        roots.append(pack(i, children, cdf[:-1]))
    return b''.join(records), b''.join(roots)


def simulate(exe, encoded, seeds, tree, budgets=GRID, threads=THREADS):
    nodes, roots = encoded
    k, repeats = seeds.shape
    n = len(budgets)
    header = struct.pack('<6i', len(nodes) // NODE.size, k, repeats, n, int(tree), threads)
    payload = header + nodes + roots + seeds.astype('<u8').tobytes() + np.array(budgets, dtype='<i4').tobytes()
    raw = subprocess.run([exe], input=payload, stdout=subprocess.PIPE, check=True).stdout
    cpu, = struct.unpack_from('<d', raw)
    if not math.isfinite(cpu) or cpu < 0 or len(raw) != 8 + k * repeats * (n + 16):
        raise ArithmeticError('Malformed worker result')
    actions = np.frombuffer(raw, np.uint8, count=k*repeats*n, offset=8).reshape(k, repeats, n)
    counts = np.frombuffer(raw, '<i8', offset=8+k*repeats*n).reshape(k, repeats, 2)
    if np.any(counts[:, :, 1] < budgets[-1]) or bool(counts[:, :, 0].sum()) != tree:
        raise ArithmeticError('Search depth or transition count mismatch')
    return actions, counts, cpu


def strip_future(node):
    if not isinstance(node, tuple):
        return node
    _, thresholds, children = node
    return None, thresholds, tuple(strip_future(child) for child in children)


def replay(nodes, points, seed, tree, grid):
    roots = [nodes[tuple(s.history())] for s, _ in points]
    cdf = tuple(accumulate(p for _, p in points))[:-1]
    if not tree:
        roots = [(info, thresholds, tuple(strip_future(c) for c in children))
                 for info, thresholds, children in roots]
    actions = list(range(len(roots[0][2])))
    with patch.object(pilot, 'random', SimpleNamespace(Random=Stream)), patch.object(flat, 'BUDGETS', grid):
        return pilot.search(roots, cdf, actions, seed)


def cross_check(exe, encoded, nodes, beliefs, infos, seat):
    """Compare recommendations at 3..34 and 24/96/384, plus both counters."""
    grid = tuple(range(3, 35))
    seeds = np.array([[loop.stream_seed('search-parity', seat, info) % (1 << 64)] for info in infos], dtype=np.uint64)
    cpu = 0.
    for tree in (False, True):
        for checkpoints in (grid, (24, 96, 384)):
            actions, counts, seconds = simulate(exe, encoded, seeds, tree, checkpoints, 1)
            cpu += seconds
            for i, info in enumerate(infos):
                choices, hits, steps = replay(nodes, beliefs[info], seeds[i, 0], tree, checkpoints)
                if actions[i, 0].tolist() != choices or counts[i, 0].tolist() != [hits, steps]:
                    raise ArithmeticError(f'Python replay mismatch at {seat}, {info}, tree={tree}')
    return cpu


def closed_values(node, actions):
    """Integrate chance and opponent decisions over many deterministic plans at once."""
    if not isinstance(node, tuple):
        return node
    info, thresholds, children = node
    values = [closed_values(child, actions) for child in children]
    if info is None:
        probs = np.diff((0., *thresholds, 1.))
        return sum(p*v for p, v in zip(probs, values))
    return np.choose(actions[info], values, mode='raise')


def has_later_ego(node):
    if not isinstance(node, tuple):
        return False
    return node[0] is not None or any(has_later_ego(child) for child in node[2])


def interval(delta, critical):
    mean = float(delta.mean())
    se = float(delta.std(ddof=1) / math.sqrt(len(delta)))
    return {'delta': mean, 'mc_se': se, 'interval': [mean - critical*se, mean + critical*se]}


def run():
    """Compare adaptive searches on the public hand-written Leduc counterexample."""
    cpu, wall = time.process_time(), time.perf_counter()
    source = json.loads(pilot.ucb.INPUT.read_bytes())
    if source['status'] != 'DEVELOPMENT_ONLY' or source['sealed_opponents_touched'] is not False:
        raise ValueError('Expected development rehearsal')
    game = pyspiel.load_game('leduc_poker', {'players': 2, 'suit_isomorphism': True})
    _, legal, violations = gate.enumerate_game_structure(game)
    if len(legal) != 288 or violations:
        raise ValueError('Unexpected game structure')
    lib, dev = flat.pilot_policies(game, legal)
    ref, truth, fitted = lib['self_ref'], dev['dev_handcrafted_v1'], lib['uniform']
    row = source['opponents']['dev_handcrafted_v1']
    if (row['map_counts'] != {'uniform': 128} or truth.sha256() != row['policy_sha256']
            or {m: p.sha256() for m, p in lib.items()} != source['library_sha256']):
        raise ValueError('Archived model or opponent changed')
    compiler = subprocess.check_output(['g++', '--version'], text=True).splitlines()[0]
    shape = (REPEATS, len(GRID))
    algorithms = ('root', 'tree')
    data = {(alg, c): {key: np.zeros(shape) for key in ('regret', 'chips', 'direct')}
            for alg in algorithms for c in flat.CELLS}
    diagnostics = {k: {'below_root': 0, 'transitions': 0} for k in data}
    tables = {k: {} for k in data}
    worker_cpu, max_error = 0., 0.
    reference_value = loop.exact_closed_loop(game, ref.table, truth)
    no_opp = no_ego = 0
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / 'search.exe'
        subprocess.run(['g++', *FLAGS, str(KERNEL), '-o', str(exe)], check=True)
        for seat in (0, 1):
            _, belief, q, reach = gate.compute_exact_reach_and_q(game, seat, ref, truth)
            _, estimated, _, _ = gate.compute_exact_reach_and_q(game, seat, ref, fitted)
            infos = sorted(q)
            seeds = np.array([[loop.stream_seed(NAMESPACE, seat, i, j) % (1 << 64) for j in range(REPEATS)]
                              for i in infos], dtype=np.uint64)
            if len(infos) != 144 or len(np.unique(seeds)) != seeds.size:
                raise ValueError('Unexpected roots or repeated streams')
            trees = [pilot.compile_tree(game, seat, ref, policy) for policy in (truth, fitted)]
            total = math.fsum(reach.values())
            for c in flat.CELLS:
                nodes = trees[int(c[1])]
                beliefs = (belief, estimated)[int(c[0])]
                encoded = encode(nodes, beliefs, infos)
                worker_cpu += cross_check(exe, encoded, nodes, beliefs, infos, seat)
                for alg in algorithms:
                    actions, counters, seconds = simulate(exe, encoded, seeds, alg == 'tree')
                    worker_cpu += seconds
                    key = alg, c
                    stats = diagnostics[key]
                    stats['below_root'] += int(counters[:, :, 0].sum())
                    stats['transitions'] += int(counters[:, :, 1].sum())
                    table = tables[key]
                    scores = data[key]
                    for i, info in enumerate(infos):
                        if tuple(ref.table[info]) != legal[info] or info in table:
                            raise ValueError('Action order or information sets changed')
                        table[info] = actions[i]
                        values = np.array([q[info][a] for a in legal[info]])
                        selected = values[actions[i]]
                        base = sum(p*q[info][a] for a, p in ref.table[info].items())
                        scores['regret'] += reach[info] * (max(values) - selected) / (2*total)
                        scores['direct'] += reach[info] * (selected - base) / 2
                    scores['chips'] += closed_values(trees[0][()], table) / 2
            for info in infos:
                points = belief[info]
                if not any(gate.has_future_opp_action(s, seat) for s, _ in points):
                    no_opp += 1
                    for alg in algorithms:
                        for b in ('0', '1'):
                            np.testing.assert_array_equal(tables[alg, b+'0'][info], tables[alg, b+'1'][info])
                if not any(has_later_ego(child) for s, _ in points
                           for child in trees[0][tuple(s.history())][2]):
                    no_ego += 1
                    for c in flat.CELLS:
                        np.testing.assert_array_equal(tables['root', c][info], tables['tree', c][info])
    if no_opp != 90 or no_ego == 0:
        raise ValueError('Missing structural controls')
    critical = float(t.ppf(1 - 0.05 / 8, REPEATS - 1))
    results = {alg: {} for alg in algorithms}
    for (alg, c), scores in data.items():
        table = tables[alg, c]
        for rep in (0, REPEATS-1):
            for index in (LOW, HIGH):
                policy = {i: {legal[i][a[rep, index]]: 1.} for i, a in table.items()}
                direct = loop.exact_closed_loop(game, policy, truth)
                max_error = max(max_error, abs(direct - scores['chips'][rep, index]))
        if max_error > 1e-11:
            raise ArithmeticError('Closed-loop replay mismatch')
        scores['interaction'] = scores['chips'] - reference_value - scores['direct']
        metrics = {}
        for name, array in scores.items():
            delta = array[:, HIGH] - array[:, LOW]
            metrics[name] = {'means': array.mean(axis=0).tolist(), 'paired_deltas': delta.tolist(),
                             **interval(delta, critical)}
        raw_actions = b''.join(table[i].tobytes() for i in sorted(table))
        results[alg][c] = {
            'metrics': metrics, **diagnostics[alg, c],
            'action_sha256': hashlib.sha256(raw_actions).hexdigest(),
            'action_indices_zlib_base64': base64.b64encode(zlib.compress(raw_actions)).decode('ascii'),
        }
    inputs = [__file__, KERNEL, DESIGN, gate.__file__, flat.__file__, flat.pilot.__file__, loop.__file__,
              pilot.__file__, pilot.ucb.__file__, budget.__file__, pilot.ucb.INPUT]
    return {
        'status': 'DEVELOPMENT_ONLY', 'sealed_opponents_touched': False,
        'python': platform.python_version(), 'numpy': np.__version__, 'open_spiel': pyspiel.__version__,
        'scipy': scipy.__version__, 'compiler': compiler, 'flags': FLAGS, 'threads': THREADS,
        'sha256_lf': {Path(p).name: flat.sha256_lf(p) for p in inputs},
        'policies': {p.name: p.sha256() for p in (truth, fitted, ref)}, 'reference_chips': reference_value,
        'namespace': NAMESPACE, 'budgets': GRID, 'repeats': REPEATS, 'critical_t': critical,
        'checks': {'no_future_opponent': no_opp, 'no_future_ego': no_ego, 'max_loop_error': max_error,
                   'python_replays': 288 * len(algorithms) * len(flat.CELLS) * 2},
        'results': results, 'worker_cpu_seconds': worker_cpu, 'python_cpu_seconds': time.process_time()-cpu,
        'wall_seconds': time.perf_counter()-wall,
    }


if __name__ == '__main__':
    flat.write_receipt(run)
