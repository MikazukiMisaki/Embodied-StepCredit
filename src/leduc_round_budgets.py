"""Post hoc round-specific budget interventions using saved search recommendations."""

import base64
import hashlib
import json
import math
import platform
import time
import zlib
from itertools import product
from pathlib import Path

import numpy as np
import pyspiel

import leduc_budget_audit as budget
import leduc_closed_loop as loop
import leduc_cpu_gate as gate
import leduc_flat_mc_audit as flat


SOURCE = flat.PILOT.parent / 'search_extension_2026-12-13.json'
ARCHIVE = flat.PILOT.parent / 'budget_audit_2026-12-13.json'
BUDGETS = (768, 12288)
SCHEDULES = ('LL', 'LH', 'HL', 'HH')


def schedules(game, opponent, policies):
    """Integrate all four policies. Each element of a policy row is a pair of
    per-action probabilities at L and H for each independent search replicate.
    """
    repeats = next(iter(next(iter(policies.values())).values())).shape[0]
    shape = (repeats, 4)
    mass, chips, first, second = [np.zeros(shape) for _ in range(4)]
    schedule_index = np.array(list(product((0, 1), repeat=2))).T
    reach = {}
    for seat in (0, 1):
        stack = [(game.new_initial_state(), np.full(shape, 0.5))]
        while stack:
            state, w = stack.pop()
            if state.is_terminal():
                chips += w * state.returns()[seat]
                mass += w
            elif state.is_chance_node():
                for a, p in state.chance_outcomes():
                    if p:
                        stack.append((state.child(a), w*p))
            else:
                player = state.current_player()
                info = state.information_state_string(player)
                if player == seat:
                    rnd = int(gate.INFO_RE.search(info).group(3)) - 1
                    if rnd == 0:
                        first += w
                    else:
                        second += w
                    # Undo the factor 1/2 for the seat-conditional visit probability.
                    reach.setdefault(info, np.zeros(4))[:] += 2 * w.mean(axis=0)
                    for a, pair in policies[info].items():
                        stack.append((state.child(a), w * pair[:, schedule_index[rnd]]))
                else:
                    for a, p in opponent.table[info].items():
                        stack.append((state.child(a), w*p))
    np.testing.assert_allclose(mass, 1., rtol=0, atol=1e-11)
    np.testing.assert_allclose(first[:, ::2], first[:, 1::2], rtol=0, atol=1e-11)
    costs = first * np.take(BUDGETS, schedule_index[0]) + second * np.take(BUDGETS, schedule_index[1])
    return chips, first, second, costs, reach


def summarize(values):
    return {'mean': float(values.mean()),
            'mc_se': float(values.std(ddof=1) / math.sqrt(len(values))) if len(values) > 1 else 0.}


def effects(chips):
    ll, lh, hl, hh = chips.T
    return {key: summarize(values) for key, values in {
        'first_at_low_second': hl-ll, 'first_at_high_second': hh-lh,
        'second_at_low_first': lh-ll, 'second_at_high_first': hh-hl,
        'interaction': hh-hl-lh+ll, 'both': hh-ll,
    }.items()}


def analyze(game, opponent, policies):
    chips, first, second, costs, reach = schedules(game, opponent, policies)
    # Check a deterministic replicate (or the exact randomized Flat MC policy)
    # against the existing independent recursive evaluator at all four schedules.
    for j, schedule in enumerate(SCHEDULES):
        table = {}
        for i, row in policies.items():
            index = int(schedule[int(gate.INFO_RE.search(i).group(3)) - 1] == 'H')
            table[i] = {a: float(pair[0, index]) for a, pair in row.items()}
        if abs(loop.exact_closed_loop(game, table, opponent) - chips[0, j]) > 1e-11:
            raise ArithmeticError('Round-specific closed-loop mismatch')
    output = {s: {'chips': summarize(chips[:, j]), 'expected_rollouts': summarize(costs[:, j]),
                  'expected_decisions_by_round': [float(count[:, j].mean()) for count in (first, second)]}
              for j, s in enumerate(SCHEDULES)}
    return {'schedules': output, 'effects': effects(chips),
            'by_replicate_chips': chips.tolist(), 'by_replicate_cost': costs.tolist()}, reach


def run():
    """Exchange round budgets on the hand-written opponent and two controls."""
    cpu, wall = time.process_time(), time.perf_counter()
    source = json.loads(SOURCE.read_bytes())
    previous = json.loads(ARCHIVE.read_bytes())
    for data in (source, previous):
        if data['status'] != 'DEVELOPMENT_ONLY' or data['sealed_opponents_touched'] is not False:
            raise ValueError('Expected development inputs')
    game = pyspiel.load_game('leduc_poker', {'players': 2, 'suit_isomorphism': True})
    _, legal, violations = gate.enumerate_game_structure(game)
    if len(legal) != 288 or violations:
        raise ValueError('Game structure changed')
    lib, dev = flat.pilot_policies(game, legal)
    ref, truth, uniform = lib['self_ref'], dev['dev_handcrafted_v1'], lib['uniform']
    if source['policies'] != {p.name: p.sha256() for p in (ref, truth, uniform)}:
        raise ValueError('Policies changed')
    cases = {'handcrafted': truth, 'fold_stress': dev['dev_fold_biased'], 'uniform': uniform}
    indices = [source['budgets'].index(n) for n in BUDGETS]
    planners = {}
    for alg in ('root', 'tree'):
        row = source['results'][alg]['11']
        raw = zlib.decompress(base64.b64decode(row['action_indices_zlib_base64'], validate=True))
        if hashlib.sha256(raw).hexdigest() != row['action_sha256']:
            raise ValueError('Corrupt action stream')
        ids = np.frombuffer(raw, dtype=np.uint8).reshape(len(legal), source['repeats'], len(source['budgets']))
        planners[alg] = {i: {a: (ids[j][:, indices] == k) for k, a in enumerate(legal[i])}
                         for j, i in enumerate(sorted(legal))}
    checks = {'max_l1_correction': 0.}
    planners['flat'] = {}
    for seat in (0, 1):
        _, b, _, _ = gate.compute_exact_reach_and_q(game, seat, ref, uniform)
        for i, pmfs in flat.pilot.compute_exact_payoff_pmfs(seat, b, ref, uniform).items():
            probs = [budget.fft_choices(pmfs, n, checks) for n in BUDGETS]
            planners['flat'][i] = {a: np.array([[p[a] for p in probs]]) for a in legal[i]}
    results = {}
    for name, opponent in cases.items():
        rows = {}
        for alg, policies in planners.items():
            result, reach = analyze(game, opponent, policies)
            if name == 'handcrafted':
                if alg == 'flat':
                    curve = previous['opponents'][name]['curve']
                    expected = [curve[str(n)]['closed_loop_chips'] for n in BUDGETS]
                else:
                    metric = source['results'][alg]['11']['metrics']['chips']
                    expected = [metric['means'][j] for j in indices]
                    scores = np.array(result['by_replicate_chips'])
                    np.testing.assert_allclose(scores[:, 3]-scores[:, 0], metric['paired_deltas'], rtol=0, atol=1e-11)
                observed = [result['schedules'][s]['chips']['mean'] for s in ('LL', 'HH')]
                np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-11)
                result['seat_reach_by_schedule'] = {i: r.tolist() for i, r in reach.items()}
            rows[alg] = result
        results[name] = rows
    inputs = [__file__, flat.__file__, flat.pilot.__file__, gate.__file__, loop.__file__, budget.__file__,
              SOURCE, ARCHIVE]
    return {
        'status': 'DEVELOPMENT_ONLY', 'sealed_opponents_touched': False,
        'design': 'Post hoc. Uniform simulator fixed at every root. LL, LH, HL, HH by round.',
        'python': platform.python_version(), 'numpy': np.__version__, 'open_spiel': pyspiel.__version__,
        'sha256_lf': {Path(p).name: flat.sha256_lf(p) for p in inputs},
        'opponent_sha256': {n: p.sha256() for n, p in cases.items()}, 'checks': checks,
        'budgets': BUDGETS, 'order': SCHEDULES, 'opponents': results,
        'cpu_seconds': time.process_time()-cpu, 'wall_seconds': time.perf_counter()-wall,
    }


if __name__ == '__main__':
    flat.write_receipt(run)
