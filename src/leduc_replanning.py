"""Separate reach and continuation effects under a correctly specified opponent."""

import json
import math
import platform
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import pyspiel

import leduc_budget_audit as budget
import leduc_closed_loop as loop
import leduc_cpu_gate as gate
import leduc_flat_mc_audit as flat


DESIGN = flat.PILOT.parents[1] / 'docs/round-allocation-design.md'
PREVIOUS = flat.PILOT.parent / 'round_budgets_2026-12-13.json'
LOW, HIGH = 768, 12288


def two_stage(n, p=Fraction(1, 4)):
    """Odd samples per action. The second decision always finds the deterministic one."""
    if n <= 0 or n % 2 == 0 or not 0 < p < Fraction(1, 2):
        raise ValueError('Expected a positive odd n and a reference probability in (0, 1/2)')
    enter = sum(math.comb(n, j)*p**j*(1-p)**(n-j) for j in range(n//2+1, n+1))
    half = Fraction(1, 2)
    return enter, (half-p)*enter, half*(1+enter)


def choice(pmfs, n, checks):
    return {i: budget.fft_choices(row, n, checks) for i, row in pmfs.items()}


def consistent(seat, beliefs, ref, opponent, n, checks):
    """Perfect recall cancels ego's prefix in the posterior, even off policy."""
    depths = {}
    for i, points in beliefs.items():
        lengths = {len(state.history()) for state, _ in points}
        if len(lengths) != 1:
            raise ValueError('Information set spans different depths')
        depths.setdefault(lengths.pop(), {})[i] = points
    table = ref.table.copy()
    policy = gate.TabularPolicyDict('consistent', table)
    for depth in sorted(depths, reverse=True):
        pmfs = flat.pilot.compute_exact_payoff_pmfs(seat, depths[depth], policy, opponent)
        table.update(choice(pmfs, n, checks))
    return {i: table[i] for i in beliefs}


def difference(reach, q, low, high):
    return math.fsum(r * (high[i][a]-low[i][a]) * value
                     for i, r in reach.items() for a, value in q[i].items())


def decompose(game, seat, ref, opponent, beliefs, q, reach, low, high):
    _, _, _, actual = gate.compute_exact_reach_and_q(
        game, seat, gate.TabularPolicyDict('high', high), opponent)
    pmfs = flat.pilot.compute_exact_payoff_pmfs(seat, beliefs, gate.TabularPolicyDict('low', low), opponent)
    future = {i: {a: flat.pilot.pmf_mean_var(*dist)[0] for a, dist in row.items()} for i, row in pmfs.items()}
    direct = difference(reach, q, low, high)
    shifted = difference(actual, q, low, high)
    total = difference(actual, future, low, high)
    return {'reference_decisions': math.fsum(reach.values()), 'reference_gain': direct,
            'reach_shift': shifted-direct, 'continuation_shift': total-shifted, 'sum': total}


def run():
    """Recompute Flat MC against uniform and align the simulated continuation with execution."""
    cpu, wall = time.process_time(), time.perf_counter()
    previous = json.loads(PREVIOUS.read_bytes())
    if previous['status'] != 'DEVELOPMENT_ONLY' or previous['sealed_opponents_touched'] is not False:
        raise ValueError('Expected public development data')
    game = pyspiel.load_game('leduc_poker', {'players': 2, 'suit_isomorphism': True})
    _, legal, violations = gate.enumerate_game_structure(game)
    if len(legal) != 288 or violations:
        raise ValueError('Unexpected information sets')
    lib, _ = flat.pilot_policies(game, legal)
    ref, opponent = lib['self_ref'], lib['uniform']
    if previous['opponent_sha256']['uniform'] != opponent.sha256():
        raise ValueError('Opponent drift')
    checks = {'max_l1_correction': 0.}
    scores = {}
    for mode in ('reference', 'aligned'):
        tables = {LOW: {}, HIGH: {}}
        regrets = {LOW: 0., HIGH: 0.}
        parts = []
        for seat in (0, 1):
            _, beliefs, q, reach = gate.compute_exact_reach_and_q(game, seat, ref, opponent)
            pmfs = flat.pilot.compute_exact_payoff_pmfs(seat, beliefs, ref, opponent)
            for n, table in tables.items():
                table.update(choice(pmfs, n, checks) if mode == 'reference' else
                             consistent(seat, beliefs, ref, opponent, n, checks))
                regrets[n] += math.fsum(r * table[i][a] * (max(q[i].values())-v)
                                        for i, r in reach.items() for a, v in q[i].items()) / (2*math.fsum(reach.values()))
            parts.append(decompose(game, seat, ref, opponent, beliefs, q, reach, tables[LOW], tables[HIGH]))
        values = {n: loop.exact_closed_loop(game, table, opponent) for n, table in tables.items()}
        if mode == 'reference':
            saved = previous['opponents']['uniform']['flat']['schedules']
            np.testing.assert_allclose(list(values.values()), [saved[s]['chips']['mean'] for s in ('LL', 'HH')],
                                       rtol=0, atol=1e-11)
        delta = values[HIGH]-values[LOW]
        components = {k: (parts[0][k]+parts[1][k])/2 for k in parts[0]}
        np.testing.assert_allclose(components['sum'], delta, rtol=0, atol=1e-11)
        expected = -sum(p['reference_gain']/p['reference_decisions'] for p in parts)/2
        np.testing.assert_allclose(regrets[HIGH]-regrets[LOW], expected, rtol=0, atol=1e-11)
        scores[mode] = {'reference_regret': regrets, 'closed_loop_chips': values, 'delta': delta,
                        'decomposition': components, 'by_seat': parts, 'tables': tables}
    inputs = [__file__, DESIGN, PREVIOUS, flat.__file__, flat.pilot.__file__, gate.__file__,
              budget.__file__, loop.__file__]
    return {'status': 'DEVELOPMENT_ONLY', 'sealed_opponents_touched': False,
            'python': platform.python_version(), 'numpy': np.__version__, 'open_spiel': pyspiel.__version__,
            'sha256_lf': {Path(p).name: flat.sha256_lf(p) for p in inputs},
            'policies': {p.name: p.sha256() for p in (ref, opponent)}, 'budgets': [LOW, HIGH],
            'two_stage_columns': ['entry', 'regret', 'chips'],
            'two_stage': {n: list(map(str, two_stage(n))) for n in range(1, 32, 2)},
            'scores': scores, 'checks': checks, 'cpu_seconds': time.process_time()-cpu,
            'wall_seconds': time.perf_counter()-wall}


if __name__ == '__main__':
    flat.write_receipt(run)
