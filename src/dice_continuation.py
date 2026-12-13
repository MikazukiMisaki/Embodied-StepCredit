"""Matched continuation checks on the public one-die three-sided Liar's Dice game."""

import json
import platform
import time
from pathlib import Path
from statistics import fmean

import numpy as np
import pyspiel

import dice_transfer_pilot as dice
import leduc_closed_loop as loop
import leduc_cpu_gate as gate
import leduc_flat_mc_audit as flat


SOURCE = flat.PILOT.parent / 'dice_transfer_2026-12-13.json'
DESIGN = flat.PILOT.parents[1] / 'docs/dice-continuation-design.md'


def library(game, legal):
    solver = pyspiel.CFRSolver(game)
    for _ in range(1000):
        solver.evaluate_and_update_policy()
    return {
        'uniform': gate.extract_policy_table('uniform', legal, fn=lambda _, a: dict.fromkeys(a, 1.)),
        'challenge': gate.make_biased_policy('challenge', 6, legal),
        'minimum': gate.extract_policy_table('minimum', legal, fn=lambda _, actions: {
            a: 0.3 / len(actions) + 0.7 * (a == min(actions)) for a in actions}),
        'self_ref': gate.extract_policy_table('self_ref', legal, solver.average_policy(), mix_eps=.05),
    }


def build(seat, beliefs, ref, opponent, n, aligned):
    levels = {}
    for i, points in beliefs.items():
        depth, = {len(s.history()) for s, _ in points}
        levels.setdefault(depth if aligned else 0, {})[i] = points
    table = ref.table.copy()
    policy = gate.TabularPolicyDict('continuation', table)
    for level in sorted(levels, reverse=True):
        pmfs = flat.pilot.compute_exact_payoff_pmfs(seat, levels[level], policy, opponent)
        for i, row in pmfs.items():
            if any(not set(v) <= {-1., 1.} for v, _ in row.values()):
                raise ValueError('Expected binary terminal rewards')
            table[i] = dice.choices({a: flat.pilot.pmf_mean_var(*dist)[0] for a, dist in row.items()}, n)
    return {i: table[i] for i in beliefs}


def run():
    """Evaluate two simulated continuations at the four original dice budgets."""
    cpu, wall = time.process_time(), time.perf_counter()
    previous = json.loads(SOURCE.read_bytes())
    if previous['status'] != 'DEVELOPMENT_ONLY' or previous['sealed_opponents_touched'] is not False:
        raise ValueError('Expected public data')
    game = pyspiel.load_game(previous['game'])
    _, legal, violations = gate.enumerate_game_structure(game)
    lib = library(game, legal)
    if violations or len(legal) != 192 or previous['library_sha256'] != {k: p.sha256() for k, p in lib.items()}:
        raise ValueError('Game or policies changed')
    rows = {}
    for name, opponent in lib.items():
        policy = {i: list(row.items()) for i, row in opponent.table.items()}
        bound = fmean(pyspiel.TabularBestResponse(game, s, policy).value(game.new_initial_state().history_str())
                      for s in (0, 1))
        beliefs = [gate.compute_exact_reach_and_q(game, s, lib['self_ref'], opponent)[1] for s in (0, 1)]
        row = {'best_response': bound}
        for mode in ('reference', 'aligned'):
            tables, values = {}, {}
            for n in dice.BUDGETS:
                tables[n] = {i: p for s in (0, 1) for i, p in build(
                    s, beliefs[s], lib['self_ref'], opponent, n, mode == 'aligned').items()}
                values[n] = loop.exact_closed_loop(game, tables[n], opponent)
                if values[n] > bound + 1e-9:
                    raise ArithmeticError('Best response exceeded')
            row[mode] = {'tables': tables, 'values': values, 'delta': values[960]-values[60],
                         'late_delta': values[3840]-values[960], 'gap': bound-values[3840]}
        rows[name] = row
    inputs = [__file__, DESIGN, SOURCE, dice.__file__, gate.__file__, flat.__file__, flat.pilot.__file__, loop.__file__]
    return {'status': 'DEVELOPMENT_ONLY', 'sealed_opponents_touched': False, 'python': platform.python_version(),
            'numpy': np.__version__, 'open_spiel': pyspiel.__version__, 'game': str(game), 'budgets': dice.BUDGETS,
            'sha256_lf': {Path(p).name: flat.sha256_lf(p) for p in inputs}, 'opponents': rows,
            'cpu_seconds': time.process_time()-cpu, 'wall_seconds': time.perf_counter()-wall}


if __name__ == '__main__':
    flat.write_receipt(run)
