"""Cross belief and response substitutions with aligned and reference continuations."""

import json
import platform
import time
from pathlib import Path
from statistics import fmean

import numpy as np
import pyspiel

import leduc_budget_audit as budget
import leduc_closed_loop as loop
import leduc_continuation_transfer as transfer
import leduc_cpu_gate as gate
import leduc_flat_mc_audit as flat
import leduc_replanning as replanning


DESIGN = flat.PILOT.parents[1] / 'docs/continuation-cells-design.md'
PREVIOUS = flat.PILOT.parent / 'continuation_transfer_2026-12-13.json'


def build(game, ref, belief_model, response, checks):
    plans = {mode: {n: {} for n in transfer.BUDGETS} for mode in ('reference', 'aligned')}
    for seat in (0, 1):
        _, beliefs, _, _ = gate.compute_exact_reach_and_q(game, seat, ref, belief_model)
        base = flat.pilot.compute_exact_payoff_pmfs(seat, beliefs, ref, response)
        for n in transfer.BUDGETS:
            plans['reference'][n].update(replanning.choice(base, n, checks))
            plans['aligned'][n].update(replanning.consistent(seat, beliefs, ref, response, n, checks))
    return plans


def contrasts(cells):
    diff = {c: row['aligned']['delta'] - row['reference']['delta'] for c, row in cells.items()}
    return {'G': diff, 'matched': diff['00'], 'belief': diff['10']-diff['00'],
            'response': diff['01']-diff['00'], 'interaction': diff['11']-diff['10']-diff['01']+diff['00']}


def run():
    """Evaluate the four public development opponents using fixed modal fits."""
    cpu, wall = time.process_time(), time.perf_counter()
    previous = json.loads(PREVIOUS.read_bytes())
    if previous['status'] != 'DEVELOPMENT_ONLY' or previous['sealed_opponents_touched'] is not False:
        raise ValueError('Expected public development results')
    game = pyspiel.load_game('leduc_poker', {'players': 2, 'suit_isomorphism': True})
    _, legal, violations = gate.enumerate_game_structure(game)
    if len(legal) != 288 or violations:
        raise ValueError('Game changed')
    lib, dev = flat.pilot_policies(game, legal)
    families = previous['families']
    checks = {'max_l1_correction': 0., 'max_fitted_discrepancy': 0.}
    rows = {}
    for group in families.values():
        for name in group:
            old = previous['opponents'][name]
            truth, model = dev[name], lib[old['model']]
            if truth.sha256() != old['policy_sha256'] or model.sha256() != previous['opponents'][model.name]['policy_sha256']:
                raise ValueError('Policy drift')
            cells = {}
            for cell in flat.CELLS:
                belief = (truth, model)[int(cell[0])]
                response = (truth, model)[int(cell[1])]
                plans = build(game, lib['self_ref'], belief, response, checks)
                scores = transfer.evaluate(game, lib['self_ref'], truth, plans)
                for mode, tables in plans.items():
                    scores[mode]['gap'] = {n: scores['best_response']-v for n, v in scores[mode]['closed_loop_chips'].items()}
                    if cell == '11':
                        for n, policy in tables.items():
                            saved = previous['plans'][model.name][mode][str(n)]
                            error = max(abs(p-saved[i][str(a)]) for i, row in policy.items() for a, p in row.items())
                            checks['max_fitted_discrepancy'] = max(error, checks['max_fitted_discrepancy'])
                            if error > 1e-10:
                                raise ArithmeticError('Fitted action law changed')
                cells[cell] = {**scores, 'tables': plans}
            rows[name] = {'model': model.name, 'cells': cells, **contrasts(cells)}
    panel = {}
    for c in flat.CELLS:
        panel[c] = {}
        for mode in ('reference', 'aligned'):
            metrics = {}
            for key in ('closed_loop_chips', 'reference_regret', 'gap'):
                metrics[key] = {n: fmean(fmean(rows[o]['cells'][c][mode][key][n] for o in group)
                                         for group in families.values()) for n in transfer.BUDGETS}
            values = metrics['closed_loop_chips']
            panel[c][mode] = {**metrics, 'delta': values[12288]-values[768]}
    inputs = [__file__, DESIGN, PREVIOUS, transfer.__file__, replanning.__file__, gate.__file__, flat.__file__,
              flat.pilot.__file__, loop.__file__, budget.__file__]
    return {'status': 'DEVELOPMENT_ONLY', 'sealed_opponents_touched': False,
            'python': platform.python_version(), 'numpy': np.__version__, 'open_spiel': pyspiel.__version__,
            'sha256_lf': {Path(p).name: flat.sha256_lf(p) for p in inputs}, 'checks': checks,
            'families': families, 'budgets': transfer.BUDGETS, 'opponents': rows,
            'panel': {'cells': panel, **contrasts(panel)}, 'cpu_seconds': time.process_time()-cpu,
            'wall_seconds': time.perf_counter()-wall}


if __name__ == '__main__':
    flat.write_receipt(run)
