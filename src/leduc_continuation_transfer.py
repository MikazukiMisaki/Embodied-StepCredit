"""Check the continuation intervention across matched and misspecified simulators."""

import json
import math
import platform
import time
from pathlib import Path
from statistics import fmean

import numpy as np
import pyspiel

import leduc_budget_audit as budget
import leduc_closed_loop as loop
import leduc_cpu_gate as gate
import leduc_flat_mc_audit as flat
import leduc_replanning as replanning


DESIGN = flat.PILOT.parents[1] / 'docs/continuation-transfer-design.md'
MATCHED = flat.PILOT.parent / 'replanning_2026-12-13.json'
REHEARSAL = flat.PILOT.parent / 'rehearsal_v1_2026-12-13/receipt.json'
BUDGETS = (768, 12288)


def build(game, ref, model, checks):
    plans = {mode: {n: {} for n in BUDGETS} for mode in ('reference', 'aligned')}
    for seat in (0, 1):
        _, beliefs, _, _ = gate.compute_exact_reach_and_q(game, seat, ref, model)
        base = flat.pilot.compute_exact_payoff_pmfs(seat, beliefs, ref, model)
        for n in BUDGETS:
            plans['reference'][n].update(replanning.choice(base, n, checks))
            aligned = replanning.consistent(seat, beliefs, ref, model, n, checks)
            plans['aligned'][n].update(aligned)
            final = gate.TabularPolicyDict('aligned', aligned)
            pmfs = flat.pilot.compute_exact_payoff_pmfs(seat, beliefs, final, model)
            replay = replanning.choice(pmfs, n, checks)
            error = max(abs(p-replay[i][a]) for i, row in aligned.items() for a, p in row.items())
            checks['max_fixed_point_error'] = max(error, checks['max_fixed_point_error'])
            if error > 1e-9:
                raise ArithmeticError('Simulated continuation differs from execution')
    return plans


def evaluate(game, ref, opponent, plans):
    table = {i: list(row.items()) for i, row in opponent.table.items()}
    root = game.new_initial_state().history_str()
    bound = fmean(pyspiel.TabularBestResponse(game, seat, table).value(root) for seat in (0, 1))
    oracle = [gate.compute_exact_reach_and_q(game, seat, ref, opponent)[2:] for seat in (0, 1)]
    scores = {'best_response': bound, 'policy_sha256': opponent.sha256()}
    for mode, policies in plans.items():
        values, regrets = {}, {}
        for n, policy in policies.items():
            values[n] = loop.exact_closed_loop(game, policy, opponent)
            if values[n] > bound + 1e-9:
                raise ArithmeticError('Exceeded best response')
            regrets[n] = fmean(math.fsum(w*policy[i][a]*(max(q[i].values())-v)
                                         for i, w in reach.items() for a, v in q[i].items()) / math.fsum(reach.values())
                               for q, reach in oracle)
        scores[mode] = {'closed_loop_chips': values, 'reference_regret': regrets,
                        'delta': values[BUDGETS[1]]-values[BUDGETS[0]]}
    scores['aligned_minus_reference'] = {n: scores['aligned']['closed_loop_chips'][n] -
                                        scores['reference']['closed_loop_chips'][n] for n in BUDGETS}
    return scores


def run():
    """Run the fixed-model transfer check, using only the public development policies."""
    cpu, wall = time.process_time(), time.perf_counter()
    previous = json.loads(MATCHED.read_bytes())
    saved = json.loads(REHEARSAL.read_bytes())
    for r in (previous, saved):
        if r['status'] != 'DEVELOPMENT_ONLY' or r['sealed_opponents_touched'] is not False:
            raise ValueError('Expected public development data')
    game = pyspiel.load_game('leduc_poker', {'players': 2, 'suit_isomorphism': True})
    _, legal, violations = gate.enumerate_game_structure(game)
    if len(legal) != 288 or violations:
        raise ValueError('Game changed')
    lib, dev = flat.pilot_policies(game, legal)
    if saved['library_sha256'] != {k: p.sha256() for k, p in lib.items()}:
        raise ValueError('Library drift')
    ref = lib['self_ref']
    checks = {'max_l1_correction': 0., 'max_fixed_point_error': 0.}
    start = time.process_time()
    plans = {k: build(game, ref, model, checks) for k, model in lib.items()}
    duration = time.process_time()-start
    results = {}
    for name, opponent in (dev | lib).items():
        if name in lib:
            model = name
        else:
            archived = saved['opponents'][name]
            if archived['policy_sha256'] != opponent.sha256():
                raise ValueError('Opponent drift')
            counts = archived['map_counts']
            model = max(counts, key=counts.get)
        results[name] = {'model': model, **evaluate(game, ref, opponent, plans[model])}
    for mode, row in previous['scores'].items():
        for n in BUDGETS:
            np.testing.assert_allclose(results['uniform'][mode]['closed_loop_chips'][n],
                                       row['closed_loop_chips'][str(n)], rtol=0, atol=1e-11)
    families = saved['primary_panel']['family_members']
    panel = {mode: {n: fmean(fmean(results[o][mode]['closed_loop_chips'][n] for o in group)
                             for group in families.values()) for n in BUDGETS} for mode in previous['scores']}
    inputs = [__file__, DESIGN, MATCHED, REHEARSAL, replanning.__file__, gate.__file__, flat.__file__,
              flat.pilot.__file__, loop.__file__, budget.__file__]
    return {'status': 'DEVELOPMENT_ONLY', 'sealed_opponents_touched': False, 'python': platform.python_version(),
            'numpy': np.__version__, 'open_spiel': pyspiel.__version__, 'budgets': BUDGETS,
            'sha256_lf': {Path(p).name: flat.sha256_lf(p) for p in inputs}, 'checks': checks,
            'plans': plans, 'opponents': results, 'families': families, 'panel_chips': panel,
            'plan_and_recheck_cpu_seconds': duration, 'cpu_seconds': time.process_time()-cpu,
            'wall_seconds': time.perf_counter()-wall}


if __name__ == '__main__':
    flat.write_receipt(run)
