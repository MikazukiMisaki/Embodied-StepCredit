"""Post hoc sensitivity of the fully fitted continuation contrast to public MCCFR seeds."""

import json
import platform
import time
from pathlib import Path

import numpy as np
import pyspiel

import leduc_closed_loop as loop
import leduc_cpu_gate as gate
import leduc_flat_mc_audit as flat


TRANSFER = flat.PILOT.parent / 'continuation_transfer_2026-12-13.json'
LIKELIHOOD = flat.PILOT.parent / 'likelihood_audit_2026-12-13.json'
ARCHIVE = flat.PILOT.parent / 'budget_audit_2026-12-13.json'
SEEDS = (101, 102, 103, 104, 105)


def policies(game, legal):
    for seed in SEEDS:
        solver = pyspiel.ExternalSamplingMCCFRSolver(game, seed)
        for _ in range(10000):
            solver.run_iteration()
        yield gate.extract_policy_table(f'mccfr_{seed}', legal, solver.average_policy(), mix_eps=.05)


def run():
    """Score the two existing self_ref planners against five previously studied opponents."""
    wall, cpu = time.perf_counter(), time.process_time()
    transfer, likelihood, archive = [json.loads(p.read_bytes()) for p in (TRANSFER, LIKELIHOOD, ARCHIVE)]
    for data in (transfer, likelihood, archive):
        if data['status'] != 'DEVELOPMENT_ONLY' or data['sealed_opponents_touched'] is not False:
            raise ValueError('Expected public inputs')
    game = pyspiel.load_game('leduc_poker', {'players': 2, 'suit_isomorphism': True})
    _, legal, violations = gate.enumerate_game_structure(game)
    if violations or len(legal) != 288:
        raise ValueError('Game changed')
    rows = {}
    for opponent in policies(game, legal):
        name = opponent.name
        saved = archive['opponents'][name]
        if saved['model'] != 'self_ref' or opponent.sha256() != likelihood['opponents'][name]['policy_sha256']:
            raise ValueError('Opponent or model changed')
        row = {'policy_sha256': opponent.sha256()}
        for mode, plans in transfer['plans']['self_ref'].items():
            values = {}
            for n, table in plans.items():
                law = {i: {int(a): p for a, p in probs.items()} for i, probs in table.items()}
                values[n] = loop.exact_closed_loop(game, law, opponent)
                if mode == 'reference':
                    np.testing.assert_allclose(values[n], saved['curve'][n]['closed_loop_chips'], atol=1e-10, rtol=0)
            row[mode] = {'values': values, 'delta': values['12288']-values['768']}
        row['G11'] = row['aligned']['delta']-row['reference']['delta']
        rows[name] = row
    inputs = [__file__, TRANSFER, LIKELIHOOD, ARCHIVE, gate.__file__, flat.__file__, loop.__file__]
    return {'status': 'DEVELOPMENT_ONLY', 'sealed_opponents_touched': False, 'python': platform.python_version(),
            'numpy': np.__version__, 'open_spiel': pyspiel.__version__, 'model': 'self_ref', 'opponents': rows,
            'sha256_lf': {Path(p).name: flat.sha256_lf(p) for p in inputs},
            'cpu_seconds': time.process_time()-cpu, 'wall_seconds': time.perf_counter()-wall}


if __name__ == '__main__':
    flat.write_receipt(run)
