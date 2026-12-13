"""Re-evaluate all saved search policies by projecting terminal hands onto decisions."""

import argparse
import base64
import hashlib
import json
import math
import sys
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyspiel
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import leduc_cpu_gate as gate
import leduc_flat_mc_audit as flat


def terminals(game, seat, opponent):
    """Each leaf has exogenous mass and a sequence of required player actions."""
    stack = [(game.new_initial_state(), 1., ())]
    while stack:
        state, weight, decisions = stack.pop()
        if state.is_terminal():
            yield weight, state.returns()[seat], decisions
        elif state.is_chance_node():
            for a, p in state.chance_outcomes():
                if p:
                    stack.append((state.child(a), weight*p, decisions))
        else:
            player = state.current_player()
            info = state.information_state_string(player)
            if player == seat:
                if any(i == info for i, _ in decisions):
                    raise ValueError('Information set revisited in a single hand')
                for a in state.legal_actions():
                    stack.append((state.child(a), weight, decisions + ((info, a),)))
            else:
                for a, p in opponent.table[info].items():
                    stack.append((state.child(a), weight*p, decisions))


def project(leaves, reference):
    reach, numerators = defaultdict(float), defaultdict(float)
    mass = value = 0.
    for weight, reward, path in leaves:
        w = weight * math.prod(reference.table[i][a] for i, a in path)
        mass += w
        value += w * reward
        for i, a in path:
            reach[i] += w
            numerators[i, a] += w * reward / reference.table[i][a]
    if abs(mass - 1) > 1e-12 or len(reach) != 144:
        raise ArithmeticError('Reference projection failed')
    advantages = {}
    for i, r in reach.items():
        q = {a: numerators[i, a] / r for a in reference.table[i]}
        baseline = sum(reference.table[i][a]*q[a] for a in q)
        advantages[i] = {a: v - baseline for a, v in q.items()}
    return reach, advantages, value


def evaluate(leaves, projection, choices, shape):
    reach, advantages, base = projection
    total = math.fsum(reach.values())
    direct, risk, mass, value, shift = [np.zeros(shape) for _ in range(5)]
    for i, r in reach.items():
        row = advantages[i]
        selected = np.choose(choices[i], [row[a] for a in sorted(row)])
        direct += r * selected
        risk += r * (max(row.values()) - selected) / total
    # The performance difference identity uses the planner's own reach.
    # Sum reference advantages along each realized path and subtract the
    # reference-reach part to directly evaluate the shift term.
    for w, reward, path in leaves:
        mask = np.ones(shape, dtype=bool)
        path_advantage = 0.
        for i, a in path:
            mask &= choices[i] == sorted(advantages[i]).index(a)
            path_advantage += advantages[i][a]
        mass += w * mask
        value += (w * reward) * mask
        shift += (w * path_advantage) * mask
    np.testing.assert_allclose(mass, 1., rtol=0, atol=1e-11)
    np.testing.assert_allclose(value, base + shift, rtol=0, atol=1e-11)
    return {'regret': risk, 'chips': value, 'direct': direct, 'interaction': shift - direct}


def decode(row, infos, shape):
    raw = zlib.decompress(base64.b64decode(row['action_indices_zlib_base64'], validate=True))
    if hashlib.sha256(raw).hexdigest() != row['action_sha256']:
        raise ValueError('Action digest mismatch')
    return dict(zip(infos, np.frombuffer(raw, dtype=np.uint8).reshape(len(infos), *shape), strict=True))


def verify(receipt):
    if (receipt['status'] != 'DEVELOPMENT_ONLY' or receipt['sealed_opponents_touched'] is not False
            or receipt['repeats'] != 512 or receipt['budgets'] != [24, 96, 384, 768, 1536, 3072, 6144, 12288]):
        raise ValueError('Unexpected search experiment')
    game = pyspiel.load_game('leduc_poker', {'players': 2, 'suit_isomorphism': True})
    _, legal, violations = gate.enumerate_game_structure(game)
    if violations or len(legal) != 288:
        raise ArithmeticError('Information sets changed')
    lib, dev = flat.pilot_policies(game, legal)
    ref, opponent = lib['self_ref'], dev['dev_handcrafted_v1']
    if receipt['policies'] != {p.name: p.sha256() for p in (ref, opponent, lib['uniform'])}:
        raise ValueError('Policy drift')
    leaves = [list(terminals(game, s, opponent)) for s in (0, 1)]
    projections = [project(paths, ref) for paths in leaves]
    shape = receipt['repeats'], len(receipt['budgets'])
    critical = float(t.isf(.05 / 8, shape[0]-1))
    if abs(critical - receipt['critical_t']) > 1e-11:
        raise ValueError('Critical value changed')
    errors = []
    for alg in ('root', 'tree'):
        for c in ('00', '10', '01', '11'):
            row = receipt['results'][alg][c]
            table = decode(row, sorted(legal), shape)
            seats = [evaluate(paths, projection, table, shape) for paths, projection in zip(leaves, projections)]
            for key in seats[0]:
                estimate = (seats[0][key] + seats[1][key]) / 2
                diffs = estimate[:, -1] - estimate[:, 3]
                metric = row['metrics'][key]
                se = diffs.std(ddof=1) / math.sqrt(len(diffs))
                for observed, expected in ((metric['means'], estimate.mean(axis=0)), (metric['paired_deltas'], diffs),
                                           (metric['delta'], diffs.mean()), (metric['mc_se'], se),
                                           (metric['interval'], diffs.mean() + np.array([-1, 1])*critical*se)):
                    np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-11)
                    errors.append(float(np.max(np.abs(observed - expected))))
    return max(errors)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('receipt', nargs='?', type=Path, default=ROOT / 'results/search_extension_2026-12-13.json')
    error = verify(json.loads(parser.parse_args().receipt.read_bytes()))
    print(f'32,768 policies checked by terminal projection | max absolute discrepancy {error:.3g}')
