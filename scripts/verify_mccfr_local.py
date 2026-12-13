"""Project saved policies onto terminal paths and independently check the rankings."""
from hashlib import sha256
import json
from statistics import median

import numpy as np
import pyspiel

from verify_search_tables import ROOT, terminals, gate, flat


def verify():
    path = ROOT / 'results/mccfr_local_2026-12-14.json'
    data = json.loads(path.read_bytes())
    assert data['status'] == 'DEVELOPMENT_ONLY' and not data['sealed_opponents_touched']
    assert list(data['seeds']) == ['1', '101', '102', '103', '104', '105']
    for name, expected in data['sha256_lf'].items():
        folder = {'.py': 'src', '.json': 'results', '.md': 'docs'}[name[name.rindex('.'):]]
        assert flat.sha256_lf(ROOT / folder / name) == expected
    game = pyspiel.load_game('leduc_poker', {'players': 2, 'suit_isomorphism': True})
    _, legal, bad = gate.enumerate_game_structure(game)
    infos = data['infos']
    assert not bad and infos == sorted(legal)
    assert data['pairs'] == [[i, a] for i, key in enumerate(infos) for a in legal[key]]
    index = {(infos[i], a): k for k, (i, a) in enumerate(data['pairs'])}
    owner = np.array([i for i, a in data['pairs']])
    worst = 0.
    ranking = []
    for seed, result in data['seeds'].items():
        solver = pyspiel.ExternalSamplingMCCFRSolver(game, int(seed))
        for _ in range(10000):
            solver.run_iteration()
        opponent = gate.extract_policy_table(seed, legal, solver.average_policy(), mix_eps=.05)
        assert opponent.sha256() == result['policy_sha256']
        plans = [c[mode] for c in result['cells'].values() for mode in ('reference', 'aligned')]
        endpoints = [v[key] for v in plans for key in ('low', 'high')]
        p = np.array([v['p'] for v in endpoints]).T
        assert np.all((p >= 0) & (p <= 1+1e-12))
        for i in range(len(infos)):
            assert max(abs(p[owner == i].sum(axis=0)-1)) < 1e-10
        reach = np.zeros((len(infos), len(endpoints)))
        num, den = np.zeros_like(p), np.zeros_like(p)
        for seat in (0, 1):
            payoff, mass = np.zeros(len(endpoints)), np.zeros(len(endpoints))
            for w, reward, choices in terminals(game, seat, opponent):
                keys = [index[k] for k in choices]
                suffix = w
                for k in reversed(keys):
                    num[k] += reward*suffix
                    den[k] += suffix
                    suffix = suffix*p[k]
                mass += suffix
                payoff += reward*suffix
                for k in keys:
                    reach[owner[k]] += suffix
            assert max(abs(mass-1)) < 1e-10
            saved = [x[seat] for v in plans for x in v['seats']]
            worst = max(worst, max(abs(payoff-saved)))
        q = num/den
        worst = max(worst, abs(q.T-[e['q'] for e in endpoints]).max(),
                    abs(reach.T-[e['reach'] for e in endpoints]).max())
        for i in range(len(infos)):
            q[owner == i] -= q[owner == i].max(axis=0)
        for order, offset in (('forward', 0), ('reverse', 1)):
            terms = (p[:, 1::2]-p[:, ::2])*q[:, offset::2]*reach[owner, 1-offset::2]/2
            worst = max(worst, abs(terms.T-[v[order] for v in plans]).max())
            for plan, subtotal in zip(plans, terms.sum(axis=0)):
                worst = max(worst, abs(plan['delta']-subtotal))
            g = terms[:, 1::2]-terms[:, ::2]
            assert list(result['cells']) == ['00', '10', '01', '11']
            for name, col in zip(('matched', 'belief', 'response', 'interaction', 'G11'),
                                 (g[:, 0], g[:, 1]-g[:, 0], g[:, 2]-g[:, 0],
                                  g @ [1, -1, -1, 1], g[:, 3])):
                worst = max(worst, max(abs(result['local'][order][name]-col)))
            if order == 'forward':
                ranking.append(np.bincount(owner, weights=terms[:, -1]))
    assert worst < 1e-9
    summary = data['concentration']['aligned_forward']['info']
    common = set(range(len(infos)))
    coverages = []
    for i, record in enumerate(summary['rows'].values()):
        losses = -ranking[i].clip(max=0)
        best = sorted(range(len(infos)), key=lambda k: -losses[k])[:10]
        assert record['top'] == best
        common.intersection_update(best)
        training = sum(v for j, v in enumerate(ranking) if j != i)
        other = sorted(range(len(infos)), key=training.__getitem__)[:10]
        assert record['other_top'] == other
        coverages.append(sum(losses[k] for k in other)/sum(losses))
    assert sorted(common) == summary['common'] and abs(median(coverages)-summary['median_held_coverage']) < 1e-10
    print('96 policies, terminal projection max error', worst, 'shared', sorted(common),
          'median held coverage', median(coverages), sha256(path.read_bytes()).hexdigest())


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    verify()
