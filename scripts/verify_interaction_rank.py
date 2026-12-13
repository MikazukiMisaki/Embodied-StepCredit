"""Exact witnesses, OpenSpiel prefix recovery and a fixed-design noise check."""
from __future__ import annotations

import argparse
from collections import defaultdict
from fractions import Fraction as F
from hashlib import sha256
from importlib.metadata import version
from itertools import permutations, product
import json
from math import comb
from pathlib import Path
import sys

import numpy as np
import pyspiel


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/interaction_rank_2026-12-14.json'
HALF = F(1, 2)
RANKS = range(3)
STATES = [(x, y, x*y) for x, y in product((-1, 1), repeat=2)]


def majority(n, p):
    return sum(comb(n, k) * p**k * (1-p)**(n-k) for k in range(n//2+1, n+1))


def budgets(q):
    values = {}
    for n in range(1, 32, 2):
        p = majority(n, q)
        m = (n+1)//2
        diff = majority(n+2, q) - p
        assert diff == comb(n, m) * (q*(1-q))**m * (2*q-1)
        assert (diff > 0) == (q > HALF) and diff != 0
        values[n] = round(float(p), 12)
    return values


def interaction():
    # Coefficients in the orthogonal basis [1,x,y,xy].
    u = np.array([[1, *z] for z in STATES], dtype=object)
    assert np.array_equal(u.T @ u, 4*np.eye(4, dtype=int))
    a = d = F(1, 5)
    b = u @ np.array([[1, 1], [2*a, 2*a], [0, 2*a], [0, 0]], object) / F(4)
    r = u @ np.array([[HALF, HALF], [d/2, d/2], [0, -d], [0, 0]], object)
    assert min(b.flat) > 0 and list(b.sum(axis=0)) == [1, 1] and 0 < r.min() < r.max() < 1
    q = b.T @ r
    assert q.tolist() == [[HALF+a*d, HALF+a*d], [HALF+a*d, HALF-a*d]]
    db, dr = b[:, 1]-b[:, 0], r[:, 1]-r[:, 0]
    tv = sum(abs(db))/2
    delta = q[1, 1]-q[0, 1]-q[1, 0]+q[0, 0]
    assert delta == db @ dr == -2*a*d
    assert abs(delta) == tv*np.ptp(dr) == 2*tv*max(abs(dr))
    shifted = dr + F(3, 20)
    assert db @ shifted == delta and abs(delta) == tv*np.ptp(shifted) < 2*tv*max(abs(shifted))
    return dict(q=q.tolist(), interaction=delta, tv=tv, span=np.ptp(dr),
                shifted_sup_bound=2*tv*max(abs(shifted)),
                play_by_odd_samples={str(p): budgets(p) for p in sorted(set(q.flat))})


def kernel(beta, gamma, s):
    signal = [(1+s*sum(i*j for i, j in zip(z, beta)))/F(2) for z in STATES]
    response = [HALF+s*sum(i*j for i, j in zip(z, gamma)) for z in STATES]
    assert all(0 < p < 1 for p in signal+response) and sum(signal)/4 == HALF
    return [p/2 for p in signal], response


def worlds():
    result = {}
    laws = []
    for name, (i, j) in zip('ABCD', product((1, -1), repeat=2)):
        beta = [F(-j, 5), F(-j, 5), F(j, 5)]
        gamma = [0, 0, F(i, 5)] if i == j else [F(i, 5), 0, 0]
        cells = {}
        for s in (1, -1):
            b, r = kernel(beta, gamma, s)
            bh, rh = kernel([F(3, 20)]*3, [F(-3, 20)]*3, s)
            q = [sum(p*y for p, y in zip(v, w)) for w in (r, rh) for v in (b, bh)]
            assert q == [F(27, 50), HALF+F(3*i, 100), HALF+F(3*j, 100), F(173, 400)]
            cells[s] = dict(zip(('00', '10', '01', '11'), q))
        result[name] = cells
        # Each vector lists (stop, play-loss, play-win) at each signal.
        laws.append([[v for s, t in zip((1, -1), policy) for v in
                      (HALF*(1-t), HALF*t*(1-cells[s]['00']), HALF*t*cells[s]['00'])]
                     for policy in product((0, 1), repeat=2)])
    assert all(law == laws[0] for law in laws) and all(sum(p) == 1 for p in laws[0])
    assert len({(w[1]['10'], w[1]['01']) for w in result.values()}) == 4
    return dict(cells=result, pure_policy_laws=laws[0], uniform_bayes=sum(max(p for p in col)/4
                for col in zip(*(w[-1] for w in laws))),
                play_by_odd_samples={str(q): budgets(q) for q in (F(47, 100), F(53, 100), F(173, 400))})


def exact_matrix(matrix, expected_inverse, det):
    # Integer candidate is a certificate. Check both products over rationals.
    inv = np.asarray(expected_inverse, dtype=int).astype(object)
    assert np.array_equal(matrix @ inv, np.eye(3)) and np.array_equal(inv @ matrix, np.eye(3))
    assert sum((-1)**sum(p[i] > p[j] for i in RANKS for j in range(i+1, 3)) *
               matrix[0, p[0]]*matrix[1, p[1]]*matrix[2, p[2]] for p in permutations(RANKS)) == det
    return dict(matrix=matrix.tolist(), inverse=inv.tolist(), determinant=det,
                inverse_inf=max(abs(inv).sum(axis=1)), min_column_sq=min((inv**2).sum(axis=0)),
                kappa2=round(float(np.linalg.cond(matrix.astype(float))), 8))


def deals(game):
    first = np.full((3, 3), F(0))
    board = np.full((3, 3, 3), F(0))
    start = game.new_initial_state()
    for i, pi in start.chance_outcomes():
        assert pi == 1/3
        for j, pj in start.child(i).chance_outcomes():
            first[i, j] = F(pj).limit_denominator(5)
            for c, pc in start.child(i).child(j).child(1).child(1).chance_outcomes():
                board[c, i, j] = first[i, j]*F(pc).limit_denominator(4)
    assert np.array_equal(board.sum(axis=0), first)
    out = {'first': exact_matrix(first, 2-5*np.eye(3, dtype=int), F(1, 25))}
    for c in RANKS:
        order = [c, *[i for i in RANKS if i != c]]
        m = board[c][np.ix_(order, order)]
        assert m.tolist() == (m.T).tolist()
        out['JQK'[c]] = dict(
            joint=exact_matrix(m, [[-15, 5, 5], [5, -5, 5], [5, 5, -5]], F(1, 500)),
            conditional=exact_matrix(m/m.sum(axis=1, keepdims=True),
                                     [[-3, 2, 2], [1, -2, 2], [1, 2, -2]], F(1, 16)))
    return out, first.astype(float), board.astype(float)


def recover(game, first, board):
    # Generate prefix probabilities directly by traversal. Actor 0/1 is the
    # unknown opponent in separate passes. Ignore all terminal observations.
    solver = pyspiel.ExternalSamplingMCCFRSolver(game, 1)
    for _ in range(10000):
        solver.run_iteration()
    policy = solver.average_policy()
    groups = defaultdict(lambda: np.zeros((3, 3)))
    truth = {}

    def walk(state, prob, known, actor):
        if state.is_terminal():
            return
        if state.is_chance_node():
            for a, p in state.chance_outcomes():
                walk(state.child(a), prob*p, known, actor)
            return
        actions = state.legal_actions()
        if state.current_player() != actor:
            for a in actions:
                walk(state.child(a), prob/len(actions), known/len(actions), actor)
            return
        history = state.history()
        i, j = history[1-actor], history[actor]
        key = actor, tuple(history[2:]), '[Round 2]' in state.information_state_string()
        raw = policy.action_probabilities(state.information_state_string())
        row = np.zeros(3)
        for a in actions:
            row[a] = .95*raw.get(a, 0.)+.05/len(actions)
            groups[key][i, a] += prob*row[a]/known
            walk(state.child(a), prob*row[a], known, actor)
        truth[key, j] = row

    for actor in (0, 1):
        walk(game.new_initial_state(), 1., 1/3, actor)
    errors = [[], []]
    for (actor, h, second), y in groups.items():
        # Round-one histories ending in check/check or a call admit a board.
        if second:
            k = next(k for k in range(2, len(h)) if h[k-1] == 1)
            design = board[h[k]]
        else:
            design = first
        flows = np.linalg.solve(design, y)
        assert flows.sum(axis=1).min() > 0
        estimate = flows / flows.sum(axis=1, keepdims=True)
        for j in RANKS:
            errors[second].append(float(max(abs(estimate[j]-truth[(actor, h, second), j]))))
    assert sum(map(len, errors)) == len(truth) == 288 and max(map(max, errors)) < 1e-10
    return [{'sets': len(e), 'max_error': max(e)} for e in errors]


def noise(matrix):
    rng = np.random.default_rng(101)
    inv = np.linalg.inv(matrix)
    trials = 60000
    out = []
    for T, n in ((256, 8), (512, 16), (1024, 32), (1024, 8), (1024, 16)):
        counts = np.array([n, T//4, T//4])
        B = inv / np.sqrt(counts/T)
        L = np.linalg.norm(B, 2)
        cov = B @ B.T/(4*T)
        fisher = 4*matrix.T @ np.diag(counts) @ matrix
        assert np.allclose(cov @ fisher, np.eye(3))
        u = np.linalg.svd(B)[0][:, 0]
        alpha = min(.25, L/(8*np.sqrt(T)))
        shift = matrix @ (alpha*u)
        kl = counts @ (2*shift*np.log((.5+shift)/(.5-shift)))
        assert kl <= 1/3+1e-12 and np.isclose(counts @ shift**2, T*(alpha/L)**2)
        samples = rng.binomial(counts, .5, size=(trials, 3))/counts @ inv.T
        measured = np.var(samples @ u, ddof=1)
        expected = L**2/(4*T)
        assert abs(measured/expected-1) < .025
        out.append(dict(T=T, counts=counts.tolist(), kl=round(float(kl), 8),
                        minimax_floor=round(float(alpha**2/4), 9), variance=round(float(expected), 8),
                        empirical=round(float(measured), 8), rare_row_term=float(17/(4*n))))
    return dict(trials=trials, seed=101, designs=out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--write', action='store_true', help='create dated receipt exclusively')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Run without -O')
    game = pyspiel.load_game('leduc_poker', {'players': 2, 'suit_isomorphism': True})
    matrices, first, board = deals(game)
    result = dict(status='DEVELOPMENT_ONLY', python=sys.version.split()[0], numpy=np.__version__,
                  spiel=version('open-spiel'), source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  p6=interaction(), p7=worlds(), matrices=matrices,
                  mccfr_1_prefix_recovery=recover(game, first, board), noise=noise(first))
    assert result['p7']['uniform_bayes'] == F(1, 4)
    data = (json.dumps(result, indent=2, default=str, allow_nan=False)+'\n').encode()
    if args.write:
        with OUT.open('xb') as f:
            f.write(data)
    else:
        assert OUT.read_bytes() == data, 'recomputed evidence differs'
    print(OUT.name, sha256(data).hexdigest(), result['mccfr_1_prefix_recovery'], result['noise'])


if __name__ == '__main__':
    main()
