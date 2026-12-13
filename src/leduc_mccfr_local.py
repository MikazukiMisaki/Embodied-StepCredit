"""Development-only localization of finite-budget changes in six public opponents."""
import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from statistics import fmean, median
import sys

import numpy as np
import pyspiel

import leduc_continuation_cells as factorial
import leduc_cpu_gate as gate
import leduc_flat_mc_audit as flat
import leduc_closed_loop as loop
import leduc_likelihood_audit as likelihood

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'results/mccfr_local_2026-12-14.json'
DESIGN = ROOT / 'docs/mccfr-local-design.md'
SEEDS = (1, 101, 102, 103, 104, 105)
MODES = ('reference', 'aligned')
BUDGETS = (768, 12288)
ARCHIVES = {
    'continuation_cells': 'c0864147be9b2e5777f30dbaab6aceccfe671c0c838ee6794d63f950452014b3',
    'continuation_transfer': '2e819b7d77f79bd608e984f4b70e6c37ac37dd972108871112fce7ee844b8be1',
    'continuation_seeds': 'f22e6c7bdb7b252c51e22253242774df2603652d44b3963fbb157c318193cbf1',
}


def archives():
    data = {}
    hashes = {p.name: flat.sha256_lf(p) for p in (Path(__file__), DESIGN, Path(likelihood.__file__))}
    for name, digest in ARCHIVES.items():
        path = OUTPUT.parent / f'{name}_2026-12-13.json'
        assert flat.sha256_lf(path) == digest
        d = json.loads(path.read_bytes())
        assert d['status'] == 'DEVELOPMENT_ONLY' and d['sealed_opponents_touched'] is False
        hashes[path.name] = digest
        for filename, expected in d['sha256_lf'].items():
            if filename.endswith('.py'):
                assert flat.sha256_lf(ROOT / 'src' / filename) == expected
                hashes[filename] = expected
        data[name] = d
    return data, hashes


def unpack(tables):
    return {m: {int(n): {i: {int(a): p for a, p in row.items()} for i, row in law.items()}
                for n, law in policies.items()} for m, policies in tables.items()}


def diagnostics(game, ref, opponent, infos):
    # Joint distribution before the most recent opponent action. Counterfactual
    # rank strata include other private cards at the same public prefix.
    rows = defaultdict(lambda: np.zeros((3, 3)))
    post = defaultdict(lambda: np.zeros((2, 3)))
    previous = {}

    def visit(state, seat, mass, last):
        if state.is_terminal():
            return
        if state.is_chance_node():
            for a, p in state.chance_outcomes():
                visit(state.child(a), seat, mass*p, last)
            return
        info = state.information_state_string()
        h = state.history()
        i, j = h[seat], h[1-seat]
        if state.current_player() == seat:
            assert previous.setdefault(info, last) == last
            post[info][:, j] += mass
            actual = ref.table[info]
        else:
            last = (seat, tuple(h[2:]))
            rows[last][i, j] += mass[0]
            actual = opponent.table[info]
        for a, p in actual.items():
            visit(state.child(a), seat, mass*[p, ref.table[info][a]], last)

    for seat in (0, 1):
        visit(game.new_initial_state(), seat, np.ones(2), None)
    result = []
    for info in infos:
        p = post[info]
        b, bh = p / p.sum(axis=1, keepdims=True)
        entry = dict(tv=float(abs(b-bh).sum()/2), logger_count=float(p[0].sum()*128))
        last = previous[info]
        if last is not None:
            mass = rows[last]
            counts = 128*mass.sum(axis=1)
            A = mass/mass.sum(axis=1, keepdims=True)
            entry.update(prefix=list(last[1]), counts=counts.tolist(), kappa=float(np.linalg.cond(A)),
                         noise=float(1/np.linalg.svdvals(np.sqrt(counts)[:, None]*A)[-1]))
        result.append(entry)
    return result


def evaluate(game, opponent, table, infos, actions):
    # Carry chance and opponent reach separately from own reach. This also
    # evaluates Q below zero-probability actions without dividing by own reach.
    q = {i: dict.fromkeys(actions[i], 0.) for i in infos}
    cf = dict.fromkeys(infos, 0.)
    reach = dict.fromkeys(infos, 0.)

    def walk(state, seat, weight, own):
        if state.is_terminal():
            return state.returns()[seat]
        if state.is_chance_node():
            return sum(p*walk(state.child(a), seat, weight*p, own) for a, p in state.chance_outcomes())
        info = state.information_state_string()
        if state.current_player() != seat:
            return sum(p*walk(state.child(a), seat, weight*p, own) for a, p in opponent.table[info].items())
        cf[info] += weight
        reach[info] += own*weight
        value = 0.
        for a, p in table[info].items():
            future = walk(state.child(a), seat, weight, own*p)
            q[info][a] += weight*future
            value += p*future
        return value

    values = [walk(game.new_initial_state(), s, 1., 1.) for s in (0, 1)]
    check = abs(fmean(values)-loop.exact_closed_loop(game, table, opponent))
    assert check < 1e-10 and min(cf.values()) > 0
    return values, np.array([reach[i] for i in infos]), np.array([q[i][a]/cf[i] for i in infos for a in actions[i]])


def contrast(game, opponent, policies, infos, actions, owners, seats, checks):
    results = []
    for n in BUDGETS:
        law = policies[n]
        assert set(law) == set(infos)
        for i in infos:
            assert set(law[i]) == set(actions[i]) and min(law[i].values()) >= 0
            assert abs(sum(law[i].values())-1) < 1e-10
        p = np.array([law[i][a] for i in infos for a in actions[i]])
        values, reach, q = evaluate(game, opponent, law, infos, actions)
        best = np.maximum.reduceat(q, np.r_[0, np.flatnonzero(np.diff(owners))+1])
        results.append((values, reach, q, p, q-best[owners]))
    low, high = results
    delta = high[3]-low[3]
    forward = .5*high[1][owners]*delta*low[4]
    reverse = .5*low[1][owners]*delta*high[4]
    diff = np.subtract(high[0], low[0])
    for terms in (forward, reverse):
        error = max(abs(2*terms[seats == s].sum()-diff[s]) for s in (0, 1))
        checks['max_residual'] = max(checks['max_residual'], float(error))
        assert error < 1e-9
    row = dict(values=[fmean(v[0]) for v in results], seats=[v[0] for v in results],
               delta=fmean(diff), forward=forward.tolist(), reverse=reverse.tolist())
    for label, (_, r, q, p, _) in zip(('low', 'high'), results):
        row[label] = dict(reach=r.tolist(), q=q.tolist(), p=p.tolist())
    return row


def localize(game, ref, truth, seed, data, infos, actions, owners, seats, checks):
    one = data['continuation_cells']['opponents']['dev_mccfr_1']['cells']
    old = (data['continuation_transfer'] if seed == 1 else data['continuation_seeds'])['opponents'][truth.name]
    assert old['policy_sha256'] == truth.sha256()
    cells = {}
    for cell in flat.CELLS:
        if seed == 1:
            plans = unpack(one[cell]['tables'])
        elif cell == '11':
            plans = unpack(data['continuation_transfer']['plans']['self_ref'])
        else:
            b, r = [(truth, ref)[int(bit)] for bit in cell]
            plans = factorial.build(game, ref, b, r, checks)
        cells[cell] = {}
        for mode in MODES:
            result = contrast(game, truth, plans[mode], infos, actions, owners, seats, checks)
            if seed == 1 or cell == '11':
                expected = one[cell][mode]['closed_loop_chips'] if seed == 1 else old[mode]['values']
                for n, v in zip(BUDGETS, result['values']):
                    assert abs(v-expected[str(n)]) < 1e-10
                    if cell == '11' and seed == 1:
                        assert abs(v-old[mode]['closed_loop_chips'][str(n)]) < 1e-10
            cells[cell][mode] = result
    terms = {}
    for order in ('forward', 'reverse'):
        g = {c: np.subtract(row['aligned'][order], row['reference'][order]) for c, row in cells.items()}
        terms[order] = {k: v.tolist() for k, v in dict(G11=g['11'], matched=g['00'],
                        belief=g['10']-g['00'], response=g['01']-g['00'],
                        interaction=g['11']-g['10']-g['01']+g['00']).items()}
        for key in terms[order]:
            if key != 'G11':
                assert abs(sum(terms[order][key])-factorial.contrasts(cells)[key]) < 1e-9
    return dict(policy_sha256=truth.sha256(), cells=cells, decomposition=factorial.contrasts(cells),
                local=terms, diagnostics=diagnostics(game, ref, truth, infos))


def top(row):
    return [int(i) for i in np.argsort(row, kind='stable')[:10] if row[i] < 0]


def concentration(matrix):
    ranks = [top(row) for row in matrix]
    shared = sorted(set.intersection(*map(set, ranks)))
    jac = [len(set(a) & set(b))/len(set(a) | set(b)) for a, b in combinations(ranks, 2)]
    rows = {}
    for seed, z, row, idx in zip(SEEDS, range(len(matrix)), matrix, ranks):
        loss = np.maximum(-row, 0.)
        other = top(np.delete(matrix, z, axis=0).mean(axis=0))
        rows[seed] = dict(net=float(row.sum()), gross_loss=float(loss.sum()), gross_gain=float(row.clip(0).sum()),
                          top=idx, shares=[float(loss[idx[:k]].sum()/loss.sum()) for k in (1, 5, 10)],
                          other_top=other, held_coverage=float(loss[other].sum()/loss.sum()))
    coverage = median(d['held_coverage'] for d in rows.values())
    return dict(rows=rows, common=shared, jaccard=fmean(jac), pooled_top=top(matrix.mean(axis=0)),
                median_held_coverage=coverage, passes=len(shared) >= 5 and coverage >= .5)


def summarize(rows, owners):
    out = {}
    for order in ('forward', 'reverse'):
        for metric in (*MODES, 'G11', 'interaction'):
            arr = np.array([r['cells']['11'][metric][order] if metric in MODES else r['local'][order][metric]
                            for r in rows.values()])
            sets = np.array([np.bincount(owners, weights=row) for row in arr])
            out[f'{metric}_{order}'] = dict(action=concentration(arr), info=concentration(sets))
    return out


def run():
    data, hashes = archives()
    game = pyspiel.load_game('leduc_poker', {'players': 2, 'suit_isomorphism': True})
    _, actions, bad = gate.enumerate_game_structure(game)
    assert not bad and len(actions) == 288
    infos = sorted(actions)
    pairs = [(i, a) for i, info in enumerate(infos) for a in actions[info]]
    owners = np.array([i for i, a in pairs])
    seats = np.array([int(gate.INFO_RE.match(infos[i]).group(1)) for i in owners])
    cfr = pyspiel.CFRSolver(game)
    for _ in range(1000):
        cfr.evaluate_and_update_policy()
    ref = gate.extract_policy_table('self_ref', actions, cfr.average_policy(), mix_eps=.05)
    assert ref.sha256() == data['continuation_transfer']['opponents']['self_ref']['policy_sha256']
    checks = dict(max_residual=0., max_l1_correction=0.)
    rows = {}
    for seed in SEEDS:
        solver = pyspiel.ExternalSamplingMCCFRSolver(game, seed)
        for _ in range(10000):
            solver.run_iteration()
        name = 'dev_mccfr_1' if seed == 1 else f'mccfr_{seed}'
        opp = gate.extract_policy_table(name, actions, solver.average_policy(), mix_eps=.05)
        rows[seed] = localize(game, ref, opp, seed, data, infos, actions, owners, seats, checks)
        print(seed, rows[seed]['decomposition'], flush=True)
    return dict(status='DEVELOPMENT_ONLY', sealed_opponents_touched=False, python=sys.version.split()[0],
                open_spiel=pyspiel.__version__, numpy=np.__version__, sha256_lf=hashes, checks=checks,
                budgets=BUDGETS, self_ref=ref.sha256(), infos=infos, pairs=pairs, seeds=rows,
                concentration=summarize(rows, owners))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Run without -O')
    result = run()
    data = (json.dumps(result, allow_nan=False, separators=(',', ':'))+'\n').encode()
    if args.write:
        with OUTPUT.open('xb') as f:
            f.write(data)
    else:
        assert OUTPUT.read_bytes() == data, 'results differ'
    print(OUTPUT.name, sha256(data).hexdigest(), result['checks'])
