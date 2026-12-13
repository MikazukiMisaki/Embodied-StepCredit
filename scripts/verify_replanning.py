"""Project scheduled and replanned policies onto terminal paths and check budget baselines."""

import math
from collections import Counter, defaultdict
from fractions import Fraction

import numpy as np
import pyspiel
from scipy.optimize import linprog

from verify_mechanism import load
from verify_search_tables import decode, flat, gate, project, terminals
import dice_continuation as dice
import leduc_continuation_seeds as seeds
import leduc_round_allocation as allocation


def close(observed, expected, tol=1e-10):
    np.testing.assert_allclose(observed, expected, rtol=0, atol=tol)


def terminal_scores(paths, laws, fees, shape):
    """Charge each complete action path at its realized length in each round."""
    mass, chips, costs = [np.zeros(shape) for _ in range(3)]
    for weight, reward, path in paths:
        prob = weight * math.prod(laws[i][a] for i, a in path) / 2
        first = sum('[Round 1]' in i for i, _ in path)
        mass += prob
        chips += prob * reward
        costs += prob * (first*fees[0] + (len(path)-first)*fees[1])
    close(mass, 1.)
    return chips, costs


def scheduled(paths, legal, table, budgets, pairs, randomized=False):
    fees = np.array(pairs).T
    result = {}
    for i, actions in legal.items():
        indices = [budgets.index(n) for n in fees[int('[Round 2]' in i)]]
        if randomized:
            result[i] = {a: np.array([[table[str(budgets[j])][i][str(a)] for j in indices]]) for a in actions}
        else:
            result[i] = {a: table[i][:, indices] == k for k, a in enumerate(actions)}
    shape = next(iter(next(iter(result.values())).values())).shape
    return terminal_scores(paths, result, fees, shape)


def verify_rounds(paths, legal, receipt, tables):
    low, high = receipt['budgets']
    pairs = [(low, low), (low, high), (high, low), (high, high)]
    for name, (table, budgets) in tables.items():
        row = receipt['results'][name]
        chips, costs = scheduled(paths, legal, table, budgets, pairs, name == 'flat')
        close(chips, row['by_replicate_chips'])
        close(costs, row['by_replicate_cost'], 1e-8)
        for j, schedule in enumerate(('LL', 'LH', 'HL', 'HH')):
            entry = row['schedules'][schedule]
            close(chips[:, j].mean(), entry['chips']['mean'])
            close(costs[:, j].mean(), entry['expected_rollouts']['mean'], 1e-8)
            close(costs[:, j].mean(), np.dot(pairs[j], entry['expected_decisions_by_round']), 1e-8)
        ll, lh, hl, hh = chips.T
        for key, effect in {'first_at_low_second': hl-ll, 'first_at_high_second': hh-lh,
                            'second_at_low_first': lh-ll, 'second_at_high_first': hh-hl,
                            'interaction': hh-hl-lh+ll, 'both': hh-ll}.items():
            summary = row['effects'][key]
            close(summary['mean'], effect.mean())
            close(summary['mc_se'], effect.std(ddof=1) / math.sqrt(len(effect)) if len(effect) > 1 else 0.)


def verify_replanning(leaves, ref, receipt):
    p = Fraction(1, 4)
    last = p
    for n in range(1, 32, 2):
        entry, regret, chips = map(Fraction, receipt['two_stage'][str(n)])
        # Couple the majority at n with the same n observations plus two more.
        if entry != last or regret != entry/4 or chips != (1+entry)/2:
            raise ArithmeticError('Exact two-stage recurrence failed')
        m = (n+1)//2
        last -= math.comb(n, m) * (p*(1-p))**m * (1-2*p)
    for row in receipt['scores'].values():
        for seat, paths in enumerate(leaves):
            reach, advantages, _ = project(paths, ref)
            low, high = [{i: {int(a): v for a, v in r.items()} for i, r in row['tables'][n].items()}
                         for n in ('768', '12288')]
            direct = math.fsum(r * (high[i][a]-low[i][a]) * v for i, r in reach.items()
                               for a, v in advantages[i].items())
            actual = 0.
            values = [0., 0.]
            for w, reward, path in paths:
                for j, law in enumerate((low, high)):
                    prob = w * math.prod(law[i][a] for i, a in path)
                    values[j] += prob * reward
                    if j:
                        actual += prob * sum(sum((high[i][b]-low[i][b])*v for b, v in advantages[i].items())
                                             for i, _ in path)
            part = row['by_seat'][seat]
            close([direct, actual-direct, values[1]-values[0]-actual],
                  [part[k] for k in ('reference_gain', 'reach_shift', 'continuation_shift')])
        for n, policy in row['tables'].items():
            laws = {i: {int(a): v for a, v in r.items()} for i, r in policy.items()}
            for probs in laws.values():
                close(sum(probs.values()), 1.)
                if min(probs.values()) < 0:
                    raise ArithmeticError('Negative action probability')
            value, _ = terminal_scores(leaves[0]+leaves[1], laws, (0, 0), ())
            close(value, row['closed_loop_chips'][n])
            risk = 0.
            for paths in leaves:
                reach, adv, _ = project(paths, ref)
                risk += sum(r*laws[i][a]*(max(adv[i].values())-v) for i, r in reach.items()
                            for a, v in adv[i].items()) / (2 * sum(reach.values()))
            close(risk, row['reference_regret'][n])


def check_frontier(row, means, rule):
    close(row['rule'], rule, 1e-8)
    close(list(row['schedules'].values()), means, 1e-8)
    for key, size in (('constant', 5), ('scheduled', 7)):
        result = linprog(-means[:size, 0], A_ub=[means[:size, 1]], b_ub=[rule[1]],
                         A_eq=[np.ones(size)], b_eq=[1.], bounds=(0, 1))
        if not result.success:
            raise ArithmeticError(result.message)
        weights = row[key]['mixture']
        close(sum(weights.values()), 1.)
        if min(weights.values()) < 0 or set(weights)-set(allocation.NAMES[:size]):
            raise ValueError('Invalid budget mixture')
        observed = sum(w * np.array(row['schedules'][s]) for s, w in weights.items())
        close(observed, [-result.fun, row[key]['cost']], 1e-8)
        close(row[key]['delta'], rule[0]+result.fun)
        if observed[1] > rule[1]+1e-8:
            raise ArithmeticError('Cost cap exceeded')


def best_response(paths):
    """Choose one action per information set by backward induction on ego paths."""
    choices = {}
    for depth in reversed(range(max(len(path) for _, _, path in paths))):
        gains = defaultdict(lambda: defaultdict(float))
        for w, reward, path in paths:
            if len(path) > depth and all(choices[i] == a for i, a in path[depth+1:]):
                i, a = path[depth]
                gains[i][a] += w*reward
        choices.update({i: max(row, key=row.get) for i, row in gains.items()})
    return choices, math.fsum(w*r for w, r, path in paths if all(choices[i] == a for i, a in path))


def check_aligned_bound(paths, best, optimum, policy, n, width=26):
    """Recover Q under the aligned continuation without dividing by off-path own probabilities."""
    reach, total, q = Counter(), Counter(), defaultdict(Counter)
    actual = 0.
    for weight, reward, path in paths:
        if all(best[i] == a for i, a in path):
            for i, _ in path:
                reach[i] += weight
        suffix = weight
        for i, a in reversed(path):
            q[i][a] += reward*suffix
            total[i, a] += suffix
            suffix *= policy[i][a]
        actual += reward*suffix
    difference = bound = 0.
    for i in q:
        visits = reach[i]
        row = {a: value / total[i, a] for a, value in q[i].items()}
        mean = sum(policy[i][a]*v for a, v in row.items())
        k = len(row)
        limit = width * math.sqrt(math.log(k)/(2*(n//k)))
        if max(row.values())-mean > limit+1e-9:
            raise ArithmeticError('Local sampling bound failed')
        difference += visits * (row[best[i]]-mean)
        bound += visits * limit
    close(optimum-actual, difference)
    if difference > bound+1e-9:
        raise ArithmeticError('Whole-hand bound failed')


def verify_transfer(game, lib, dev, legal):
    transfer = load('continuation_transfer')
    crossed = load('continuation_cells')
    sensitivity = load('continuation_seeds')
    for opponent in seeds.policies(game, legal):
        row = sensitivity['opponents'][opponent.name]
        if row['policy_sha256'] != opponent.sha256():
            raise ValueError('MCCFR policy changed')
        paths = [leaf for seat in (0, 1) for leaf in terminals(game, seat, opponent)]
        for mode, plans in transfer['plans']['self_ref'].items():
            for n, policy in plans.items():
                laws = {i: {int(a): p for a, p in probs.items()} for i, probs in policy.items()}
                value, _ = terminal_scores(paths, laws, (0, 0), ())
                close(value, row[mode]['values'][n])
    for name, opponent in (dev | lib).items():
        row = transfer['opponents'][name]
        if row['policy_sha256'] != opponent.sha256():
            raise ValueError('Opponent changed')
        leaves = [list(terminals(game, s, opponent)) for s in (0, 1)]
        best = [best_response(paths) for paths in leaves]
        close(row['best_response'], sum(value for _, value in best)/2)
        projected = [project(paths, lib['self_ref']) for paths in leaves]
        experiments = [(row, transfer['plans'][row['model']], name == row['model'])]
        if name in crossed['opponents']:
            cells = crossed['opponents'][name]['cells']
            experiments.extend((cells[c], cells[c]['tables'], c == '00') for c in flat.CELLS)
        for scores, tables, matched in experiments:
            for mode, plans in tables.items():
                for n, policy in plans.items():
                    laws = {i: {int(a): p for a, p in probs.items()} for i, probs in policy.items()}
                    value, _ = terminal_scores(leaves[0]+leaves[1], laws, (0, 0), ())
                    close(scores[mode]['closed_loop_chips'][n], value)
                    if value > row['best_response'] + 1e-9:
                        raise ArithmeticError('Best response violated')
                    if mode == 'aligned' and matched:
                        for paths, (choices, optimum) in zip(leaves, best):
                            check_aligned_bound(paths, choices, optimum, laws, int(n))
                    risk = sum(sum(r*laws[i][a]*(max(adv[i].values())-v) for i, r in reach.items()
                                   for a, v in adv[i].items()) / (2*sum(reach.values())) for reach, adv, _ in projected)
                    close(scores[mode]['reference_regret'][n], risk)


def verify_dice():
    saved = load('dice_continuation')
    game = pyspiel.load_game(saved['game'])
    _, legal, violations = gate.enumerate_game_structure(game)
    if violations or len(legal) != 192:
        raise ValueError('Changed dice game')
    for name, opponent in dice.library(game, legal).items():
        leaves = [list(terminals(game, s, opponent)) for s in (0, 1)]
        best = [best_response(paths) for paths in leaves]
        row = saved['opponents'][name]
        close(row['best_response'], sum(value for _, value in best)/2)
        for mode in ('reference', 'aligned'):
            for n, policy in row[mode]['tables'].items():
                laws = {i: {int(a): p for a, p in probs.items()} for i, probs in policy.items()}
                value, _ = terminal_scores(leaves[0]+leaves[1], laws, (0, 0), ())
                close(value, row[mode]['values'][n])
                if mode == 'aligned':
                    for paths, (choices, optimum) in zip(leaves, best):
                        check_aligned_bound(paths, choices, optimum, laws, int(n), width=2)


def main():
    search = load('search_extension')
    rounds = load('round_budgets')
    trial = load('round_allocation')
    matched = load('replanning')
    game = pyspiel.load_game('leduc_poker', {'players': 2, 'suit_isomorphism': True})
    _, legal, violations = gate.enumerate_game_structure(game)
    if violations or len(legal) != 288:
        raise ValueError('Unexpected game')
    lib, dev = flat.pilot_policies(game, legal)
    verify_transfer(game, lib, dev, legal)
    verify_dice()
    cases = allocation.opponents(legal, lib, dev)
    if trial['order'] != list(allocation.NAMES) or trial['budgets'] != list(allocation.GRID):
        raise ValueError('Unexpected schedules')
    tables = {alg: (decode(search['results'][alg]['11'], sorted(legal), (512, 8)), search['budgets'])
              for alg in ('root', 'tree')}
    tables['flat'] = matched['scores']['reference']['tables'], matched['budgets']
    table = decode(trial['worker'], sorted(legal), (512, 5))
    pairs = [(n, n) for n in trial['budgets']] + [(768, 12288), (12288, 768)]
    summaries = {}
    for name, opponent in cases.items():
        leaves = [list(terminals(game, s, opponent)) for s in (0, 1)]
        paths = leaves[0]+leaves[1]
        if name == 'uniform':
            verify_replanning(leaves, lib['self_ref'], matched)
        if name in rounds['opponents']:
            verify_rounds(paths, legal, {'budgets': rounds['budgets'], 'results': rounds['opponents'][name]}, tables)
        row = trial['opponents'][name]
        if opponent.sha256() != row['policy_sha256'] or len(row['history']) != 128:
            raise ValueError('Changed policies or batches')
        history, _ = allocation.histories(game, name, lib['self_ref'], opponent)
        close(history, row['history'])
        count = 0
        for _, residual, variance, z in history:
            close(z, residual/math.sqrt(variance) if variance else 0.)
            count += z > 2.
        close(count/128, row['fraction_HL'])
        values = np.stack(scheduled(paths, legal, table, trial['budgets'], pairs), axis=-1)
        close(values, row['by_replicate'], 1e-8)
        means = values.mean(axis=0)
        rule = (count * means[6] + (128-count) * means[4])/128
        check_frontier(row, means, rule)
        summaries[name] = means, rule
    replay = allocation.panels(trial['opponents'])
    for key, panel in trial['panels'].items():
        means, rules = zip(*(summaries[n] for n in panel['members']))
        check_frontier(panel, np.mean(means, axis=0), np.mean(rules, axis=0))
        for comparator in ('constant', 'scheduled', 'HH'):
            close(panel[comparator]['percentile_95'], replay[key][comparator]['percentile_95'])
    print('Verified schedules, histories, LP baselines, resampling, decomposition, four cells, bounds and best responses in both games')


if __name__ == '__main__':
    main()
