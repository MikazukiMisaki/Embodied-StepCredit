"""Visible-history shrinkage and candidate-constrained budget selection in rank Leduc."""
from collections import defaultdict
from dataclasses import replace
from math import prod

import numpy as np

import leduc_cpu_gate as gate
import leduc_shrinkage_em_nanami as visible


LOW, HIGH = 768, 12288
GRID = (LOW, 1536, 3072, 6144, HIGH)
EPS = 1e-10


def path_weights(p, steps):
    # The last column supplies probability one for padding and the empty path.
    return np.prod(np.append(p, 1.)[steps], axis=-1)


class Tree:
    """Compile chance and sequences once. Flatten actions in information-string order."""

    def __init__(self, game, legal, ref):
        self.infos = sorted(legal)
        self.pairs = [(i, a) for i in self.infos for a in legal[i]]
        self.index = {pair: k for k, pair in enumerate(self.pairs)}
        index = {i: j for j, i in enumerate(self.infos)}
        self.owner = np.array([index[i] for i, _ in self.pairs])
        self.starts = np.flatnonzero(np.r_[True, np.diff(self.owner) != 0])
        self.second = np.array(['[Round 2]' in i for i in self.infos])
        self.seat = np.array([int(gate.INFO_RE.match(i).group(1)) for i in self.infos])
        self.private = np.array([int(gate.INFO_RE.match(i).group(2)) for i in self.infos])
        self.ref = self.vector(ref)
        contexts = {visible.public_context_key(i) for i in self.infos}
        self.context = {key: k for k, key in enumerate(sorted(contexts))}
        self.group = np.array([self.context[visible.public_context_key(i)] for i in self.infos])
        assert len(self.infos) == 288 and len(self.pairs) == 672 and len(contexts) == 96
        parents = {}
        nodes, leaves, suffixes = [], [], []

        def walk(state, seat, chance, own, other):
            if state.is_terminal():
                reward = int(state.returns()[seat])
                for j, k in enumerate(own):
                    suffixes.append((len(leaves), k, prod(self.ref[a] for a in own[j+1:])))
                leaves.append((chance/2, other, own[-1] if own else -1, reward))
                return
            if state.is_chance_node():
                for a, p in state.chance_outcomes():
                    walk(state.child(a), seat, chance*p, own, other)
                return
            i = state.information_state_string()
            ego = state.current_player() == seat
            if ego:
                assert parents.setdefault(index[i], own) == own
                nodes.append((chance/2, other, index[i], state.history()[1-seat]))
            for a in legal[i]:
                step = (self.index[i, a],)
                walk(state.child(a), seat, chance, own+step if ego else own, other if ego else other+step)

        for seat in (0, 1):
            walk(game.new_initial_state(), seat, 1., (), ())

        def padded(paths):
            assert max(map(len, paths)) <= 4
            return np.array([x+(-1,)*(4-len(x)) for x in paths])

        self.parents = padded([parents[i] for i in range(288)])
        depths = (self.parents >= 0).sum(axis=1)
        assert depths.max() == 3
        self.levels = [(np.flatnonzero(depths == j), self.parents[depths == j, j-1]) for j in (3, 2, 1)]
        mass, seq, node, hidden = zip(*nodes)
        self.mass, self.seq = np.array(mass), padded(seq)
        self.node, self.hidden = np.array(node), np.array(hidden)
        mass, opp, last, rewards = zip(*leaves)
        self.leaf_mass, self.opp, self.last, self.rewards = np.array(mass), padded(opp), np.array(last), np.array(rewards)
        assert min(last) >= 0 and max(abs(self.rewards)) <= 13
        self.leaf, self.step, self.suffix = map(np.array, zip(*suffixes))
        self.bins = self.step*27 + self.rewards[self.leaf]+13
        support = self.distributions(self.ref) > 0
        groups = defaultdict(list)
        for j, i in enumerate(self.infos):
            keys = [self.index[i, a] for a in legal[i]]
            groups[tuple(tuple(np.flatnonzero(support[k])-13) for k in keys)].append(keys)
        self.groups = [(support, np.array(keys)) for support, keys in groups.items()]

    def vector(self, policy):
        return np.array([policy.table[i][a] for i, a in self.pairs])

    def distributions(self, model):
        weights = self.leaf_mass*path_weights(model, self.opp)
        joint = np.bincount(self.bins, weights[self.leaf]*self.suffix, minlength=672*27).reshape(672, 27)
        return joint / joint.sum(axis=1, keepdims=True)

    def plans(self, model, budgets, checks):
        pmfs = self.distributions(model)
        plans = {n: np.zeros(672) for n in budgets}
        for support, keys in self.groups:
            for budget, plan in plans.items():
                plan[keys] = recommendations(pmfs, keys, support, budget//len(support), checks)
        return plans


def recommendations(pmfs, keys, support, draws, checks):
    """Cyclic lattice convolution in a central window. See adaptive-budget-run.md."""
    laws = []
    for col, outcomes in enumerate(support):
        x = np.asarray(outcomes)
        if len(x) == 1:
            laws.append((np.full((len(keys), 1), draws*x[0]), np.ones((len(keys), 1))))
            continue
        stride = int(np.gcd.reduce(np.diff(x)))
        lattice = (x-x[0])//stride
        p = pmfs[keys[:, col]][:, x+13]
        radius = int(np.ceil(4.5*lattice[-1]*np.sqrt(draws)))
        width = min(int(draws*lattice[-1]+1), 2*radius+1)
        period = 1 << (width-1).bit_length()
        base = np.zeros((len(keys), period))
        base[:, lattice] = p
        spectrum = np.fft.rfft(base)
        power = draws
        while power % 2 == 0:
            np.square(spectrum, out=spectrum)
            power //= 2
        if power != 1:
            spectrum **= power
        raw = np.fft.irfft(spectrum, n=period)
        mean = (p*lattice).sum(axis=1)*draws
        start = np.clip(np.floor(mean).astype(int)-radius, 0, draws*lattice[-1]+1-width)
        grid = start[:, None]+np.arange(width)
        mass = np.take_along_axis(raw, grid % period, axis=1).clip(min=0)
        total = mass.sum(axis=1, keepdims=True)
        correction = (abs(raw).sum(axis=1)-total[:, 0]+abs(1-total[:, 0])).max()
        if not 0-1e-12 <= correction < 1e-8:
            raise ArithmeticError('Convolution mass drift')
        checks['fft_l1'] = max(checks['fft_l1'], float(correction))
        laws.append((grid*stride+draws*x[0], mass/total))
    result = np.zeros_like(keys, dtype=float)
    for i, (grid, mass) in enumerate(laws):
        win, tie = 1., 1.
        for j, (rival, probs) in enumerate(laws):
            if i == j:
                continue
            if rival.shape[1] == 1:
                below, equal = grid > rival, grid == rival
            else:
                stride = rival[0, 1]-rival[0, 0]
                count = ((grid-rival[:, :1]+stride-1)//stride).clip(0, rival.shape[1])
                below = np.take_along_axis(np.pad(probs.cumsum(axis=1), ((0, 0), (1, 0))), count, axis=1)
                at = count.clip(max=rival.shape[1]-1)
                equal = np.take_along_axis(probs, at, axis=1)*(grid == rival[:, :1]+at*stride)
            win = win*(below+.5*equal)
            tie = tie*equal
        result[:, i] = (mass*(win+tie/12 if len(laws) == 3 else win)).sum(axis=1)
    total = result.sum(axis=1, keepdims=True)
    if not np.allclose(total, 1., atol=1e-10, rtol=0) or result.min() < 0:
        raise ArithmeticError('Invalid recommendation distribution')
    return result/total


class History:
    """Only the observed hand enters the likelihood and EM update."""

    def __init__(self, game, tree, hands, masked=False):
        self.rows = np.zeros((96, 3))
        steps, deals, owner = [], [], []
        for j, hand in enumerate(hands):
            if masked:
                hand = replace(hand, showdown=False, opp_card_if_showdown=None)
            branches = visible.preextract_visible_game_branches(game, hand)
            for info, _, _ in branches[0][1]:
                self.rows[tree.context[visible.public_context_key(info)], hand.self_card] += 1
            for chance, path in branches:
                steps.append([tree.index[i, a] for i, _, a in path]+[-1]*(4-len(path)))
                deals.append(chance)
                owner.append(j)
        self.steps = np.array(steps)
        self.deals = np.array(deals)
        self.owner = np.array(owner)

    def expectation(self, p):
        joint = self.deals*path_weights(p, self.steps)
        totals = np.bincount(self.owner, joint)
        assert totals.min() > 0
        return np.log(totals).sum(), joint/totals[self.owner]

    def fit(self, tree, prior, fixed=False):
        # At opponent nodes the logger's card is hidden from that actor. To
        # stratify on the logger's card, transpose the two private rank axes.
        joint = np.bincount(tree.node*3+tree.hidden, tree.mass*path_weights(prior, tree.parents[tree.node]),
                            minlength=864).reshape(288, 3)
        groups = np.zeros((96, 3, 3))
        groups[tree.group, :, tree.private] = joint
        design = groups/groups.sum(axis=2, keepdims=True)
        strength = np.linalg.svdvals(np.sqrt(self.rows[:, :, None])*design)[:, -1]**2
        strength[self.rows.min(axis=1) == 0] = 0.
        kappa = np.full(96, 20.) if fixed else 2+18/(1+strength)
        pseudo = prior*kappa[tree.group[tree.owner]]
        cur = prior
        objectives, steps = [], []
        for iteration in range(4):
            ll, weights = self.expectation(cur)
            objectives.append(float(ll+(pseudo*np.log(cur)).sum()))
            if iteration == 3:
                break
            counts = np.bincount((self.steps+1).ravel(), weights.repeat(4), minlength=673)[1:]+pseudo
            nxt = counts/np.add.reduceat(counts, tree.starts)[tree.owner]
            steps.append(float(abs(nxt-cur).max()))
            cur = nxt
        assert min(np.diff(objectives)) >= -1e-9 and cur.min() > 0
        return cur, dict(objective=objectives, max_update=steps, covered=int((strength > 0).sum()),
                         kappa_min=float(kappa.min()), kappa_mean=float(kappa.mean()))


def estimate(game, tree, hands, library, masked=False, fixed=False):
    folds = [History(game, tree, [h for j, h in enumerate(hands) if j//2 % 2 == f], masked) for f in (0, 1)]
    ll = np.array([[fold.expectation(p)[0] for p in library.values()] for fold in folds])
    names = list(library)
    candidates, stats = [], []
    for j in (0, 1):
        name = names[ll[1-j].argmax()]
        prior = library[name]
        fit, log = folds[j].fit(tree, prior, fixed)
        candidates.extend((fit, prior))
        stats.append(dict(prior=name, **log))
    candidates.append((candidates[0]+candidates[2])/2)
    return candidates, dict(folds=stats, map=names[ll.sum(axis=0).argmax()])


class Evaluator:
    """Counterfactual sums for each action, before multiplication by own prefix."""

    def __init__(self, tree, models):
        self.tree = tree
        self.flow = np.array([np.bincount(tree.node, tree.mass*path_weights(m, tree.seq)) for m in models])
        self.pay = np.array([np.bincount(tree.last, tree.leaf_mass*tree.rewards*path_weights(m, tree.opp),
                                        minlength=672) for m in models])
        assert self.flow.min() > 0
        self.roots = tree.parents[:, 0] == -1
        self.link = []
        for children, parent in tree.levels:
            # Last action sequences partition future own visits by their parent.
            edges = np.flatnonzero(np.isin(tree.owner, children))
            parents, inv = np.unique(parent, return_inverse=True)
            self.link.append((children, edges, parents, inv, np.repeat(inv, np.bincount(tree.owner)[children])))

    def propagate(self, policy, budgets):
        tree = self.tree
        reach = self.flow*path_weights(policy, tree.parents)
        # Exclude the current decision's cost from each future-cost row.
        q = self.pay.copy()
        cost = np.zeros_like(q)
        totals = self.flow*budgets
        for children, edges, parents, mapping, inv in self.link:
            prob = policy[edges]
            for j in range(len(q)):
                q[j, parents] += np.bincount(inv, q[j, edges]*prob)
                cost[j, parents] += np.bincount(inv, cost[j, edges]*prob)
                cost[j, parents] += np.bincount(mapping, totals[j, children])
        values = np.add.reduceat(q*policy, tree.starts, axis=1)[:, self.roots].sum(axis=1)
        return values, (reach*budgets).sum(axis=1), reach, q, cost

    def select(self, plans, checks, frozen=False):
        tree = self.tree
        low, high = plans[LOW], plans[HIGH]
        delta = high-low
        policy = low.copy()
        budgets = np.full(288, LOW)
        choices = []
        score = expected = None
        while True:
            values, costs, reach, q, future = self.propagate(policy, budgets)
            if expected is not None:
                err = max(abs(values-expected[0]).max(), abs(costs-expected[1]).max()/HIGH)
                assert err < 1e-10 and max(costs) <= HIGH+1e-7
                checks['max_swap_error'] = max(checks['max_swap_error'], float(err))
            else:
                initial = values
            own = path_weights(policy, tree.parents)
            gain = own*np.add.reduceat(q*delta, tree.starts, axis=1)
            change = (HIGH-LOW)*reach+own*np.add.reduceat(future*delta, tree.starts, axis=1)
            if not frozen or score is None:
                minimum = gain.min(axis=0)
                maximum = reach.max(axis=0)
                score = np.divide(minimum, maximum, out=np.zeros_like(maximum), where=maximum > 0)
            feasible = (budgets == LOW) & (score > EPS) & ((costs[:, None]+change) <= HIGH).all(axis=0)
            if not feasible.any():
                break
            i = min(np.flatnonzero(feasible), key=lambda j: (-score[j], -minimum[j], j))
            expected = (values+gain[:, i], costs+change[:, i])
            budgets[i] = HIGH
            rows = slice(tree.starts[i], tree.starts[i+1] if i+1 < 288 else None)
            policy[rows] = high[rows]
            choices.append(int(i))
        if not frozen:
            assert np.all(values >= initial-1e-10)
        return policy, budgets, dict(order=choices, predicted_cost=costs.tolist(),
                                     predicted_gain=(values-initial).tolist())


class Scorer:
    """Only the evaluation step receives the true opponent."""

    def __init__(self, tree, truth):
        self.tree = tree
        self.eval = Evaluator(tree, [truth])
        _, _, visits, q, _ = self.eval.propagate(tree.ref, np.zeros(288))
        values = q[0]/self.eval.flow[0, tree.owner]
        gaps = np.maximum.reduceat(values, tree.starts)[tree.owner]-values
        reach = visits[0]
        self.regret = gaps*(.5*reach/np.bincount(tree.seat, reach)[tree.seat])[tree.owner]

    def score(self, policy, budgets):
        values, costs, reach, _, _ = self.eval.propagate(policy, budgets)
        assert costs[0] <= 4*HIGH+1e-8
        return [float(values[0]), float(costs[0]), float(self.regret @ policy), float(reach.sum())]
