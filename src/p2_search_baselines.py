"""CPU search, visible-history fits and two-seat restricted responses for P2.

All policies are full behavioral tables in CompiledTree order. The response
solvers and the independent deployment bounds use the entire extensive form.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import math
import time
from typing import Iterable, Mapping, Protocol, Sequence

import numpy as np

from src.p2_opponents import check_policy, layout_sha256, table_sha256
from src.p2_stage1_engine import CompiledTree, domain_seed


class VisibleHand(Protocol):
    """The observable subset of Stage 1 VisibleHandRecord used for fitting."""

    obs_seat: int
    compat_log_priors: tuple[float, ...]
    compat_steps: tuple[tuple[tuple[int, int], ...], ...]


@dataclass
class ModelFit:
    method: str
    policy: np.ndarray
    candidates: dict[str, np.ndarray]
    # These are opponent models. Even the half-blueprint heuristic has no RNR guarantee.
    is_rnr: bool = False
    safety_certificate: None = None


class _MarginalData:
    """One hidden type per hand, shared across all of its opponent actions."""

    def __init__(self, tree: CompiledTree, records: Sequence[VisibleHand]):
        starts, prior, branches, steps = [], [], [], []
        for hand in records:
            if hand.obs_seat not in (0, 1) or not hand.compat_steps or len(hand.compat_steps) != len(hand.compat_log_priors):
                raise ValueError("Invalid visible hand")
            starts.append(len(prior))
            for lp, path in zip(hand.compat_log_priors, hand.compat_steps):
                for i, a in path:
                    if (i < 0 or a < 0 or not tree.legal_masks[i, a]
                            or tree.info_keys[i][0] == hand.obs_seat):
                        raise ValueError("Invalid opponent step")
                    branches.append(len(prior))
                    steps.append(i * tree.num_actions + a)
                prior.append(lp)
        if not starts:
            raise ValueError("Empty history")
        self.starts = np.asarray(starts)
        self.prior = np.asarray(prior, dtype=float)
        if not np.allclose(np.logaddexp.reduceat(self.prior, self.starts), 0, atol=1e-10):
            raise ValueError("Unnormalized chance priors")
        self.steps = np.asarray(steps, dtype=np.intp)
        self.branches = np.asarray(branches, dtype=np.intp)

    def likelihood(self, policy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        with np.errstate(divide="ignore"):
            ll = np.log(policy.ravel()[self.steps])
        joint = self.prior + np.bincount(self.branches, weights=ll, minlength=len(self.prior))
        return joint, np.logaddexp.reduceat(joint, self.starts)


def discrete_map(tree: CompiledTree, records: Sequence[VisibleHand], library: Mapping[str, np.ndarray],
                 prior: Mapping[str, float] | None = None) -> ModelFit:
    """Global MAP over a caller-supplied independent library, uniform prior by default."""
    data = _MarginalData(tree, records)
    scores = {}
    for name, candidate in library.items():
        check_policy(tree, candidate)
        mass = 1.0 if prior is None else prior[name]
        if mass < 0 or not math.isfinite(mass):
            raise ValueError("Invalid prior mass")
        if mass > 0:
            scores[name] = math.log(mass) + float(data.likelihood(candidate)[1].sum())
    if not scores or not math.isfinite(max(scores.values())):
        raise ValueError("No candidate explains the history")
    name = max(scores, key=scores.get)
    policy = library[name].copy()
    return ModelFit("discrete_map", policy, {name: policy})


def dirichlet_em(tree: CompiledTree, records: Sequence[VisibleHand]) -> np.ndarray:
    """v5.1 single fit: three EM steps, Dirichlet MAP alpha_a = 1 + 2/k."""
    data = _MarginalData(tree, records)
    uniform = tree.legal_masks / tree.legal_masks.sum(axis=1, keepdims=True)
    policy = uniform
    sizes = np.diff(np.append(data.starts, len(data.prior)))
    for _ in range(3):
        joint, marginal = data.likelihood(policy)
        posterior = np.exp(joint - np.repeat(marginal, sizes))
        counts = np.bincount(data.steps, weights=posterior[data.branches], minlength=policy.size)
        updated = counts.reshape(policy.shape) + 2.0 * uniform
        policy = updated / updated.sum(axis=1, keepdims=True)
    return policy


def fit_dirichlet_em(tree: CompiledTree, records: Sequence[VisibleHand]) -> ModelFit:
    """Two alternating folds per observer seat, their bootstraps and the planning mean."""
    by_seat = [[r for r in records if r.obs_seat == s] for s in (0, 1)]
    if min(map(len, by_seat)) < 2 or sum(map(len, by_seat)) != len(records):
        raise ValueError("Need at least two hands from each observer seat")
    digest = sha256()
    for r in records:
        digest.update(repr((r.obs_seat, r.compat_log_priors, r.compat_steps)).encode())
    candidates = {}
    for f in (0, 1):
        rng = np.random.default_rng(domain_seed("dev", tree.game_key, digest.hexdigest(), f, "em_bootstrap"))
        fold = [seat[f::2] for seat in by_seat]
        sample = [seat[j] for seat in fold for j in rng.integers(len(seat), size=len(seat))]
        candidates[f"fold_{f}"] = dirichlet_em(tree, fold[0] + fold[1])
        candidates[f"bootstrap_{f}"] = dirichlet_em(tree, sample)
    mean = (candidates["fold_0"] + candidates["fold_1"]) / 2
    candidates["mean"] = mean
    return ModelFit("dirichlet_em", mean, candidates)


def half_blueprint(tree: CompiledTree, fit: ModelFit, blueprint: np.ndarray) -> ModelFit:
    """Shrink every fitted row halfway towards the supplied reference blueprint."""
    check_policy(tree, blueprint)
    candidates = {k: (v + blueprint) / 2 for k, v in fit.candidates.items()}
    return ModelFit("half_blueprint", (fit.policy + blueprint) / 2, candidates)


class _SequenceForm:
    """Index legal action sequences and the previous sequence of each player at every history.

    Perfect recall gives one parent sequence per information set. A terminal
    payoff times chance reach connects just two sequence indices. This avoids a
    dense payoff matrix and permits one maximization per information set.
    """

    def __init__(self, tree: CompiledTree):
        self.tree = tree
        mask = tree.legal_masks
        self.row, self.action = np.nonzero(mask)
        self.seat = np.array([s for s, _ in tree.info_keys])
        widths = mask.sum(axis=1)
        self.starts = np.cumsum(widths) - widths
        self.uniform = 1.0 / widths[self.row]
        empty = len(self.row)
        sequence = np.full(mask.shape, -1, dtype=np.int32)
        sequence[mask] = np.arange(empty)
        self.last = np.full((2, len(tree.hist_player)), empty, dtype=np.int32)
        self.chance = np.ones(len(tree.hist_player))
        self.parent = np.full(len(mask), -1, dtype=np.int32)
        self.levels = []
        frontier = np.array([0])
        while frontier.size:
            chance = frontier[tree.hist_is_chance[frontier]]
            p, a = np.nonzero(tree.hist_chance_to_child[chance] >= 0)
            src = chance[p]
            dealt = tree.hist_chance_to_child[src, a]
            self.last[:, dealt] = self.last[:, src]
            self.chance[dealt] = self.chance[src] * tree.hist_chance_prob[src, a]

            nodes = frontier[tree.hist_player[frontier] >= 0]
            infos = tree.hist_info_idx[nodes]
            previous = self.last[tree.hist_player[nodes], nodes]
            if nodes.size:
                if np.any(self.parent[infos] >= 0):
                    raise ValueError("P2 information set at multiple depths")
                self.parent[infos] = previous
                if not np.array_equal(self.parent[infos], previous):
                    raise ValueError("Perfect recall violated")
                rows = np.unique(infos)
                ids = sequence[rows][mask[rows]]
                starts = np.flatnonzero(np.r_[True, np.diff(self.row[ids]) != 0])
                self.levels.append((rows, ids, starts))
            p, a = np.nonzero(tree.hist_action_to_child[nodes] >= 0)
            src = nodes[p]
            children = tree.hist_action_to_child[src, a]
            self.last[:, children] = self.last[:, src]
            self.last[tree.hist_player[src], children] = sequence[infos[p], a]
            self.chance[children] = self.chance[src]
            frontier = np.concatenate((dealt, children))
        if np.any(self.parent < 0):
            raise ValueError("Incomplete game tree")
        leaves = tree.hist_is_terminal
        self.end = self.last[:, leaves]
        self.payoff = self.chance[leaves] * tree.hist_returns0[leaves]

    def pack(self, table: np.ndarray) -> np.ndarray:
        check_policy(self.tree, table)
        return table[self.row, self.action].astype(float)

    def normalize(self, scores: np.ndarray) -> np.ndarray:
        sums = np.add.reduceat(scores, self.starts)[self.row]
        return np.divide(scores, sums, out=self.uniform.copy(), where=sums > 0)

    def realize(self, policy: np.ndarray) -> np.ndarray:
        plan = np.append(policy, 1.0)  # last entry is the empty sequence
        for _, ids, _ in self.levels:
            plan[ids] *= plan[self.parent[self.row[ids]]]
        return plan

    def gradient(self, seat: int, other_plan: np.ndarray) -> np.ndarray:
        weights = self.payoff * other_plan[self.end[1 - seat]]
        return np.bincount(self.end[seat], weights=weights if seat == 0 else -weights,
                           minlength=len(self.row) + 1)

    def back_up(self, values: np.ndarray, policy: np.ndarray | None = None,
                restriction: tuple[np.ndarray, np.ndarray] | None = None) -> float:
        """In place, sum continuation values to parents. With no policy use a best response."""
        for rows, ids, starts in reversed(self.levels):
            q = values[ids]
            if policy is not None:
                v = np.add.reduceat(policy[ids] * q, starts)
            else:
                v = np.maximum.reduceat(q, starts)
                if restriction is not None:
                    weight, fit = restriction
                    forced = np.add.reduceat(fit[ids] * q, starts)
                    v += weight[rows] * (forced - v)
            np.add.at(values, self.parent[rows], v)
        return float(values[-1])


def exact_best_response_value(tree: CompiledTree, policy: np.ndarray, responder: int) -> float:
    """Maximum payoff to `responder` against the other seat of a complete policy."""
    if responder not in (0, 1):
        raise ValueError("Invalid responder")
    form = _SequenceForm(tree)
    return form.back_up(form.gradient(responder, form.realize(form.pack(policy))))


def _bounds(form: _SequenceForm, policy: np.ndarray) -> dict:
    plan = form.realize(form.pack(policy))
    g0 = form.gradient(0, plan)
    self_ev = float(np.sum(g0 * plan))
    br = [form.back_up(g0), form.back_up(form.gradient(1, plan))]
    worst = [-br[1], -br[0]]
    return dict(game=form.tree.game_key, policy_sha256=table_sha256(policy), layout_sha256=layout_sha256(form.tree),
                best_response_values=br, worst_case_by_deployed_seat=worst, worst_case_equal_seat=sum(worst) / 2,
                best_response_loss=[self_ev - worst[0], -self_ev - worst[1]], exploitability=sum(br) / 2)


def security_certificate(tree: CompiledTree, policy: np.ndarray) -> dict:
    """Unrestricted full-tree bounds for the specific deployed table, in native payoff units."""
    return _bounds(_SequenceForm(tree), policy)


@dataclass
class RestrictedResponse:
    method: str
    policy: np.ndarray
    iterations: int
    root_probability: float
    row_weights: np.ndarray
    detection_rate: float | None
    observed_rows: int
    # [lower, upper] in the restricted game, separately for each deploying seat.
    saddle_intervals: np.ndarray
    solver_residual: float
    safety_certificate: dict


def _solve_seat(form: _SequenceForm, hero: int, fit: np.ndarray, root_p: float,
                row_weights: np.ndarray, iterations: int) -> tuple[np.ndarray, tuple[float, float]]:
    """Simultaneous CFR+ and linear averaging in realization space.

    RNR has a single hidden root coin. The adversary knows the branch,
    the hero shares one strategy. The fixed branch is integrated out. For
    behavioral CS restrictions the free player instead chooses a distribution
    from w*fit + (1-w)*simplex independently at each information set.
    """
    other = 1 - hero
    fixed = form.realize(fit)
    weights = row_weights * (form.seat == other)
    w = weights[form.row]
    regret = np.zeros_like(fit)
    average = np.zeros_like(fixed)
    for t in range(1, iterations + 1):
        free = form.normalize(regret)
        played = w * fit + (1 - w) * free
        plan = form.realize(played)
        average += t * plan
        # Each nonempty sequence belongs to exactly one seat. Gradients
        # therefore share storage, with a common unused empty-sequence entry.
        q = form.gradient(hero, root_p * fixed + (1 - root_p) * plan)
        q += (1 - root_p) * form.gradient(other, plan)
        form.back_up(q, policy=played)
        base = np.add.reduceat(free * q[:-1], form.starts)
        regret = np.maximum(0, regret + (1 - w) * (q[:-1] - base[form.row]))

    average /= average[-1]
    # The saddle gap uses best responses on BOTH sides of the restricted
    # game. No iteration-difference proxy enters the security certificate.
    upper = form.back_up(form.gradient(hero, root_p * fixed + (1 - root_p) * average))
    vs_fixed = float(np.sum(average * form.gradient(hero, fixed)))
    free_br = form.back_up(form.gradient(other, average), restriction=(weights, fit))
    lower = root_p * vs_fixed - (1 - root_p) * free_br
    if lower > upper + 1e-10:
        raise ArithmeticError("Inverted restricted game bounds")
    return form.normalize(average[:-1]), (lower, upper)


def _solve(tree: CompiledTree, frozen_fit: np.ndarray, iterations: int, *,
           detected: np.ndarray | None = None, observed_rows: int = 0) -> RestrictedResponse:
    if iterations < 1:
        raise ValueError("Need at least one solver iteration")
    form = _SequenceForm(tree)
    fit = form.pack(frozen_fit)
    if detected is None:
        method, p, rate = "rnr", 0.5, None
        weights = np.zeros(len(tree.info_keys))
    else:
        method, p = "cs_rnr_style", 0.0
        weights = 0.5 * detected
        rate = float(detected.sum()) / observed_rows if observed_rows else 0.0
    policy = np.zeros_like(tree.legal_masks, dtype=float)
    intervals = np.empty((2, 2))
    for seat in (0, 1):
        plan, intervals[seat] = _solve_seat(form, seat, fit, p, weights, iterations)
        own = form.seat[form.row] == seat
        policy[form.row[own], form.action[own]] = plan[own]
    policy.setflags(write=False)
    gap = max(0.0, float((intervals[:, 1] - intervals[:, 0]).max()))
    return RestrictedResponse(method, policy, iterations, p, weights, rate, observed_rows,
                              intervals, gap, _bounds(form, policy))


def solve_rnr(tree: CompiledTree, frozen_fit: np.ndarray, iterations: int = 100) -> RestrictedResponse:
    """Extensive-form RNR with a 50% root restriction to the frozen opponent fit."""
    return _solve(tree, frozen_fit, iterations)


def _observed_actions(observations: Iterable[tuple[int, int] | VisibleHand]):
    """Flag whether a visible action can be attributed to the row with certainty."""
    for item in observations:
        if isinstance(item, tuple):
            i, a = item
            yield i, a, True
            continue
        paths = item.compat_steps
        if not paths:
            raise ValueError("No compatible hidden type")
        # In the P2 games each possible private type gives disjoint opponent
        # rows, visited at most once per hand by perfect recall.
        for path in paths:
            for i, a in path:
                yield i, a, len(paths) == 1


def solve_cs_rnr(tree: CompiledTree, frozen_fit: np.ndarray, blueprint: np.ndarray,
                 observations: Iterable[tuple[int, int] | VisibleHand], iterations: int = 100,
                 alpha: float = 0.05) -> RestrictedResponse:
    """Behavioral CS-RNR style. Test deviations from a pre-specified blueprint.

    Supply every visible hand in order, or uncensored (row, action) pairs.
    At each latent visit the ratio of a predictable Dirichlet(1/2) bet to
    the row null has conditional mean one under that null. When a hand is
    censored we take the smaller of the visit and no-visit factors for each
    possible row. This lower-bounds the latent product on every path, even
    under action-dependent reveal. Only known visits train future bets.
    Ville's inequality with a union bound controls all rows and looks.
    Rejection raises that row's weight to 0.5 permanently. Detection rate
    uses distinct rows with at least one known visit as the denominator.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0,1)")
    check_policy(tree, blueprint)
    k = tree.legal_masks.sum(axis=1)
    threshold = math.log(len(k) / alpha)
    n = np.zeros(len(k), dtype=np.int64)
    counts = np.zeros_like(tree.legal_masks, dtype=np.int64)
    log_e = np.zeros(len(k))
    detected = np.zeros(len(k), dtype=bool)
    for i, a, known in _observed_actions(observations):
        if i < 0 or a < 0 or not tree.legal_masks[i, a]:
            raise ValueError("Invalid observed action")
        predictive = (counts[i, a] + 0.5) / (n[i] + k[i] / 2)
        null = blueprint[i, a]
        increment = math.log(predictive) - math.log(null) if null > 0 else math.inf
        if not known:
            log_e[i] += min(0.0, increment)
            continue
        log_e[i] += increment
        detected[i] |= log_e[i] >= threshold
        counts[i, a] += 1
        n[i] += 1
    return _solve(tree, frozen_fit, iterations, detected=detected, observed_rows=int(np.count_nonzero(n)))


@dataclass
class SearchResult:
    method: str
    action: int
    visits: np.ndarray
    means: np.ndarray  # normalized to [0,1], NaN for unvisited actions
    simulations: int
    decision_visits: int
    determinizations: int
    root_trees: int
    strategy_fusion_risk: bool
    online_ms: float


class TreeSearch:
    """Root sampling with separate belief and response tables for the four cells.

    Each call builds fresh statistics. Opponents follow the response table.
    Expand one new hero edge per simulation, then roll out the fixed reference.
    The same context can also be queried afresh at every deployment decision.
    """

    def __init__(self, tree: CompiledTree, reference: np.ndarray, belief: np.ndarray, response: np.ndarray):
        started = time.perf_counter()
        self.tree = tree
        form = _SequenceForm(tree)
        plan = form.realize(form.pack(belief))
        # Own actions cancel when conditioning on an information set. Include
        # only the chance and opponent prefix, never the continuation model.
        decisions = np.flatnonzero(tree.hist_player >= 0)
        infos = tree.hist_info_idx[decisions]
        self.nodes = decisions[np.argsort(infos, kind="stable")]
        self.offsets = np.r_[0, np.cumsum(np.bincount(infos))]
        opponent = 1 - tree.hist_player[self.nodes]
        self.mass = form.chance[self.nodes] * plan[form.last[opponent, self.nodes]]
        self.legal = [np.flatnonzero(m) for m in tree.legal_masks]
        check_policy(tree, reference)
        check_policy(tree, response)
        self.ref_cdf = self._cdf(reference)
        self.opp_cdf = self._cdf(response)
        self.chance_cdf = self._cdf(tree.hist_chance_prob[tree.hist_is_chance])
        self.chance_index = np.cumsum(tree.hist_is_chance) - 1
        self.scale = float(np.max(np.abs(tree.hist_returns0)))
        self.precompute_ms = (time.perf_counter() - started) * 1000

    @staticmethod
    def _cdf(prob: np.ndarray) -> np.ndarray:
        cdf = np.cumsum(prob, axis=1, dtype=float)
        return cdf / cdf[:, -1:]

    def root_distribution(self, info: int) -> tuple[np.ndarray, np.ndarray]:
        if not 0 <= info < len(self.legal):
            raise ValueError("Invalid root information set")
        lo, hi = self.offsets[info:info + 2]
        mass = self.mass[lo:hi]
        if mass.sum() <= 0:
            raise ValueError("Zero posterior mass at root")
        return self.nodes[lo:hi], mass / mass.sum()

    def search(self, info: int, budget: int, seed: int, method: str = "is_mcts") -> SearchResult:
        started = time.perf_counter()
        if method not in ("is_mcts", "uct") or budget < 1:
            raise ValueError("Expected is_mcts or uct and a positive budget")
        ct = self.tree
        nodes, probs = self.root_distribution(info)
        hero = ct.info_keys[info][0]
        rng = np.random.default_rng(seed)
        roots = rng.choice(nodes, size=budget, p=probs)
        separate = method == "uct"
        visits = np.zeros(ct.num_actions, dtype=np.int64)
        totals = np.zeros(ct.num_actions)
        stats = {}
        decisions = 0
        for root in roots:
            hid = root
            path = []
            rollout = False
            while not ct.hist_is_terminal[hid]:
                if ct.hist_is_chance[hid]:
                    cdf = self.chance_cdf[self.chance_index[hid]]
                    slot = cdf.searchsorted(rng.random(), side="right")
                    hid = ct.hist_chance_to_child[hid, slot]
                    continue
                decisions += 1
                i = ct.hist_info_idx[hid]
                if ct.hist_player[hid] != hero or rollout:
                    cdf = self.opp_cdf[i] if ct.hist_player[hid] != hero else self.ref_cdf[i]
                    action = cdf.searchsorted(rng.random(), side="right")
                else:
                    # A history id uniquely contains its sampled root and every
                    # subsequent public event. UCT therefore never shares across deals.
                    key = hid if separate else i
                    legal = self.legal[i]
                    if key not in stats:
                        stats[key] = (np.zeros(len(legal), dtype=np.int64), np.zeros(len(legal)))
                    count, total = stats[key]
                    untried = np.flatnonzero(count == 0)
                    if untried.size:
                        choices = untried
                        rollout = True
                    else:
                        score = total / count + 0.5 * np.sqrt(math.log(count.sum()) / count)
                        choices = np.flatnonzero(score == score.max())
                    j = choices[rng.integers(len(choices))]
                    path.append((count, total, j))
                    action = legal[j]
                hid = ct.hist_action_to_child[hid, action]
            payoff = ct.hist_returns0[hid] * (1 if hero == 0 else -1)
            reward = (payoff / self.scale + 1.0) / 2.0
            for count, total, j in path:
                count[j] += 1
                total[j] += reward
            # Pool the actual root observations, without sharing UCT's selection statistics.
            first = self.legal[info][path[0][2]]
            visits[first] += 1
            totals[first] += reward

        means = np.divide(totals, visits, out=np.full(ct.num_actions, np.nan), where=visits > 0)
        ties = np.flatnonzero(np.abs(means - np.nanmax(means)) <= 1e-12)
        chosen = int(rng.choice(ties))
        deals = len(np.unique(roots))
        return SearchResult(method, chosen, visits, means, int(visits.sum()), decisions, deals,
                            deals if separate else 1, separate, (time.perf_counter() - started) * 1000)

    def summarize(self, results: Sequence[SearchResult]) -> dict:
        """Online latency quantiles are per decision, excluding shared preprocessing."""
        if not results or len({r.method for r in results}) != 1:
            raise ValueError("Supply decisions from a single search method")
        times = np.array([r.online_ms for r in results])
        return dict(method=results[0].method, strategy_fusion_risk=results[0].strategy_fusion_risk,
                    decisions=len(results), actual_simulations=sum(r.simulations for r in results),
                    decision_visits=sum(r.decision_visits for r in results), precompute_ms=self.precompute_ms,
                    online_p50_ms=float(np.percentile(times, 50)), online_p95_ms=float(np.percentile(times, 95)),
                    total_ms=self.precompute_ms + float(times.sum()), peak_gpu_bytes=0)
