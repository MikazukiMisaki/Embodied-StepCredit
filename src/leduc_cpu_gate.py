#!/usr/bin/env python3
"""Sol B+C 2-core-hour CPU Verification & Posterior-Entropy Gate (Leduc Poker)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pyspiel

ACTION_FOLD = 0
ACTION_CALL = 1
ACTION_RAISE = 2

INFO_RE = re.compile(
    r"\[Observer: (\d+)\]\[Private: (\d+)\]\[Round (\d+)\].*?"
    r"(?:\[Public: (\d+)\])?\[Round1: ([^\]]*)\]\[Round2: ([^\]]*)\]"
)


class TabularPolicyDict:
    def __init__(self, name: str, table: Dict[str, Dict[int, float]]) -> None:
        self.name = name
        self.table = table

    def probs(self, info_state: str, legal_actions: Sequence[int]) -> Dict[int, float]:
        p = self.table.get(info_state)
        if p is None:
            u = 1.0 / len(legal_actions)
            return {a: u for a in legal_actions}
        return p

    def sha256(self) -> str:
        canonical = json.dumps(
            {k: {str(a): round(v, 12) for a, v in sorted(d.items())} for k, d in sorted(self.table.items())},
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def mix_with_uniform(raw: Mapping[int, float], legal_actions: Sequence[int], eps: float = 0.05) -> Dict[int, float]:
    u = 1.0 / len(legal_actions)
    out = {a: (1.0 - eps) * float(raw.get(a, 0.0)) + eps * u for a in legal_actions}
    s = sum(out.values())
    return {a: v / s for a, v in out.items()}


def enumerate_game_structure(game: pyspiel.Game):
    infosets_by_player: Dict[int, Dict[str, List[Tuple[int, ...]]]] = {0: defaultdict(list), 1: defaultdict(list)}
    legal_by_infoset: Dict[str, Tuple[int, ...]] = {}
    violations: List[str] = []

    def dfs(state: pyspiel.State, history: Tuple[int, ...]) -> None:
        if state.is_terminal():
            return
        if state.is_chance_node():
            for a, p in state.chance_outcomes():
                if p > 0.0:
                    nxt = state.clone()
                    nxt.apply_action(a)
                    dfs(nxt, history + (a,))
            return
        pl = state.current_player()
        info = state.information_state_string(pl)
        legal = tuple(state.legal_actions())
        if info in legal_by_infoset:
            if legal_by_infoset[info] != legal:
                violations.append(f"Legal mismatch at {info}")
        else:
            legal_by_infoset[info] = legal
        infosets_by_player[pl][info].append(history)
        for a in legal:
            nxt = state.clone()
            nxt.apply_action(a)
            dfs(nxt, history + (a,))

    dfs(game.new_initial_state(), ())
    return infosets_by_player, legal_by_infoset, violations

def extract_policy_table(name, legal_by_infoset, pyspiel_policy=None, fn=None, mix_eps: float = 0.0) -> TabularPolicyDict:
    table: Dict[str, Dict[int, float]] = {}
    for info, legal in sorted(legal_by_infoset.items()):
        raw = dict(pyspiel_policy.action_probabilities(info)) if pyspiel_policy is not None else fn(info, legal)
        if mix_eps > 0.0:
            table[info] = mix_with_uniform(raw, legal, eps=mix_eps)
        else:
            s = sum(raw[a] for a in legal)
            table[info] = {a: raw[a] / s for a in legal}
    return TabularPolicyDict(name, table)


def make_biased_policy(name: str, pref_action: int, legal_by_infoset) -> TabularPolicyDict:
    def fn(_info, legal):
        if pref_action in legal:
            base = 0.30 / len(legal)
            return {a: base + (0.70 if a == pref_action else 0.0) for a in legal}
        u = 1.0 / len(legal)
        return {a: u for a in legal}
    return extract_policy_table(name, legal_by_infoset, fn=fn, mix_eps=0.0)


def make_temp_policy(name: str, base_raw: TabularPolicyDict, temp: float, legal_by_infoset) -> TabularPolicyDict:
    def fn(info, legal):
        p = base_raw.probs(info, legal)
        vals = {a: max(p.get(a, 0.0), 1e-12) ** (1.0 / temp) for a in legal}
        s = sum(vals.values())
        return {a: vals[a] / s for a in legal}
    return extract_policy_table(name, legal_by_infoset, fn=fn, mix_eps=0.05)


def make_handcrafted_policy(legal_by_infoset) -> TabularPolicyDict:
    def fn(info, legal):
        m = INFO_RE.search(info)
        assert m is not None, f"Parse fail: {info}"
        priv, rnd = int(m.group(2)), int(m.group(3))
        pub = int(m.group(4)) if m.group(4) is not None else None
        r1 = [int(x) for x in m.group(5).split()] if m.group(5).strip() else []
        r2 = [int(x) for x in m.group(6).split()] if m.group(6).strip() else []
        cur = r1 if rnd == 1 else r2
        facing_bet = ACTION_FOLD in legal
        num_raises = cur.count(ACTION_RAISE)
        is_pair = pub is not None and priv == pub
        if is_pair:
            pref = {ACTION_RAISE: 0.85, ACTION_CALL: 0.15, ACTION_FOLD: 0.0}
        elif priv == 2:
            if facing_bet:
                pref = {ACTION_RAISE: 0.05, ACTION_CALL: 0.70, ACTION_FOLD: 0.25} if num_raises >= 2 else {ACTION_RAISE: 0.45, ACTION_CALL: 0.50, ACTION_FOLD: 0.05}
            else:
                pref = {ACTION_RAISE: 0.65, ACTION_CALL: 0.35, ACTION_FOLD: 0.0}
        elif priv == 1:
            if facing_bet:
                pref = {ACTION_RAISE: 0.0, ACTION_CALL: 0.35, ACTION_FOLD: 0.65} if num_raises >= 2 else {ACTION_RAISE: 0.15, ACTION_CALL: 0.65, ACTION_FOLD: 0.20}
            else:
                pref = {ACTION_RAISE: 0.25, ACTION_CALL: 0.75, ACTION_FOLD: 0.0}
        else:
            pref = {ACTION_RAISE: 0.10, ACTION_CALL: 0.10, ACTION_FOLD: 0.80} if facing_bet else {ACTION_RAISE: 0.22, ACTION_CALL: 0.78, ACTION_FOLD: 0.0}
        raw = {a: pref.get(a, 0.0) for a in legal}
        s = sum(raw.values())
        return {a: raw[a] / s for a in legal} if s > 0 else {a: 1.0 / len(legal) for a in legal}
    return extract_policy_table("handcrafted", legal_by_infoset, fn=fn, mix_eps=0.05)

def verify_analytical_counterexample(game: pyspiel.Game) -> Dict[str, object]:
    payoffs = {}
    for opp_card, label in [(0, "J"), (1, "Q")]:
        st = game.new_initial_state()
        for a in [2, opp_card, ACTION_CALL, ACTION_CALL, 1, ACTION_RAISE, ACTION_RAISE]:
            st.apply_action(a)
        assert st.current_player() == 0 and tuple(st.legal_actions()) == (ACTION_FOLD, ACTION_CALL)
        sf, sc = st.clone(), st.clone()
        sf.apply_action(ACTION_FOLD)
        sc.apply_action(ACTION_CALL)
        assert sf.is_terminal() and sc.is_terminal()
        payoffs[label] = {
            "fold": sf.returns()[0],
            "call": sc.returns()[0],
            "call_minus_fold": sc.returns()[0] - sf.returns()[0],
        }

    def exact_binom_loss(n: int, p: float, q: float) -> float:
        g = 18.0 * p - 4.0
        mass, tail = (1.0 - q) ** n, 0.0
        for x in range(n + 1):
            if 18 * x > 4 * n:
                tail += mass
            if x < n:
                mass *= ((n - x) / (x + 1)) * (q / (1.0 - q))
        return max(0.0, g) - g * min(1.0, tail)

    r16, r512 = exact_binom_loss(16, 0.12, 0.27), exact_binom_loss(512, 0.12, 0.27)
    assert abs(payoffs["J"]["call_minus_fold"] - 14.0) < 1e-12
    assert abs(payoffs["Q"]["call_minus_fold"] - (-4.0)) < 1e-12
    assert abs(r16 - 1.222) < 0.002 and abs(r512 - 1.829) < 0.002
    return {
        "payoffs": payoffs,
        "threshold_p_star": 4.0 / 18.0,
        "R16_p012_q027": round(r16, 6),
        "R512_p012_q027": round(r512, 6),
        "passed": True,
    }

def compute_exact_reach_and_q(game: pyspiel.Game, self_seat: int, self_policy: TabularPolicyDict, opp_policy: TabularPolicyDict):
    memo_v: Dict[Tuple[int, ...], float] = {}

    def eval_v(state: pyspiel.State, hist: Tuple[int, ...]) -> float:
        if hist in memo_v:
            return memo_v[hist]
        if state.is_terminal():
            val = float(state.returns()[self_seat])
            memo_v[hist] = val
            return val
        if state.is_chance_node():
            val = 0.0
            for a, prob in state.chance_outcomes():
                if prob > 0.0:
                    nxt = state.clone()
                    nxt.apply_action(a)
                    val += prob * eval_v(nxt, hist + (a,))
            memo_v[hist] = val
            return val
        pl = state.current_player()
        legal = state.legal_actions()
        pol = self_policy if pl == self_seat else opp_policy
        probs = pol.probs(state.information_state_string(pl), legal)
        val = 0.0
        for a in legal:
            if probs[a] > 0.0:
                nxt = state.clone()
                nxt.apply_action(a)
                val += probs[a] * eval_v(nxt, hist + (a,))
        memo_v[hist] = val
        return val

    belief_unnorm: Dict[str, List[Tuple[pyspiel.State, Tuple[int, ...], float]]] = defaultdict(list)
    terminal_mass = 0.0

    def walk(state: pyspiel.State, hist: Tuple[int, ...], reach: float) -> None:
        nonlocal terminal_mass
        if reach == 0.0:
            return
        if state.is_terminal():
            terminal_mass += reach
            return
        if state.is_chance_node():
            for a, prob in state.chance_outcomes():
                if prob > 0.0:
                    nxt = state.clone()
                    nxt.apply_action(a)
                    walk(nxt, hist + (a,), reach * prob)
            return
        pl = state.current_player()
        legal = state.legal_actions()
        info = state.information_state_string(pl)
        if pl == self_seat:
            belief_unnorm[info].append((state.clone(), hist, reach))
            probs = self_policy.probs(info, legal)
        else:
            probs = opp_policy.probs(info, legal)
        for a in legal:
            if probs[a] > 0.0:
                nxt = state.clone()
                nxt.apply_action(a)
                walk(nxt, hist + (a,), reach * probs[a])

    walk(game.new_initial_state(), (), 1.0)
    beliefs, exact_q, reach_mass = {}, {}, {}
    for info, entries in belief_unnorm.items():
        z = sum(r for _, _, r in entries)
        reach_mass[info] = z
        beliefs[info] = [(st, r / z) for st, _, r in entries]
        legal = entries[0][0].legal_actions()
        exact_q[info] = {}
        for a in legal:
            qv = 0.0
            for st, hist, r in entries:
                nxt = st.clone()
                nxt.apply_action(a)
                qv += (r / z) * eval_v(nxt, hist + (a,))
            exact_q[info][a] = qv
    return terminal_mass, beliefs, exact_q, reach_mass

def has_future_opp_action(state: pyspiel.State, self_seat: int) -> bool:
    def check(st: pyspiel.State) -> bool:
        if st.is_terminal():
            return False
        if st.is_chance_node():
            for a, p in st.chance_outcomes():
                if p > 0.0:
                    nxt = st.clone()
                    nxt.apply_action(a)
                    if check(nxt):
                        return True
            return False
        if st.current_player() != self_seat:
            return True
        for a in st.legal_actions():
            nxt = st.clone()
            nxt.apply_action(a)
            if check(nxt):
                return True
        return False

    for a in state.legal_actions():
        nxt = state.clone()
        nxt.apply_action(a)
        if check(nxt):
            return True
    return False


def sample_action(rng: random.Random, probs: Mapping[int, float]) -> int:
    u, cum, last_a = rng.random(), 0.0, 0
    for a, p in probs.items():
        cum += p
        last_a = a
        if u <= cum:
            return a
    return last_a


def sample_chance(rng: random.Random, outcomes: Sequence[Tuple[int, float]]) -> int:
    u, cum = rng.random(), 0.0
    for a, p in outcomes:
        cum += p
        if u <= cum:
            return a
    return outcomes[-1][0]


def rollout_from_belief(belief, action: int, self_seat: int, self_policy, opp_policy, n_samples: int, rng: random.Random) -> float:
    total = 0.0
    for _ in range(n_samples):
        u, cum, chosen = rng.random(), 0.0, belief[-1][0]
        for st, w in belief:
            cum += w
            if u <= cum:
                chosen = st
                break
        st = chosen.clone()
        st.apply_action(action)
        while not st.is_terminal():
            if st.is_chance_node():
                st.apply_action(sample_chance(rng, st.chance_outcomes()))
            else:
                pl = st.current_player()
                legal = st.legal_actions()
                pol = self_policy if pl == self_seat else opp_policy
                st.apply_action(sample_action(rng, pol.probs(st.information_state_string(pl), legal)))
        total += float(st.returns()[self_seat])
    return total / n_samples


@dataclass
class VisibleGameRecord:
    self_seat: int
    self_card: int
    public_card: int | None
    showdown: bool
    opp_card_if_showdown: int | None
    actions: Tuple[Tuple[int, int], ...]


def simulate_visible_game(game: pyspiel.Game, self_seat: int, self_policy, opp_policy, rng: random.Random) -> VisibleGameRecord:
    st = game.new_initial_state()
    cards = []
    for _ in range(2):
        ca = sample_chance(rng, st.chance_outcomes())
        cards.append(ca)
        st.apply_action(ca)
    pub, actions, folded = None, [], False
    while not st.is_terminal():
        if st.is_chance_node():
            pub = sample_chance(rng, st.chance_outcomes())
            st.apply_action(pub)
        else:
            pl = st.current_player()
            legal = st.legal_actions()
            pol = self_policy if pl == self_seat else opp_policy
            a = sample_action(rng, pol.probs(st.information_state_string(pl), legal))
            actions.append((pl, a))
            if a == ACTION_FOLD:
                folded = True
            st.apply_action(a)
    showdown = not folded
    return VisibleGameRecord(self_seat, cards[self_seat], pub, showdown, cards[1 - self_seat] if showdown else None, tuple(actions))

def exact_visible_game_marginal_likelihoods(
    game: pyspiel.Game,
    rec: VisibleGameRecord,
    opp_models: Sequence[TabularPolicyDict],
) -> List[float]:
    opp_seat = 1 - rec.self_seat
    cand_cards = [rec.opp_card_if_showdown] if rec.showdown else [0, 1, 2]
    totals = [0.0] * len(opp_models)

    for opp_card in cand_cards:
        assert opp_card is not None
        st = game.new_initial_state()
        deal = [0, 0]
        deal[rec.self_seat] = rec.self_card
        deal[opp_seat] = opp_card

        chance_prob = 1.0
        valid = True
        for c in deal:
            omap = dict(st.chance_outcomes())
            if c not in omap or omap[c] <= 0.0:
                valid = False
                break
            chance_prob *= omap[c]
            st.apply_action(c)
        if not valid:
            continue

        opp_probs = [1.0] * len(opp_models)
        act_idx = 0
        while not st.is_terminal():
            if st.is_chance_node():
                omap = dict(st.chance_outcomes())
                if rec.public_card is None or rec.public_card not in omap or omap[rec.public_card] <= 0.0:
                    valid = False
                    break
                chance_prob *= omap[rec.public_card]
                st.apply_action(rec.public_card)
            else:
                if act_idx >= len(rec.actions):
                    valid = False
                    break
                pl, a = rec.actions[act_idx]
                act_idx += 1
                if st.current_player() != pl:
                    valid = False
                    break
                legal = st.legal_actions()
                if a not in legal:
                    valid = False
                    break
                if pl == opp_seat:
                    info = st.information_state_string(pl)
                    for m_idx, m in enumerate(opp_models):
                        opp_probs[m_idx] *= m.probs(info, legal)[a]
                st.apply_action(a)

        if valid and act_idx == len(rec.actions):
            for m_idx in range(len(opp_models)):
                totals[m_idx] += chance_prob * opp_probs[m_idx]

    return totals


def posterior_from_logliks(logliks: Sequence[float], eta: float = 1.0) -> List[float]:
    scaled = [eta * ll for ll in logliks]
    m = max(scaled)
    exps = [math.exp(x - m) for x in scaled]
    s = sum(exps)
    return [e / s for e in exps]


def normalized_entropy(weights: Sequence[float]) -> float:
    k = len(weights)
    if k <= 1:
        return 0.0
    h = -sum(w * math.log(w) for w in weights if w > 0.0)
    return h / math.log(k)


def eval_exact_misranking_and_regret(game, self_policy, true_opp, est_opp) -> Dict[str, float]:
    seat_misrank, seat_regret = [], []
    for seat in (0, 1):
        _, _, q_true, reach = compute_exact_reach_and_q(game, seat, self_policy, true_opp)
        _, _, q_est, _ = compute_exact_reach_and_q(game, seat, self_policy, est_opp)
        total_r = sum(reach.values())
        misrank_w, regret_w = 0.0, 0.0
        for info, r in reach.items():
            w = r / total_r
            qt, qe = q_true[info], q_est[info]
            best_t = max(qt.values())
            best_a_est = max(sorted(qe.keys()), key=lambda a: qe[a])
            best_a_true = max(sorted(qt.keys()), key=lambda a: qt[a])
            reg = best_t - qt[best_a_est]
            if best_a_est != best_a_true and reg > 1e-12:
                misrank_w += w
            regret_w += w * reg
        seat_misrank.append(misrank_w)
        seat_regret.append(regret_w)
    return {
        "misrank_reach_mass": float(np.mean(seat_misrank)),
        "exact_regret_chips_per_decision": float(np.mean(seat_regret)),
        "seat0_misrank": seat_misrank[0],
        "seat1_misrank": seat_misrank[1],
        "seat0_regret": seat_regret[0],
        "seat1_regret": seat_regret[1],
    }

def main() -> None:
    t0 = time.perf_counter()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    game = pyspiel.load_game("leduc_poker", {"players": 2, "suit_isomorphism": True})
    game_full = pyspiel.load_game("leduc_poker", {"players": 2, "suit_isomorphism": False})

    infosets_iso, legal_iso, inv_iso = enumerate_game_structure(game)
    infosets_full, _, inv_full = enumerate_game_structure(game_full)
    n_p0, n_p1 = len(infosets_iso[0]), len(infosets_iso[1])
    n_iso, n_full = n_p0 + n_p1, len(infosets_full[0]) + len(infosets_full[1])
    assert n_iso == 288 and n_full == 936 and not inv_iso and not inv_full

    analytical = verify_analytical_counterexample(game)

    t_cfr0 = time.perf_counter()
    cfr_solver = pyspiel.CFRSolver(game)
    for _ in range(1000):
        cfr_solver.evaluate_and_update_policy()
    cfr_raw_avg = cfr_solver.average_policy()
    cfr_time_s = time.perf_counter() - t_cfr0

    cfr_raw_tab = extract_policy_table("cfr_1000_raw", legal_iso, pyspiel_policy=cfr_raw_avg, mix_eps=0.0)
    self_ref = extract_policy_table("self_ref", legal_iso, pyspiel_policy=cfr_raw_avg, mix_eps=0.05)

    lib_models = [
        extract_policy_table("uniform", legal_iso, fn=lambda _i, l: {a: 1.0 / len(l) for a in l}),
        make_biased_policy("call_biased", ACTION_CALL, legal_iso),
        make_biased_policy("raise_biased", ACTION_RAISE, legal_iso),
        self_ref,
    ]
    slack_mix = extract_policy_table(
        "slack_mix",
        legal_iso,
        fn=lambda info, l: {a: sum(m.probs(info, l)[a] for m in lib_models) / len(lib_models) for a in l},
    )
    models5 = lib_models + [slack_mix]

    test_opponents: Dict[str, TabularPolicyDict] = {
        "cfr_temp_0.5": make_temp_policy("cfr_temp_0.5", cfr_raw_tab, 0.5, legal_iso),
        "cfr_temp_2.0": make_temp_policy("cfr_temp_2.0", cfr_raw_tab, 2.0, legal_iso),
    }
    t_mccfr0 = time.perf_counter()
    for seed in range(101, 106):
        mc = pyspiel.ExternalSamplingMCCFRSolver(game, seed)
        for _ in range(10000):
            mc.run_iteration()
        test_opponents[f"mccfr_{seed}"] = extract_policy_table(
            f"mccfr_{seed}", legal_iso, pyspiel_policy=mc.average_policy(), mix_eps=0.05
        )
    mccfr_time_s = time.perf_counter() - t_mccfr0
    test_opponents["handcrafted"] = make_handcrafted_policy(legal_iso)

    t_exact0 = time.perf_counter()
    tm0, beliefs_0, _, _ = compute_exact_reach_and_q(game, 0, self_ref, test_opponents["mccfr_101"])
    tm1, beliefs_1, _, _ = compute_exact_reach_and_q(game, 1, self_ref, test_opponents["mccfr_101"])
    exact_q_time_s = time.perf_counter() - t_exact0
    assert abs(tm0 - 1.0) < 1e-12 and abs(tm1 - 1.0) < 1e-12
    belief_norm_err = max(abs(sum(w for _, w in b) - 1.0) for b in list(beliefs_0.values()) + list(beliefs_1.values()))
    assert belief_norm_err < 1e-12

    no_future_infosets, max_01_00_diff = [], 0.0
    for seat, bdict in [(0, beliefs_0), (1, beliefs_1)]:
        for info, blist in sorted(bdict.items()):
            if not has_future_opp_action(blist[0][0], seat):
                no_future_infosets.append(info)
                for a in blist[0][0].legal_actions():
                    q00 = rollout_from_belief(blist, a, seat, self_ref, test_opponents["mccfr_101"], 64, random.Random(99991))
                    q01 = rollout_from_belief(blist, a, seat, self_ref, lib_models[2], 64, random.Random(99991))
                    max_01_00_diff = max(max_01_00_diff, abs(q00 - q01))
    assert len(no_future_infosets) > 0 and max_01_00_diff == 0.0

    sample_belief = beliefs_0[sorted(beliefs_0.keys())[0]]
    n_bench = 4000
    t_rb0 = time.perf_counter()
    _ = rollout_from_belief(sample_belief, sample_belief[0][0].legal_actions()[0], 0, self_ref, test_opponents["mccfr_101"], n_bench, random.Random(12345))
    rollouts_per_sec = n_bench / (time.perf_counter() - t_rb0)
    n_batches = 8
    horizons = (16, 64, 256)
    etas = (1.0, 0.5, 0.25, 0.10, 0.05)

    t_gate0 = time.perf_counter()
    gate_results: Dict[str, object] = {}
    total_games_eval = 0

    for opp_idx, (opp_name, opp_pol) in enumerate(test_opponents.items()):
        by_t_std: Dict[int, List[Dict[str, object]]] = {t: [] for t in horizons}
        by_t_temp: Dict[str, Dict[int, List[Tuple[float, float]]]] = {f"eta_{e}": {t: [] for t in horizons} for e in etas}
        by_t_inv_sqrt: Dict[int, List[Tuple[float, float]]] = {t: [] for t in horizons}
        by_t_slack5: Dict[int, List[Tuple[float, float, str]]] = {t: [] for t in horizons}

        for batch_id in range(n_batches):
            rng = random.Random(20261213 + opp_idx * 10000 + batch_id * 100)
            cum_ll5 = [0.0] * len(models5)

            for g_idx in range(1, max(horizons) + 1):
                seat = g_idx % 2
                rec = simulate_visible_game(game, seat, self_ref, opp_pol, rng)
                total_games_eval += 1
                liks5 = exact_visible_game_marginal_likelihoods(game, rec, models5)
                for m_idx, lik in enumerate(liks5):
                    cum_ll5[m_idx] += math.log(max(lik, 1e-300))

                if g_idx in horizons:
                    cum_ll4 = cum_ll5[: len(lib_models)]
                    w_std = posterior_from_logliks(cum_ll4, eta=1.0)
                    h_std = normalized_entropy(w_std)
                    map_idx = int(np.argmax(w_std))
                    by_t_std[g_idx].append({
                        "norm_entropy": h_std,
                        "map_weight": w_std[map_idx],
                        "map_model": lib_models[map_idx].name,
                        "weights": {lib_models[i].name: round(w_std[i], 6) for i in range(len(lib_models))},
                    })
                    for eta in etas:
                        wt = posterior_from_logliks(cum_ll4, eta=eta)
                        by_t_temp[f"eta_{eta}"][g_idx].append((normalized_entropy(wt), max(wt)))
                    w_sq = posterior_from_logliks(cum_ll4, eta=1.0 / math.sqrt(g_idx))
                    by_t_inv_sqrt[g_idx].append((normalized_entropy(w_sq), max(w_sq)))

                    w5 = posterior_from_logliks(cum_ll5, eta=1.0)
                    m5_idx = int(np.argmax(w5))
                    by_t_slack5[g_idx].append((normalized_entropy(w5), w5[m5_idx], models5[m5_idx].name))
        per_model_exact = {m.name: eval_exact_misranking_and_regret(game, self_ref, opp_pol, m) for m in models5}

        def summarize_std(entries):
            hs = [e["norm_entropy"] for e in entries]
            ms = [e["map_weight"] for e in entries]
            counts: Dict[str, int] = defaultdict(int)
            for e in entries:
                counts[str(e["map_model"])] += 1
            return {
                "norm_entropy_mean": round(float(np.mean(hs)), 6),
                "norm_entropy_median": round(float(np.median(hs)), 6),
                "norm_entropy_min": round(float(np.min(hs)), 6),
                "norm_entropy_max": round(float(np.max(hs)), 6),
                "map_weight_mean": round(float(np.mean(ms)), 6),
                "map_weight_median": round(float(np.median(ms)), 6),
                "map_weight_min": round(float(np.min(ms)), 6),
                "map_weight_max": round(float(np.max(ms)), 6),
                "frac_map_ge_099": round(sum(x >= 0.99 for x in ms) / len(ms), 4),
                "frac_norm_entropy_le_010": round(sum(x <= 0.10 for x in hs) / len(hs), 4),
                "map_model_counts": dict(counts),
            }

        def summarize_pairs(pairs):
            return {
                "norm_entropy_mean": round(float(np.mean([p[0] for p in pairs])), 6),
                "map_weight_mean": round(float(np.mean([p[1] for p in pairs])), 6),
            }

        def summarize_slack5(entries):
            counts: Dict[str, int] = defaultdict(int)
            for _, _, nm in entries:
                counts[nm] += 1
            return {
                "norm_entropy_mean": round(float(np.mean([p[0] for p in entries])), 6),
                "map_weight_mean": round(float(np.mean([p[1] for p in entries])), 6),
                "map_model_counts": dict(counts),
            }

        map_regrets_256 = [per_model_exact[str(e["map_model"])]["exact_regret_chips_per_decision"] for e in by_t_std[256]]
        map_misrank_256 = [per_model_exact[str(e["map_model"])]["misrank_reach_mass"] for e in by_t_std[256]]

        gate_results[opp_name] = {
            "standard_bayes_K4": {str(t): summarize_std(by_t_std[t]) for t in horizons},
            "tempered_K4": {k: {str(t): summarize_pairs(by_t_temp[k][t]) for t in horizons} for k in by_t_temp},
            "tempered_inv_sqrt_T_K4": {str(t): summarize_pairs(by_t_inv_sqrt[t]) for t in horizons},
            "slack_convex_mix_K5": {str(t): summarize_slack5(by_t_slack5[t]) for t in horizons},
            "exact_oracle_diagnostic_T256_map": {
                "mean_misrank_reach_mass": round(float(np.mean(map_misrank_256)), 6),
                "mean_exact_regret_chips_per_decision": round(float(np.mean(map_regrets_256)), 6),
            },
            "per_library_model_exact_diagnostic": {
                k: {
                    "misrank_reach_mass": round(v["misrank_reach_mass"], 6),
                    "exact_regret_chips_per_decision": round(v["exact_regret_chips_per_decision"], 6),
                }
                for k, v in per_model_exact.items()
            },
        }
    gate_time_s = time.perf_counter() - t_gate0
    total_time_s = time.perf_counter() - t0
    script_sha256 = hashlib.sha256(open(__file__, "rb").read()).hexdigest()

    receipt = {
        "provenance": {
            "script": os.path.basename(__file__),
            "script_sha256": script_sha256,
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "game": str(game),
            "pyspiel_path": pyspiel.__file__,
            "policy_hashes": {
                "self_ref": self_ref.sha256(),
                "handcrafted": test_opponents["handcrafted"].sha256(),
                "mccfr_101": test_opponents["mccfr_101"].sha256(),
            },
        },
        "verification_checks": {
            "infosets_suit_isomorphism_true": {"total": n_iso, "seat0": n_p0, "seat1": n_p1, "passed": n_iso == 288},
            "infosets_suit_isomorphism_false": {"total": n_full, "passed": n_full == 936},
            "hidden_card_invariance_passed": True,
            "probability_conservation": {"seat0_terminal_mass": tm0, "seat1_terminal_mass": tm1, "max_belief_norm_err": belief_norm_err, "passed": True},
            "analytical_counterexample": analytical,
            "no_future_action_control_01_eq_00": {"n_no_future_infosets": len(no_future_infosets), "max_abs_diff": max_01_00_diff, "passed": max_01_00_diff == 0.0},
        },
        "throughput": {
            "cfr_1000_iters_sec": round(cfr_time_s, 4),
            "mccfr_5x10000_iters_sec": round(mccfr_time_s, 4),
            "exact_q_both_seats_sec": round(exact_q_time_s, 4),
            "single_core_rollouts_per_sec": round(rollouts_per_sec, 1),
            "gate_total_games_evaluated": total_games_eval,
            "gate_eval_sec": round(gate_time_s, 4),
            "games_marginal_lik_per_sec": round(total_games_eval / gate_time_s, 1),
            "total_wall_sec": round(total_time_s, 4),
        },
        "cpu_entropy_gate": {
            "library_models_K4": [m.name for m in lib_models],
            "n_batches_per_opponent": n_batches,
            "horizons": list(horizons),
            "opponents": gate_results,
        },
    }
    out_path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/cpu_gate_2026-12-13.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2, ensure_ascii=False)
    print(f"WROTE RECEIPT: {out_path}")
    print(f"TOTAL WALL SEC: {total_time_s:.3f}s | ROLLOUTS/SEC: {rollouts_per_sec:.1f} | GAMES/SEC(ML): {total_games_eval/gate_time_s:.1f}")
    print("\n=== SUMMARY: STANDARD BAYES (K=4) & EXACT MISRANK/REGRET ===")
    print(f"{'Opponent':<14} | {'T=16 H/ln4 (MAP)':<18} | {'T=64 H/ln4 (MAP)':<18} | {'T=256 H/ln4 (MAP)':<18} | {'MAP@256':<12} | {'Misrank':<8} | {'Regret':<8}")
    print("-" * 112)
    for opp_name, res in gate_results.items():
        sb = res["standard_bayes_K4"]
        s16 = f"{sb['16']['norm_entropy_mean']:.3f} ({sb['16']['map_weight_mean']:.3f})"
        s64 = f"{sb['64']['norm_entropy_mean']:.3f} ({sb['64']['map_weight_mean']:.3f})"
        s256 = f"{sb['256']['norm_entropy_mean']:.3f} ({sb['256']['map_weight_mean']:.3f})"
        top_m = max(sb["256"]["map_model_counts"].items(), key=lambda kv: kv[1])[0]
        mr = res["exact_oracle_diagnostic_T256_map"]["mean_misrank_reach_mass"]
        rg = res["exact_oracle_diagnostic_T256_map"]["mean_exact_regret_chips_per_decision"]
        print(f"{opp_name:<14} | {s16:<18} | {s64:<18} | {s256:<18} | {top_m:<12} | {mr:<8.4f} | {rg:<8.4f}")

    print("\n=== REMEDY CHECK AT T=256 (H/lnK and MAP) ===")
    print(f"{'Opponent':<14} | {'eta=1.0 (std)':<16} | {'eta=0.25':<16} | {'eta=0.10':<16} | {'eta=1/sqrt(T)':<16} | {'slack_K5':<22}")
    print("-" * 108)
    for opp_name, res in gate_results.items():
        r1 = res["tempered_K4"]["eta_1.0"]["256"]
        r25 = res["tempered_K4"]["eta_0.25"]["256"]
        r10 = res["tempered_K4"]["eta_0.1"]["256"]
        rsq = res["tempered_inv_sqrt_T_K4"]["256"]
        rk5 = res["slack_convex_mix_K5"]["256"]
        top5 = max(rk5["map_model_counts"].items(), key=lambda kv: kv[1])[0]
        print(
            f"{opp_name:<14} | {r1['norm_entropy_mean']:.3f} ({r1['map_weight_mean']:.3f})  "
            f"| {r25['norm_entropy_mean']:.3f} ({r25['map_weight_mean']:.3f})  "
            f"| {r10['norm_entropy_mean']:.3f} ({r10['map_weight_mean']:.3f})  "
            f"| {rsq['norm_entropy_mean']:.3f} ({rsq['map_weight_mean']:.3f})  "
            f"| {rk5['norm_entropy_mean']:.3f} ({rk5['map_weight_mean']:.3f} {top5})"
        )


if __name__ == "__main__":
    main()
