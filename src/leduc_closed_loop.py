"""Closed-loop evaluation of policies induced by independent Flat MC decisions."""

import hashlib
import json
import random
from collections import defaultdict
from itertools import accumulate
from statistics import fmean

import leduc_calibration_pilot as pilot
import leduc_cpu_gate as gate
import leduc_flat_mc_audit as flat


def stream_seed(*keys):
    encoded = json.dumps(keys, separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(encoded).digest(), "big")


def planning_policies(game, ref, model):
    # The conditional root action law depends only on the information state,
    # model, continuation and budget. No true opponent enters this computation.
    tables = {n: {} for n in flat.BUDGETS}
    for seat in (0, 1):
        _, beliefs, _, _ = gate.compute_exact_reach_and_q(game, seat, ref, model)
        pmfs = pilot.compute_exact_payoff_pmfs(seat, beliefs, ref, model)
        for info, pmf in pmfs.items():
            for n in flat.BUDGETS:
                tables[n][info] = flat.choice_probabilities(pmf, n)
    return tables


def exact_closed_loop(game, table, opponent):
    """Full-tree expected chips per hand with a new decision at every ego node."""
    def value(state, seat, decisions):
        if state.is_terminal():
            return state.returns()[seat]
        if state.is_chance_node():
            branches = state.chance_outcomes()
        else:
            player = state.current_player()
            info = state.information_state_string(player)
            decisions += int(player == seat)
            if decisions > 6:
                raise ValueError("Tree exceeds the registered decision cap")
            branches = (table if player == seat else opponent.table)[info].items()
        return sum(p * value(state.child(a), seat, decisions) for a, p in branches)

    return fmean(value(game.new_initial_state(), s, 0) for s in (0, 1))


def sample_action(row, u):
    for action, threshold in zip(row, accumulate(row.values())):
        if u < threshold:
            return action
    return next(reversed(row))


def play_hand(game, ref, opponent, table, budget, cards, seat, own_draws, opp_draws, cap):
    state = game.new_initial_state()
    state.apply_action(cards[0])
    state.apply_action(cards[1])
    used = fallbacks = 0
    indices = [0, 0]
    while not state.is_terminal():
        if state.is_chance_node():
            state.apply_action(cards[2])
            continue
        player = state.current_player()
        info = state.information_state_string(player)
        if player == seat:
            u = own_draws[indices[player]]
            if used + budget > cap:
                row = ref.table[info]
                fallbacks += 1
            else:
                row = table[info]
                used += budget
        else:
            row = opponent.table[info]
            u = opp_draws[indices[player]]
        indices[player] += 1
        state.apply_action(sample_action(row, u))
    return state.returns()[seat], used, fallbacks


def paired_batch(game, ref, opponent, tables, key, pairs):
    """Common uniforms indexed by player decision number, isolated from deals."""
    policies = {0: ref.table, **tables}
    totals = {n: defaultdict(int) for n in policies}
    deals = random.Random(stream_seed(*key, "deal"))
    for deal_index in range(pairs):
        cards = deals.sample([0, 0, 1, 1, 2, 2], 3)
        for seat in (0, 1):
            # Draw complete arrays regardless of when a method ends the hand.
            draws = []
            for role in ("planning", "opponent"):
                rng = random.Random(stream_seed(*key, role, deal_index, seat))
                draws.append([rng.random() for _index in range(4)])
            for n, table in policies.items():
                row = totals[n]
                row["attempted"] += 1
                chips, used, fallback = play_hand(
                    game, ref, opponent, table, n, cards, seat, *draws, cap=6 * n
                )
                row["completed"] += 1
                row["chips"] += chips
                row["equivalent_rollouts"] += used
                row["fallbacks"] += fallback
    return totals
