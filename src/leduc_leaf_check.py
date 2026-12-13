"""Check the recursive solver using the joint distribution of terminal paths."""

from collections import Counter, defaultdict
from math import fsum, isclose

import leduc_calibration_pilot as pilot
import leduc_cpu_gate as gate


def verify(game, ref, opponent):
    errors = Counter()
    records = 0
    for seat in (0, 1):
        # Project terminal probability onto all earlier decision points. Full
        # support makes conditioning on the ego action equivalent to forcing it.
        outcomes = defaultdict(Counter)
        reach = Counter()
        hidden = defaultdict(Counter)
        visible = Counter()
        own_factors = {}
        stack = [(game.new_initial_state(), 1.0, 1.0, (), (), ())]
        while stack:
            state, mass, own, cards, moves, decisions = stack.pop()
            if state.is_terminal():
                payoff = state.returns()[seat]
                for info, action in decisions:
                    reach[info] += mass
                    hidden[info][cards[1-seat]] += mass
                    outcomes[info, action][payoff] += mass
                shown = moves[-1][1] != gate.ACTION_FOLD
                key = (cards[seat], cards[2] if len(cards) == 3 else None,
                       cards[1-seat] if shown else None, moves)
                visible[key] += mass
                if own_factors.setdefault(key, own) != own:
                    raise ValueError("Ego action probability depends on an unobserved card")
            elif state.is_chance_node():
                for card, p in state.chance_outcomes():
                    if p > 0:
                        stack.append((state.child(card), mass * p, own, cards + (card,), moves, decisions))
            else:
                player = state.current_player()
                info = state.information_state_string(player)
                row = (ref if player == seat else opponent).table[info]
                for a in state.legal_actions():
                    prob = row[a]
                    item = ((info, a),) if player == seat else ()
                    stack.append((state.child(a), mass * prob, own * prob if item else own,
                                  cards, moves + ((player, a),), decisions + item))

        terminal, beliefs, q, solver_reach = gate.compute_exact_reach_and_q(game, seat, ref, opponent)
        pmfs = pilot.compute_exact_payoff_pmfs(seat, beliefs, ref, opponent)
        errors["mass"] = max(errors["mass"], abs(terminal - 1), abs(fsum(visible.values()) - 1))
        if set(reach) != set(solver_reach) or len(reach) != 144:
            raise ValueError("Information sets disagree")
        for info, total in reach.items():
            errors["reach"] = max(errors["reach"], abs(total - solver_reach[info]))
            for state, posterior in beliefs[info]:
                card = state.history()[1-seat]
                errors["belief"] = max(errors["belief"], abs(posterior - hidden[info][card] / total))
            for a in q[info]:
                weights = outcomes[info, a]
                norm = fsum(weights.values())
                direct = fsum(v * p for v, p in weights.items()) / norm
                errors["Q"] = max(errors["Q"], abs(direct - q[info][a]))
                values, cdf = pmfs[info][a]
                if set(values) != set(weights):
                    raise ValueError("Payoff supports disagree")
                for v, cumulative in zip(values, cdf):
                    target = fsum(p for x, p in weights.items() if x <= v) / norm
                    errors["cdf"] = max(errors["cdf"], abs(float(cumulative) - target))
        for key, prob in visible.items():
            card, public, other, moves = key
            record = gate.VisibleGameRecord(seat, card, public, other is not None, other, moves)
            likelihood, = gate.exact_visible_game_marginal_likelihoods(game, record, [opponent])
            reconstructed = own_factors[key] * likelihood
            errors["visible_likelihood"] = max(errors["visible_likelihood"], abs(prob - reconstructed))
            if not isclose(reconstructed, prob, rel_tol=1e-11):
                raise ValueError("Visible probability mismatch")
        records += len(visible)
    if max(errors.values()) > 1e-11:
        raise ArithmeticError(dict(errors))
    return {"visible_records": records, "max_abs_error": dict(errors)}
