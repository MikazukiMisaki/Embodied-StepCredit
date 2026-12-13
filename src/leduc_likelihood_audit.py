"""Check the reported likelihood and decision rankings on public development policies."""

import json
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pyspiel

import leduc_cpu_gate as gate
import leduc_flat_mc_audit as flat


GATE = flat.PILOT.parent / "cpu_gate_2026-12-13.json"
REHEARSAL = flat.PILOT.parent / "rehearsal_v1_2026-12-13/receipt.json"


def visible_mass(game, seat, ref, policy):
    """Sum complete terminal paths projecting to the same observable hand."""
    result = Counter()
    stack = [(game.new_initial_state(), 1.0, (), ())]
    while stack:
        state, mass, cards, moves = stack.pop()
        if state.is_terminal():
            other = None if moves[-1][1] == gate.ACTION_FOLD else cards[1 - seat]
            result[cards[seat], cards[2:], other, moves] += mass
        elif state.is_chance_node():
            for a, p in state.chance_outcomes():
                if p > 0:
                    stack.append((state.child(a), mass * p, cards + (a,), moves))
        else:
            player = state.current_player()
            row = (ref if player == seat else policy).table[state.information_state_string(player)]
            for a in state.legal_actions():
                stack.append((state.child(a), mass * row[a], cards, moves + ((player, a),)))
    if min(result.values()) <= 0 or abs(math.fsum(result.values()) - 1) > 1e-12:
        raise ArithmeticError("Invalid visible hand distribution")
    return result


def population_kl(truth, candidate):
    if truth.keys() != candidate.keys():
        raise ValueError("Different observation support")
    return math.fsum(p * math.log(p / candidate[h]) for h, p in truth.items())


def replay(game, ref, opponent, models, index):
    tails = []
    for batch in range(8):
        rng = random.Random(20261213 + index * 10000 + batch * 100)
        log_likelihood = [0.0] * len(models)
        for hand in range(1, 257):
            rec = gate.simulate_visible_game(game, hand % 2, ref, opponent, rng)
            for j, lik in enumerate(gate.exact_visible_game_marginal_likelihoods(game, rec, models)):
                log_likelihood[j] += math.log(lik)
        best, second = sorted(log_likelihood, reverse=True)[:2]
        winner = log_likelihood.index(best)
        odds = math.fsum(math.exp(ll - best) for j, ll in enumerate(log_likelihood) if j != winner)
        tails.append({"map": models[winner].name, "log_margin": best - second,
                      "posterior_mass_outside_map": odds / (1 + odds)})
    return tails


def audit():
    """Enumerate visible-hand KL and compare with exact and finite-budget risks."""
    original = json.loads(GATE.read_bytes())
    observed = original["cpu_entropy_gate"]["opponents"]
    rehearsal = json.loads(REHEARSAL.read_bytes())
    if rehearsal["status"] != "DEVELOPMENT_ONLY" or rehearsal["sealed_opponents_touched"] is not False:
        raise ValueError("Expected public rehearsal")
    game = pyspiel.load_game("leduc_poker", {"players": 2, "suit_isomorphism": True})
    _, legal, violations = gate.enumerate_game_structure(game)
    if violations or len(legal) != 288:
        raise ValueError("Unexpected game structure")
    lib, dev = flat.pilot_policies(game, legal)
    ref = lib["self_ref"]
    handcrafted = dev["dev_handcrafted_v1"]
    for pol in (ref, handcrafted):
        if pol.sha256() != original["provenance"]["policy_hashes"][pol.name]:
            raise ValueError("Original policy differs")
    if list(lib) != original["cpu_entropy_gate"]["library_models_K4"]:
        raise ValueError("Model library changed")
    slack = gate.extract_policy_table(
        "slack_mix", legal, fn=lambda i, actions: {
            a: sum(m.table[i][a] for m in lib.values()) / len(lib) for a in actions
        },
    )
    models = {**lib, slack.name: slack}
    distributions = {n: [visible_mass(game, s, ref, pol) for s in (0, 1)] for n, pol in models.items()}
    margins = {}
    for name, model in models.items():
        gaps = []
        for seat in (0, 1):
            _, _, q, _ = gate.compute_exact_reach_and_q(game, seat, ref, model)
            for row in q.values():
                top, second = sorted(row.values(), reverse=True)[:2]
                gaps.append(top - second)
        margins[name] = min(gaps)

    opponents = {k: dev[k] for k in ("cfr_temp_0.5", "cfr_temp_2.0")}
    for seed in range(101, 106):
        solver = pyspiel.ExternalSamplingMCCFRSolver(game, seed)
        for _ in range(10000):
            solver.run_iteration()
        name = f"mccfr_{seed}"
        opponents[name] = gate.extract_policy_table(name, legal, solver.average_policy(), mix_eps=0.05)
    opponents["handcrafted"] = handcrafted
    if list(opponents) != list(observed):
        raise ValueError("Original opponent order changed")
    results = {}
    for name, opponent in opponents.items():
        truth = [visible_mass(game, s, ref, opponent) for s in (0, 1)]
        kl = {m: sum(population_kl(p, q) for p, q in zip(truth, dist)) / 2
              for m, dist in distributions.items()}
        greedy = {}
        for m, policy in models.items():
            greedy[m] = gate.eval_exact_misranking_and_regret(game, ref, opponent, policy)["exact_regret_chips_per_decision"]
            archived = observed[name]["per_library_model_exact_diagnostic"][m]["exact_regret_chips_per_decision"]
            if abs(greedy[m] - archived) > 5.01e-7:
                raise ValueError(f"Regret mismatch for {name}, {m}")
        results[name] = {
            "policy_sha256": opponent.sha256(), "visible_outcomes_per_seat": list(map(len, truth)),
            "visible_KL_nats_per_hand": kl, "greedy_regret": greedy,
            "K4_kl_order": sorted(lib, key=kl.get), "K4_greedy_order": sorted(lib, key=greedy.get),
        }

    hand = results["handcrafted"]
    hand["K4_replay_T256"] = replay(game, ref, handcrafted, list(lib.values()), list(opponents).index("handcrafted"))
    hand["K5_replay_T256"] = replay(game, ref, handcrafted, list(models.values()), list(opponents).index("handcrafted"))
    for k, source in ((4, "standard_bayes_K4"), (5, "slack_convex_mix_K5")):
        counts = Counter(x["map"] for x in hand[f"K{k}_replay_T256"])
        if counts != observed["handcrafted"][source]["256"]["map_model_counts"]:
            raise ValueError("Batch replay mismatch")
    hand["finite_regret"] = {}
    for m, policy in models.items():
        curves = flat.four_cells(game, ref, handcrafted, policy)["R"]["11"]
        if m in lib:
            archived = rehearsal["opponents"]["dev_handcrafted_v1"]["cells_by_model"][m]["R"]["11"]
            if {str(n): v for n, v in curves.items()} != archived:
                raise ValueError("Finite-budget replay mismatch")
        hand["finite_regret"][m] = curves
    sources = [__file__, gate.__file__, flat.__file__, flat.pilot.__file__, GATE, REHEARSAL]
    return {
        "status": "DEVELOPMENT_ONLY", "sealed_opponents_touched": False,
        "open_spiel": pyspiel.__version__, "numpy": np.__version__,
        "sha256_lf": {Path(p).name: flat.sha256_lf(p) for p in sources},
        "policy_sha256": {m: p.sha256() for m, p in models.items()},
        "minimum_model_Q_gap": margins, "opponents": results,
    }


if __name__ == "__main__":
    flat.write_receipt(audit)
