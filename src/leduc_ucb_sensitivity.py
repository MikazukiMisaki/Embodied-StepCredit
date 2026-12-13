"""Development-only Root-UCB1 check conditional on the rehearsal MAP frequencies."""

import json
import time
from pathlib import Path

import numpy as np
import pyspiel

import leduc_calibration_pilot as pilot
import leduc_closed_loop as loop
import leduc_cpu_gate as gate
import leduc_flat_mc_audit as flat


INPUT = Path(__file__).resolve().parents[1] / "results/rehearsal_v1_2026-12-13/receipt.json"
REPEATS = 256


def simulate(values, cdfs, true_q, uniforms, order):
    """Run all independent state/repetition pairs in parallel for a given action count."""
    rows = np.arange(len(order))
    k = order.shape[1]
    counts = np.zeros_like(order)
    sums = np.zeros_like(order, dtype=float)
    regrets = []
    for t in range(1, max(flat.BUDGETS) + 1):
        if t <= k:
            action = order[:, t-1]
        else:
            scores = (sums / counts + 13) / 26 + 0.5 * np.sqrt(np.log(t) / counts)
            action = order[rows, scores[rows[:, None], order].argmax(axis=1)]
        u = uniforms[t-1]
        # Each row has an independent uniform at every step. The CDF is
        # padded with ones so different action supports can share an array.
        index = (cdfs[rows, action] < u[:, None]).sum(axis=1)
        sums[rows, action] += values[rows, action, index]
        counts[rows, action] += 1
        if t in flat.BUDGETS:
            means = sums / counts
            choice = order[rows, means[rows[:, None], order].argmax(axis=1)]
            regrets.append(true_q.max(axis=1) - true_q[rows, choice])
    return np.array(regrets)


def arrays(pmfs, infos, k):
    size = max(len(vals) for info in infos for vals, _ in pmfs[info].values())
    vals = np.zeros((len(infos), k, size))
    cdfs = np.ones_like(vals)
    for i, info in enumerate(infos):
        for j, action in enumerate(sorted(pmfs[info])):
            v, c = pmfs[info][action]
            vals[i, j, :len(v)] = v
            cdfs[i, j, :len(c)] = c
    return vals, cdfs


def compare(game, ref, opponent, fitted, key):
    scores = np.zeros((2, len(flat.BUDGETS), REPEATS))
    for seat in (0, 1):
        _, beliefs, q, reach = gate.compute_exact_reach_and_q(game, seat, ref, opponent)
        _, estimate, _, _ = gate.compute_exact_reach_and_q(game, seat, ref, fitted)
        cells = [pilot.compute_exact_payoff_pmfs(seat, b, ref, policy)
                 for b, policy in ((beliefs, opponent), (estimate, fitted))]
        for k in (2, 3):
            infos = sorted(i for i in q if len(q[i]) == k)
            weight = np.array([reach[i] for i in infos]) / (2 * sum(reach.values()))
            truth = np.array([[q[i][a] for a in sorted(q[i])] for i in infos])
            inputs = [arrays(pmfs, infos, k) for pmfs in cells]
            rng = np.random.default_rng(loop.stream_seed("ucb-dev-v1", key, seat, k))
            for start in range(0, REPEATS, 32):
                r = min(32, REPEATS - start)
                n = r * len(infos)
                order = rng.permuted(np.tile(np.arange(k), (n, 1)), axis=1)
                uniforms = rng.random((max(flat.BUDGETS), n))
                for c, (v, p) in enumerate(inputs):
                    regrets = simulate(v.repeat(r, axis=0), p.repeat(r, axis=0),
                                       truth.repeat(r, axis=0), uniforms, order)
                    scores[c, :, start:start+r] += np.einsum("bir,i->br", regrets.reshape(3, -1, r), weight)
    return scores


def summary(scores):
    d = scores[:, -1] - scores[:, 0]
    h = d[1] - d[0]
    return {"R00": scores[0].mean(axis=1).tolist(), "R11": scores[1].mean(axis=1).tolist(),
            "D11": float(d[1].mean()), "H": float(h.mean()),
            "H_mc_se": float(h.std(ddof=1) / np.sqrt(len(h))), "H_replicates": h.tolist()}


def run():
    """Evaluate Root-UCB1 on the seven development opponents, conditional on recorded fits."""
    start = time.process_time()
    data = json.loads(INPUT.read_bytes())
    if data["status"] != "DEVELOPMENT_ONLY" or data["sealed_opponents_touched"] is not False:
        raise ValueError("Expected rehearsal data")
    game = pyspiel.load_game("leduc_poker", {"players": 2, "suit_isomorphism": True})
    library, opponents = flat.pilot_policies(game, gate.enumerate_game_structure(game)[1])
    if data["library_sha256"] != {k: p.sha256() for k, p in library.items()}:
        raise ValueError("Library drift")
    results = {}
    for name, opponent in opponents.items():
        row = data["opponents"][name]
        if row["policy_sha256"] != opponent.sha256():
            raise ValueError("Opponent drift")
        results[name] = sum(
            count / data["batches"] * compare(game, library["self_ref"], opponent, library[m], [name, m])
            for m, count in row["map_counts"].items()
        )
        if name in library and not np.array_equal(results[name][0], results[name][1]):
            raise ValueError("UCB matched control failed")
    groups = data["primary_panel"]["family_members"]
    panel = np.mean([np.mean([results[n] for n in names], axis=0) for names in groups.values()], axis=0)
    inputs = [__file__, loop.__file__, pilot.__file__, flat.__file__, gate.__file__, INPUT]
    return {
        "status": "DEVELOPMENT_ONLY", "sealed_opponents_touched": False,
        "numpy": np.__version__, "open_spiel": pyspiel.__version__,
        "sha256_lf": {Path(p).name: flat.sha256_lf(p) for p in inputs},
        "budgets": flat.BUDGETS, "repeats": REPEATS, "exploration_constant": 0.5,
        "panel": summary(panel), "opponents": {name: summary(s) for name, s in results.items()},
        "cpu_seconds": time.process_time() - start,
    }


if __name__ == "__main__":
    flat.write_receipt(run)
