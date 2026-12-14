"""P2 Stage 0 CPU Preflight (0 GPU, DEVELOPMENT_ONLY).

Verifies:
1. Isolated Python/PyTorch(cu124-build)/OpenSpiel(universal_poker + liars_dice) environment
    without initializing CUDA, plus /home disk headroom and package isolation.
2. Exact tree census and rule/zero-sum checks across 6-Rank 2-Suit Leduc (universal_poker)
   and Liar's Dice(1,6), plus 3-rank/5-rank/1x3 baselines.
3. Theorem 2 zero-showdown passive recovery on 6-Rank 2-Suit Leduc (both 1,116 rank-isomorphic
   and 4,032 physical-card infosets, closed-form Sherman-Morrison inverse, extended-precision
   max error < 1e-14, kappa_2 = 11, col norm^2 = 101).
4. Liar's Dice(1,6) initial chance matrix rank-1 check + explicit distinct-response witness
   with identical observed means, plus observation/information-state tensor uniqueness check.
5. Full-tree fixed-policy projection benchmark against Stage 0 routing gates
   (<= 10 s/pass, <= 1,000,000 decision nodes, <= 512 MiB reusable terminal index).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from fractions import Fraction as F
from hashlib import sha256
from importlib.metadata import version as pkg_version
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import time

import numpy as np
import pyspiel

ROOT = Path(__file__).resolve().parents[1]
RULING = ROOT / 'docs/p2-gatekeeper-ruling.md'


def univ_poker_params(num_ranks: int, num_suits: int = 2) -> dict:
    return {
        "betting": "limit",
        "numPlayers": 2,
        "numRounds": 2,
        "blind": "1 1",
        "raiseSize": "2 4",
        "firstPlayer": "1 1",
        "maxRaises": "2 2",
        "numSuits": num_suits,
        "numRanks": num_ranks,
        "numHoleCards": 1,
        "numBoardCards": "0 1",
        "stack": "100 100",
    }


def liars_dice_params(sides: int) -> dict:
    return {
        "players": 2,
        "numdice": 1,
        "dice_sides": sides,
        "bidding_rule": "reset-face",
    }


def check_torch_cpu_only() -> dict:
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('Stage 0 requires CUDA_VISIBLE_DEVICES=""')
    import torch

    assert torch.version.cuda == '12.4' and not torch.cuda.is_initialized()
    a = torch.linspace(-1.0, 1.0, 16, device='cpu').reshape(4, 4)
    b = torch.softmax(a @ a.T, dim=-1)
    assert torch.allclose(b.sum(dim=-1), torch.ones(4, device='cpu'), atol=1e-6)
    assert not torch.cuda.is_initialized()
    return dict(installed=True, version=torch.__version__, cuda_build=torch.version.cuda,
                cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'], cpu_tensor_check_ok=True,
                cuda_initialized=torch.cuda.is_initialized())


def check_host_hygiene() -> dict:
    prefix = Path(sys.prefix).resolve()
    assert prefix == Path.home() / '.venvs/esc-a40' and sys.base_prefix == '/usr'
    assert 'include-system-site-packages = false' in (prefix / 'pyvenv.cfg').read_text().splitlines()
    assert not any('alfworld' in path.lower() for path in sys.path)
    modules = {name: Path(sys.modules[name].__file__).resolve().relative_to(prefix).as_posix()
               for name in ('torch', 'numpy', 'pyspiel')}
    free = shutil.disk_usage('/home').free
    assert free >= 10 * 2**30
    assert not Path('/tmp/pip-cache-esc').exists()
    alf_site = Path.home() / 'miniconda3/envs/alfworld-self-improve/lib/python3.10/site-packages'
    alf_ok = not (any(alf_site.glob('pyspiel*')) or (alf_site / 'open_spiel').exists()) if alf_site.exists() else True
    assert alf_ok, 'ALFWorld environment must not contain OpenSpiel'
    return dict(hostname=platform.node(), platform=platform.system(), prefix=str(prefix),
                base_prefix=sys.base_prefix, system_site_packages=False, module_paths=modules,
                home_free_bytes=free, home_free_gib=round(free / 2**30, 3), home_free_ge_10gib=True,
                pip_cache_removed=True, alfworld_env_untouched=alf_ok)


def tree_census(name: str, params: dict) -> dict:
    t0 = time.perf_counter()
    game = pyspiel.load_game(name, params)
    infos = [set(), set()]
    decision_nodes = chance_nodes = terminal_nodes = max_depth = 0
    payoffs = set()
    zero_sum_ok = True
    gt = game.get_type()
    info_shape = list(game.information_state_tensor_shape()) if gt.provides_information_state_tensor else None
    obs_shape = list(game.observation_tensor_shape()) if gt.provides_observation_tensor else None

    def dfs(st, depth: int):
        nonlocal decision_nodes, chance_nodes, terminal_nodes, max_depth, zero_sum_ok
        if st.is_terminal():
            terminal_nodes += 1
            if depth > max_depth:
                max_depth = depth
            rets = st.returns()
            if abs(rets[0] + rets[1]) > 1e-12:
                zero_sum_ok = False
            payoffs.add(float(rets[0]))
            return
        if st.is_chance_node():
            chance_nodes += 1
            for a, _ in st.chance_outcomes():
                dfs(st.child(a), depth + 1)
        else:
            decision_nodes += 1
            p = st.current_player()
            infos[p].add(st.information_state_string(p))
            for a in st.legal_actions():
                dfs(st.child(a), depth + 1)

    dfs(game.new_initial_state(), 0)
    assert zero_sum_ok, f"Non-zero-sum terminal in {name}"
    index_bytes = terminal_nodes * (max_depth * 4 + 16)
    return {
        "game": name,
        "params": params,
        "infosets_by_seat": [len(infos[0]), len(infos[1])],
        "total_infosets": len(infos[0]) + len(infos[1]),
        "decision_nodes": decision_nodes,
        "chance_nodes": chance_nodes,
        "terminal_nodes": terminal_nodes,
        "max_tree_depth": max_depth,
        "max_game_length": int(game.max_game_length()),
        "num_distinct_actions": int(game.num_distinct_actions()),
        "info_tensor_shape": info_shape,
        "obs_tensor_shape": obs_shape,
        "zero_sum_verified": zero_sum_ok,
        "payoff_values": sorted(payoffs),
        "estimated_terminal_index_mib": round(index_bytes / (1024 ** 2), 4),
        "dfs_wall_seconds": round(time.perf_counter() - t0, 4),
    }


def _run_leduc6_passive_recovery(game, avg_pol, dtype):
    """Run full-tree zero-showdown passive recovery using closed-form Theorem 2 inverses."""
    A1_inv = dtype(2) * np.ones((6, 6), dtype=dtype) - dtype(11) * np.eye(6, dtype=dtype)
    M2_inv = {}
    for b in range(6):
        mb = np.array([dtype(2 - (1 if r == b else 0)) for r in range(6)], dtype=dtype)
        d = mb / dtype(11)
        M2_inv[b] = (np.outer(np.ones(6, dtype=dtype), mb) - dtype(10) * np.eye(6, dtype=dtype)) @ np.diag(dtype(1) / d)
    P1_inv = np.ones((12, 12), dtype=dtype) - dtype(11) * np.eye(12, dtype=dtype)
    P2_inv = dtype(11) * (np.ones((11, 11), dtype=dtype) - dtype(10) * np.eye(11, dtype=dtype))

    rank_bucket = defaultdict(list)

    def collect_rank(st, pub_seq, is_r2):
        if st.is_terminal():
            return
        if st.is_chance_node():
            depth = len(st.history())
            for a, _ in st.chance_outcomes():
                collect_rank(st.child(a), pub_seq if depth < 2 else pub_seq + (("B", a // 2),), is_r2 or depth >= 2)
            return
        p = st.current_player()
        opp_rank = st.history()[p] // 2
        legal = st.legal_actions()
        raw = avg_pol.action_probabilities(st)
        row = np.zeros(3, dtype=dtype)
        for a in legal:
            row[a] = dtype(0.95) * dtype(raw.get(a, 0.0)) + dtype(0.05) / dtype(len(legal))
        rank_bucket[((p, pub_seq, is_r2), opp_rank)].append(row)
        for a in legal:
            collect_rank(st.child(a), pub_seq + (("A", a),), is_r2)

    collect_rank(game.new_initial_state(), (), False)
    rank_policy = {k: np.mean(v, axis=0) for k, v in rank_bucket.items()}

    rank_groups = defaultdict(lambda: np.zeros((6, 3), dtype=dtype))
    phys_groups = defaultdict(lambda: np.zeros((12, 3), dtype=dtype))
    phys_truth = {}

    def walk(st, w_rank, w_phys, actor, pub_r, pub_p, board_c):
        if st.is_terminal():
            return
        if st.is_chance_node():
            depth = len(st.history())
            outs = st.chance_outcomes()
            pc = dtype(1) / dtype(len(outs))
            for a, _ in outs:
                if depth < 2:
                    walk(st.child(a), w_rank * pc, w_phys * pc, actor, pub_r, pub_p, board_c)
                else:
                    walk(
                        st.child(a), w_rank * pc, w_phys * pc, actor,
                        pub_r + (("B", a // 2),), pub_p + (("B", a),), a,
                    )
            return
        legal = st.legal_actions()
        if st.current_player() != actor:
            # Uniform logger factor divides out identically across all own-card rows
            for a in legal:
                walk(st.child(a), w_rank, w_phys, actor, pub_r + (("A", a),), pub_p + (("A", a),), board_c)
            return
        h = st.history()
        own_c, opp_c = h[1 - actor], h[actor]
        own_r, opp_r = own_c // 2, opp_c // 2
        is_r2 = board_c is not None
        rkey, pkey = (actor, pub_r, is_r2), (actor, pub_p, board_c)
        r_row = rank_policy[(rkey, opp_r)]
        raw = avg_pol.action_probabilities(st)
        p_row = np.zeros(3, dtype=dtype)
        for a in legal:
            p_row[a] = dtype(0.95) * dtype(raw.get(a, 0.0)) + dtype(0.05) / dtype(len(legal))
        phys_truth[(pkey, opp_c)] = p_row
        for a in legal:
            rank_groups[rkey][own_r, a] += w_rank * r_row[a] * dtype(6)
            phys_groups[pkey][own_c, a] += w_phys * p_row[a] * dtype(12)
            walk(
                st.child(a), w_rank * r_row[a], w_phys * p_row[a], actor,
                pub_r + (("A", a),), pub_p + (("A", a),), board_c,
            )

    for actor in (0, 1):
        walk(game.new_initial_state(), dtype(1), dtype(1), actor, (), (), None)

    rank_errs = [[], []]
    for (actor, pub_r, is_r2), y in rank_groups.items():
        inv = M2_inv[next(v for t, v in pub_r if t == "B")] if is_r2 else A1_inv
        flows = inv @ y
        est = flows / flows.sum(axis=1, keepdims=True)
        for j in range(6):
            rank_errs[int(is_r2)].append(float(np.max(np.abs(est[j] - rank_policy[((actor, pub_r, is_r2), j)]))))

    phys_errs = [[], []]
    for (actor, pub_p, board_c), y in phys_groups.items():
        if board_c is not None:
            act = [c for c in range(12) if c != board_c]
            flows = P2_inv @ y[act]
            est = flows / flows.sum(axis=1, keepdims=True)
            for idx_c, j in enumerate(act):
                phys_errs[1].append(float(np.max(np.abs(est[idx_c] - phys_truth[((actor, pub_p, board_c), j)]))))
        else:
            flows = P1_inv @ y
            est = flows / flows.sum(axis=1, keepdims=True)
            for j in range(12):
                phys_errs[0].append(float(np.max(np.abs(est[j] - phys_truth[((actor, pub_p, None), j)]))))

    assert len(rank_errs[0]) == 36 and len(rank_errs[1]) == 1080
    assert len(phys_errs[0]) == 72 and len(phys_errs[1]) == 3960
    return {
        "rank_max_errors": {"round_1": max(rank_errs[0]), "round_2": max(rank_errs[1])},
        "physical_max_errors": {"round_1": max(phys_errs[0]), "round_2": max(phys_errs[1])},
    }


def verify_6rank_leduc_rules_and_theorem2() -> dict:
    """Verify showdown rules, exact Theorem 2 zero-showdown passive recovery,
    and fixed-policy full-tree projection benchmark on 6-Rank 2-Suit Leduc.
    """
    t0 = time.perf_counter()
    game = pyspiel.load_game("universal_poker", univ_poker_params(6, 2))

    # 1. Showdown rules (pair > high card, split pot on tie, zero-sum) & exact chance matrices
    phys_r1 = np.zeros((12, 12), dtype=float)
    rank_r1 = np.zeros((6, 6), dtype=float)
    rank_r2 = np.zeros((6, 6, 6), dtype=float)
    showdown_cases = 0

    s0 = game.new_initial_state()
    for c0, p0 in s0.chance_outcomes():
        s1 = s0.child(c0)
        for c1, p1 in s1.chance_outcomes():
            phys_r1[c0, c1] = p1
            rank_r1[c0 // 2, c1 // 2] += p0 * p1 * 6.0
            sb = s1.child(c1).child(1).child(1)
            for cb, pb in sb.chance_outcomes():
                rank_r2[cb // 2, c0 // 2, c1 // 2] += p0 * p1 * pb * 6.0
                term = sb.child(cb).child(1).child(1)
                assert term.is_terminal()
                r0, r1 = term.returns()
                assert r0 + r1 == 0.0
                rk0, rk1, rkb = c0 // 2, c1 // 2, cb // 2
                pair0, pair1 = (rk0 == rkb), (rk1 == rkb)
                if pair0 != pair1:
                    expected = 1.0 if pair0 else -1.0
                elif rk0 != rk1:
                    expected = 1.0 if rk0 > rk1 else -1.0
                else:
                    expected = 0.0
                assert r0 == expected, f"Showdown mismatch for {(c0, c1, cb)}: got {r0} != {expected}"
                showdown_cases += 1
    assert showdown_cases == 12 * 11 * 10

    # 2. Exact rational Sherman-Morrison checks: kappa_2 = 11, squared col norm = 101 (rank) / 111 (phys)
    m6 = [2] * 6
    A_r1_ex = np.array([[F(m6[j] - (1 if i == j else 0), 11) for j in range(6)] for i in range(6)], dtype=object)
    A_r1_inv = np.array([[F(m6[j] - (11 if i == j else 0)) for j in range(6)] for i in range(6)], dtype=object)
    assert np.array_equal(A_r1_ex @ A_r1_inv, np.eye(6, dtype=int))
    assert np.allclose(rank_r1, A_r1_ex.astype(float), atol=1e-15)
    assert all(int(sum(x * x for x in A_r1_inv[:, j])) == 101 for j in range(6))

    m6_b0 = [1, 2, 2, 2, 2, 2]
    d_ex = np.array([F(2 - (1 if i == 0 else 0), 11) for i in range(6)], dtype=object)
    A_r2_ex = np.array([[F(m6_b0[j] - (1 if i == j else 0), 10) for j in range(6)] for i in range(6)], dtype=object)
    A_r2_inv = np.array([[F(m6_b0[j] - (10 if i == j else 0)) for j in range(6)] for i in range(6)], dtype=object)
    assert np.array_equal(A_r2_ex @ A_r2_inv, np.eye(6, dtype=int))
    M_b0_ex = np.diag(d_ex) @ A_r2_ex
    assert np.allclose(rank_r2[0], M_b0_ex.astype(float), atol=1e-15)
    M_b0_inv = A_r2_inv @ np.diag([1 / x for x in d_ex])
    assert np.array_equal(M_b0_ex @ M_b0_inv, np.eye(6, dtype=int))

    phys_r1_inv = np.ones((12, 12), dtype=int) - 11 * np.eye(12, dtype=int)
    assert np.allclose(phys_r1, (np.ones((12, 12)) - np.eye(12)) / 11.0, atol=1e-15)
    assert all(int(np.sum(phys_r1_inv[:, j] ** 2)) == 111 for j in range(12))

    # 3. Train 10,000-iter MCCFR (seed 1, 5% smoothing)
    t_mccfr = time.perf_counter()
    solver = pyspiel.ExternalSamplingMCCFRSolver(game, 1)
    for _ in range(10000):
        solver.run_iteration()
    avg_pol = solver.average_policy()
    mccfr_dt = time.perf_counter() - t_mccfr

    # 4. Run closed-form passive recovery in float64 AND extended precision (longdouble)
    rec_f64 = _run_leduc6_passive_recovery(game, avg_pol, np.float64)
    rec_ext = _run_leduc6_passive_recovery(game, avg_pol, np.longdouble)
    assert max(rec_f64["rank_max_errors"].values()) < 1e-12
    assert max(rec_f64["physical_max_errors"].values()) < 1e-12
    assert max(rec_ext["rank_max_errors"].values()) < 1e-14
    assert max(rec_ext["physical_max_errors"].values()) < 1e-14

    # 5. Fixed-policy exact full-tree projection timing
    t_proj = time.perf_counter()
    mass = 0.0
    ev0 = 0.0

    def project(st, prob):
        nonlocal mass, ev0
        if st.is_terminal():
            mass += prob
            ev0 += prob * st.returns()[0]
            return
        if st.is_chance_node():
            for a, pc in st.chance_outcomes():
                project(st.child(a), prob * pc)
        else:
            raw = avg_pol.action_probabilities(st)
            legal = st.legal_actions()
            for a in legal:
                pa = 0.95 * raw.get(a, 0.0) + 0.05 / len(legal)
                project(st.child(a), prob * pa)

    project(game.new_initial_state(), 1.0)
    proj_dt = time.perf_counter() - t_proj
    assert abs(mass - 1.0) < 1e-12

    return {
        "showdown_cases_verified": showdown_cases,
        "rank_isomorphic_sets": {"round_1": 36, "round_2": 1080, "total": 1116},
        "physical_12card_sets": {"round_1": 72, "round_2": 3960, "total": 4032},
        "recovery_float64": rec_f64,
        "recovery_longdouble": rec_ext,
        "longdouble_bits": int(np.finfo(np.longdouble).nmant + 1),
        "kappa2": {
            "rank_r1": round(float(np.linalg.cond(rank_r1)), 8),
            "rank_r2_conditional": round(float(np.linalg.cond(A_r2_ex.astype(float))), 8),
            "rank_r2_joint": round(float(np.linalg.cond(rank_r2[0])), 8),
            "physical_r1": 11.0,
            "physical_r2_conditional": 10.0,
        },
        "inverse_col_norm_sq": {"rank_r1": 101, "physical_r1": 111},
        "inverse_inf_norm": {
            "rank_r1": int(max(sum(abs(x) for x in row) for row in A_r1_inv)),
            "rank_r2_joint": int(max(sum(abs(x) for x in row) for row in M_b0_inv)),
            "physical_r1": int(np.max(np.sum(np.abs(phys_r1_inv), axis=1))),
            "physical_r2_joint": int(np.max(np.sum(np.abs(11 * (np.ones((11, 11), dtype=int) - 10 * np.eye(11, dtype=int))), axis=1))),
        },
        "mccfr_10k_wall_seconds": round(mccfr_dt, 4),
        "exact_projection_mass": round(mass, 15),
        "exact_projection_ev0": round(ev0, 8),
        "exact_projection_wall_seconds": round(proj_dt, 4),
        "wall_seconds": round(time.perf_counter() - t0, 4),
    }


def verify_liars_dice_1x6() -> dict:
    """Verify Liar's Dice(1,6) initial chance rank-1 channel, distinct-response witness,
    prefix tensor encodings, and fixed-policy exact projection timing.
    """
    t0 = time.perf_counter()
    game = pyspiel.load_game("liars_dice", liars_dice_params(6))

    s0 = game.new_initial_state()
    mat = np.zeros((6, 6), dtype=float)
    for d0, _ in s0.chance_outcomes():
        s1 = s0.child(d0)
        for d1, p1 in s1.chance_outcomes():
            mat[d0, d1] = p1
    sv = np.linalg.svd(mat, compute_uv=False)
    rank = int(np.linalg.matrix_rank(mat))
    assert rank == 1 and np.allclose(mat, np.full((6, 6), 1.0 / 6.0), atol=1e-15)

    theta_a = np.array([0.2, 0.2, 0.2, 0.8, 0.8, 0.8])
    theta_b = np.array([0.8, 0.8, 0.8, 0.2, 0.2, 0.2])
    obs_a, obs_b = mat @ theta_a, mat @ theta_b
    max_obs_diff = float(np.max(np.abs(obs_a - obs_b)))
    assert max_obs_diff < 1e-15 and abs(float(np.max(np.abs(theta_a - theta_b))) - 0.6) < 1e-12

    info_tensor_to_str: dict[tuple[int, tuple[float, ...]], set[str]] = defaultdict(set)
    obs_tensor_to_str: dict[tuple[int, tuple[float, ...]], set[str]] = defaultdict(set)
    visited_infos: set[tuple[int, str]] = set()
    tensor_dims_ok = True

    def check_tensors(st):
        nonlocal tensor_dims_ok
        if st.is_terminal():
            return
        if st.is_chance_node():
            for a, _ in st.chance_outcomes():
                check_tensors(st.child(a))
            return
        p = st.current_player()
        istr = st.information_state_string(p)
        key = (p, istr)
        if key not in visited_infos:
            visited_infos.add(key)
            it = tuple(st.information_state_tensor(p))
            ot = tuple(st.observation_tensor(p))
            if len(it) != 21 or len(ot) != 21:
                tensor_dims_ok = False
            info_tensor_to_str[(p, it)].add(istr)
            obs_tensor_to_str[(p, ot)].add(istr)
        for a in st.legal_actions():
            check_tensors(st.child(a))

    check_tensors(game.new_initial_state())
    assert tensor_dims_ok and len(visited_infos) == 24576
    info_collisions = sum(1 for v in info_tensor_to_str.values() if len(v) > 1)
    obs_collisions = sum(1 for v in obs_tensor_to_str.values() if len(v) > 1)

    t_mccfr = time.perf_counter()
    solver = pyspiel.ExternalSamplingMCCFRSolver(game, 1)
    for _ in range(1000):
        solver.run_iteration()
    avg_pol = solver.average_policy()
    mccfr_dt = time.perf_counter() - t_mccfr

    t_proj = time.perf_counter()
    mass = 0.0
    ev0 = 0.0

    def project(st, prob):
        nonlocal mass, ev0
        if st.is_terminal():
            mass += prob
            ev0 += prob * st.returns()[0]
            return
        if st.is_chance_node():
            for a, pc in st.chance_outcomes():
                project(st.child(a), prob * pc)
        else:
            raw = avg_pol.action_probabilities(st)
            legal = st.legal_actions()
            for a in legal:
                pa = 0.95 * raw.get(a, 0.0) + 0.05 / len(legal)
                project(st.child(a), prob * pa)

    project(game.new_initial_state(), 1.0)
    proj_dt = time.perf_counter() - t_proj
    assert abs(mass - 1.0) < 1e-12

    return {
        "chance_matrix_rank": rank,
        "singular_values": [round(float(x), 12) for x in sv],
        "rank1_scope": "initial_chance_mixing_channel_only",
        "distinct_response_witness": {
            "theta_a": theta_a.tolist(),
            "theta_b": theta_b.tolist(),
            "observed_mean_a": [round(float(x), 12) for x in obs_a],
            "observed_mean_b": [round(float(x), 12) for x in obs_b],
            "max_observed_diff": max_obs_diff,
        },
        "tensor_encoding_check": {
            "visited_infosets": len(visited_infos),
            "info_tensor_dim": 21,
            "obs_tensor_dim": 21,
            "unique_info_tensors": len(info_tensor_to_str),
            "unique_obs_tensors": len(obs_tensor_to_str),
            "info_tensor_collisions": info_collisions,
            "obs_tensor_collisions": obs_collisions,
        },
        "mccfr_1k_wall_seconds": round(mccfr_dt, 4),
        "exact_projection_mass": round(mass, 15),
        "exact_projection_ev0": round(ev0, 8),
        "exact_projection_wall_seconds": round(proj_dt, 4),
        "wall_seconds": round(time.perf_counter() - t0, 4),
    }


def evaluate_routing_gate(census_entry: dict, proj_wall_seconds: float) -> dict:
    pass_time = proj_wall_seconds <= 10.0
    pass_dec = census_entry["decision_nodes"] <= 1_000_000
    pass_mem = census_entry["estimated_terminal_index_mib"] <= 512.0
    return {
        "proj_wall_seconds": proj_wall_seconds,
        "decision_nodes": census_entry["decision_nodes"],
        "estimated_terminal_index_mib": census_entry["estimated_terminal_index_mib"],
        "passes_all_three": pass_time and pass_dec and pass_mem,
        "selected_evaluator": "cpu_exact_projection" if (pass_time and pass_dec and pass_mem) else "gpu_paired_rollout",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None, help="JSON receipt output path")
    args = parser.parse_args()

    t_start = time.perf_counter()
    cpu_start = time.process_time()

    torch_info = check_torch_cpu_only()
    host_info = check_host_hygiene()
    env_info = {
        **host_info,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "open_spiel": pkg_version("open_spiel"),
        "torch": torch_info,
    }

    census = {
        "leduc_iso_3r2s": tree_census("leduc_poker", {"players": 2, "suit_isomorphism": True}),
        "leduc_raw_3r2s": tree_census("leduc_poker", {"players": 2, "suit_isomorphism": False}),
        "univ_3r2s": tree_census("universal_poker", univ_poker_params(3, 2)),
        "univ_5r2s": tree_census("universal_poker", univ_poker_params(5, 2)),
        "univ_6r2s": tree_census("universal_poker", univ_poker_params(6, 2)),
        "liars_dice_1x3": tree_census("liars_dice", liars_dice_params(3)),
        "liars_dice_1x6": tree_census("liars_dice", liars_dice_params(6)),
    }
    assert census["leduc_raw_3r2s"]["total_infosets"] == census["univ_3r2s"]["total_infosets"] == 936
    assert census["leduc_raw_3r2s"]["decision_nodes"] == census["univ_3r2s"]["decision_nodes"] == 3780
    assert census["leduc_raw_3r2s"]["terminal_nodes"] == census["univ_3r2s"]["terminal_nodes"] == 5520

    leduc6 = verify_6rank_leduc_rules_and_theorem2()
    dice6 = verify_liars_dice_1x6()

    routing = {
        "univ_6r2s": evaluate_routing_gate(census["univ_6r2s"], leduc6["exact_projection_wall_seconds"]),
        "liars_dice_1x6": evaluate_routing_gate(census["liars_dice_1x6"], dice6["exact_projection_wall_seconds"]),
    }

    wall_total = round(time.perf_counter() - t_start, 4)
    cpu_total = round(time.process_time() - cpu_start, 6)
    assert wall_total < 900.0, f"Stage 0 exceeded 900s budget: {wall_total}s"

    receipt = {
        "status": "DEVELOPMENT_ONLY",
        "stage": "P2_STAGE0_CPU_PREFLIGHT",
        "sealed_opponents_touched": False,
        "gpu_used": False,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ruling_sha256": sha256(RULING.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "source_sha256": sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "env": env_info,
        "tree_census": census,
        "leduc_6rank_theorem2_recovery": leduc6,
        "liars_dice_1x6_channel": dice6,
        "evaluator_routing": routing,
        "cpu_seconds": cpu_total,
        "wall_seconds": wall_total,
    }

    payload = (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode("utf-8")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes(payload)

    print(json.dumps({
        "receipt_sha256": sha256(payload).hexdigest(),
        "univ_6r2s_infosets": census["univ_6r2s"]["total_infosets"],
        "univ_6r2s_recovery_f64": leduc6["recovery_float64"],
        "univ_6r2s_recovery_longdouble": leduc6["recovery_longdouble"],
        "liars_dice_1x6_infosets": census["liars_dice_1x6"]["total_infosets"],
        "liars_dice_1x6_tensor_collisions": {
            "info": dice6["tensor_encoding_check"]["info_tensor_collisions"],
            "obs": dice6["tensor_encoding_check"]["obs_tensor_collisions"],
        },
        "evaluator_routing": {k: v["selected_evaluator"] for k, v in routing.items()},
        "cpu_seconds": cpu_total,
        "wall_seconds": wall_total,
    }, indent=2))


if __name__ == "__main__":
    main()
