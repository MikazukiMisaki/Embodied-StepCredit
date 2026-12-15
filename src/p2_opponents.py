"""Fixed CPU part of the P2 development pool. All rows use CompiledTree order."""
from __future__ import annotations

from hashlib import sha256
import json
from typing import Any

import numpy as np
import pyspiel

from src.p2_stage1_engine import (
    FULL_DEV_SEEDS, CompiledTree, apply_legal_smoothing, compile_tree, domain_seed, load_p2_game,
)

RULES = {
    "univ_6r2s": ("slow_play_pair", "polarized", "call_biased", "tempo"),
    "liars_dice_1x6": ("conservative_bid", "jump_bid", "early_challenge", "late_challenge"),
}
NFSP_SEEDS = FULL_DEV_SEEDS[:5]
MCCFR_ITERS = 10_000
CFR_PLUS_ITERS = 1_000
SMOOTHING = 0.05
RAW_KEYS = ("avg_mccfr_1", "avg_mccfr_2", "avg_cfr_plus")


def cpu_specs(game_key: str) -> list[dict[str, Any]]:
    """The first five slots are reserved. CFR+ is deterministic, with one shared mean."""
    names = ("mccfr_1", "mccfr_2", "cfr_plus_tau_0.6", "cfr_plus_tau_1.8", *RULES[game_key], "uniform")
    specs = []
    for j, (name, seed) in enumerate(zip(names, FULL_DEV_SEEDS[5:])):
        stream = domain_seed("dev", game_key, seed, 0, "opponent")
        spec = dict(name=name, seed=seed, domain_seed=stream, smoothing=SMOOTHING)
        if j < 2:
            # pyspiel takes a signed C++ int, not a uint64.
            spec.update(family="external_sampling_mccfr", iterations=MCCFR_ITERS,
                        solver_seed=stream % (2**31 - 1), average="SIMPLE", source=RAW_KEYS[j])
        elif j < 4:
            spec.update(family="cfr_plus", iterations=CFR_PLUS_ITERS, tau=(0.6, 1.8)[j - 2],
                        source=RAW_KEYS[2])
        elif j < 8:
            # Split-specific odds in [8,16). Only the visible row drives the preferred action.
            spec.update(family="rule", preference_odds=8.0 + 8.0 * np.random.default_rng(stream).random())
        else:
            spec.update(family="uniform", smoothing=0.0, public_control=True)
        specs.append(spec)
    return specs


def table_sha256(table: np.ndarray) -> str:
    """Behavior only: never salt with a name or seed that could hide duplicates."""
    return sha256(np.asarray(table, dtype="<f8").tobytes(order="C")).hexdigest()


def layout_sha256(tree: CompiledTree) -> str:
    h = sha256(json.dumps(tree.info_keys, separators=(",", ":")).encode())
    h.update(tree.legal_masks.tobytes())
    return h.hexdigest()


def check_policy(tree: CompiledTree, policy: np.ndarray, *, full_support: bool = False) -> None:
    legal = tree.legal_masks
    if policy.shape != legal.shape or not np.isfinite(policy).all():
        raise ValueError("Incomplete or non-finite policy")
    if np.any(policy < 0) or np.any(policy[~legal] != 0):
        raise ValueError("Negative probability or illegal action")
    if np.max(np.abs(policy.sum(axis=1) - 1.0)) > 1e-12:
        raise ValueError("Unnormalized policy row")
    if full_support and np.any(policy[legal] <= 0):
        raise ValueError("Missing legal support")


def _average_table(tree: CompiledTree, game, solver) -> np.ndarray:
    # MCCFR uses the State overload, including uniform fallback at unseen rows.
    avg = solver.average_policy()
    table = np.zeros_like(tree.legal_masks, dtype=np.float64)
    seen = set()
    stack = [game.new_initial_state()]
    while stack:
        state = stack.pop()
        if state.is_terminal():
            continue
        if not state.is_chance_node():
            key = (state.current_player(), state.information_state_string())
            if key not in seen:
                seen.add(key)
                i = tree.info_to_idx[key]
                for a, prob in avg.action_probabilities(state).items():
                    table[i, a] = prob
        stack.extend(state.child(a) for a in state.legal_actions())
    check_policy(tree, table)
    return table


def train_averages(tree: CompiledTree, *, mccfr_iters: int = MCCFR_ITERS,
                   cfr_plus_iters: int = CFR_PLUS_ITERS) -> dict[str, np.ndarray]:
    """Iteration overrides are for smoke tests only. The freezer uses the fixed defaults."""
    game = load_p2_game(tree.game_key)
    raw = {}
    for spec in cpu_specs(tree.game_key)[:2]:
        solver = pyspiel.ExternalSamplingMCCFRSolver(game, spec["solver_seed"], pyspiel.MCCFRAverageType.SIMPLE)
        for _ in range(mccfr_iters):
            solver.run_iteration()
        raw[spec["source"]] = _average_table(tree, game, solver)
    plus = pyspiel.CFRPlusSolver(game)
    for _ in range(cfr_plus_iters):
        plus.evaluate_and_update_policy()
    raw[RAW_KEYS[2]] = _average_table(tree, game, plus)
    return raw


def _poker_preference(tree: CompiledTree, name: str) -> np.ndarray:
    # Universal poker: two seat bits followed by private and public 12-card one-hots.
    private = tree.info_tensors[:, 2:14].argmax(axis=1) // 2
    public = tree.info_tensors[:, 14:26]
    pair = public.any(axis=1) & (private == public.argmax(axis=1) // 2)
    facing_raise = tree.legal_masks[:, 0]
    if name == "slow_play_pair":
        # Check a made pair, then check-raise. Otherwise lead only with high cards.
        raise_now = np.where(pair, facing_raise, private >= 4)
    elif name == "polarized":
        raise_now = pair | (private == 0) | (private == 5)
    elif name == "call_biased":
        raise_now = np.zeros(len(private), dtype=bool)
    elif name == "tempo":
        # Alternate pressure with the last public action, across the street boundary.
        raise_now = np.array([s.rstrip("]|").endswith("c") for _, s in tree.info_keys])
    else:
        raise ValueError(name)
    return np.where(raise_now & tree.legal_masks[:, 2], 2, 1)


def _dice_preference(tree: CompiledTree, name: str) -> np.ndarray:
    # reset-face bids 0..11, challenge 12. After bid b, the first legal id is b+1.
    first = tree.legal_masks.argmax(axis=1)
    face = tree.info_tensors[:, 2:8].argmax(axis=1)
    supports = (face == (first - 1) % 6) | (face == 5)
    if name == "conservative_bid":
        return np.where((first > 6) & ~supports, 12, first)
    if name == "jump_bid":
        return np.where(first == 12, 12, np.minimum(first + 2, 11))
    if name == "early_challenge":
        return np.where((first > 0) & (~supports | (first > 6)), 12, first)
    if name == "late_challenge":
        return np.where(first >= 11, 12, first)
    raise ValueError(name)


def materialize_pool(tree: CompiledTree, raw: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Apply temperature before smoothing, enforce full support, then freeze the tables."""
    if set(raw) != set(RAW_KEYS):
        raise ValueError("Missing or unexpected training averages")
    for table in raw.values():
        check_policy(tree, table)
    pool = {}
    hashes = set()
    for spec in cpu_specs(tree.game_key):
        name = spec["name"]
        if "source" in spec:
            scores = raw[spec["source"]]
            if "tau" in spec:
                scores = scores ** (1.0 / spec["tau"])
        else:
            scores = tree.legal_masks.astype(np.float64)
            if spec["family"] == "rule":
                prefer = _poker_preference if tree.game_key == "univ_6r2s" else _dice_preference
                rows = np.arange(len(scores))
                actions = prefer(tree, name)
                if not tree.legal_masks[rows, actions].all():
                    raise ValueError(f"Illegal rule preference: {name}")
                scores[rows, actions] = spec["preference_odds"]
        policy = apply_legal_smoothing(tree, scores, smooth=spec["smoothing"])
        check_policy(tree, policy, full_support=True)
        digest = table_sha256(policy)
        if digest in hashes:
            raise ValueError(f"Duplicate policy: {name}")
        hashes.add(digest)
        policy.setflags(write=False)
        pool[name] = policy
    return pool


def build_cpu_opponent_pool(game_key: str) -> dict[str, np.ndarray]:
    tree = compile_tree(game_key)
    return materialize_pool(tree, train_averages(tree))
