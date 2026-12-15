"""P2 Stage 1 CPU-side exact projection engine, opponent/history generators, and neural fitters
(0 GPU required for unit & CPU smoke tests; GPU-ready for Stage 1 A40 pilot).
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import time
from typing import Any

import numpy as np
import pyspiel

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover - CPU-only Windows .venv without PyTorch
    torch = None
    nn = None

from src.p2_stage0_preflight import liars_dice_params, univ_poker_params

CELLS = ("00", "10", "01", "11")
PILOT_SEEDS = (31001, 31002)
FULL_DEV_SEEDS = tuple(range(32001, 32015))
HAS_TORCH = torch is not None


def domain_seed(split: str, game: str, opponent_id: int | str, replicate: int, purpose: str) -> int:
    """Domain-separated deterministic 64-bit seed via SHA-256."""
    msg = f"p2|{split}|{game}|{opponent_id}|{replicate}|{purpose}".encode("utf-8")
    return int.from_bytes(sha256(msg).digest()[:8], "big")


@dataclass
class CompiledTree:
    game_key: str
    params: dict[str, Any]
    num_players: int
    num_actions: int
    chance_width: int
    info_dim: int
    info_keys: list[tuple[int, str]]
    info_to_idx: dict[tuple[int, str], int]
    info_tensors: np.ndarray  # [num_infos, info_dim] float32
    legal_masks: np.ndarray   # [num_infos, num_actions] bool
    # Flat arrays over all unique histories for fast exact projection
    hist_is_terminal: np.ndarray        # [H] bool
    hist_returns0: np.ndarray           # [H] float64
    hist_is_chance: np.ndarray          # [H] bool
    hist_player: np.ndarray             # [H] int32 (-1 if chance/terminal)
    hist_info_idx: np.ndarray           # [H] int32 (-1 if not decision)
    hist_action_to_child: np.ndarray    # [H, num_actions] int32 (-1 if invalid)
    hist_chance_to_child: np.ndarray    # [H, chance_width] int32 (-1 if invalid)
    hist_chance_prob: np.ndarray        # [H, chance_width] float64 (0 if invalid)
    seat_reach_weights: np.ndarray      # [num_players, num_infos] float64


def load_p2_game(game_key: str):
    if game_key == "univ_6r2s":
        return pyspiel.load_game("universal_poker", univ_poker_params(6, 2))
    if game_key == "liars_dice_1x6":
        return pyspiel.load_game("liars_dice", liars_dice_params(6))
    raise ValueError(f"Unsupported P2 game_key: {game_key}")


def compile_tree(game_key: str) -> CompiledTree:
    game = load_p2_game(game_key)
    params = univ_poker_params(6, 2) if game_key == "univ_6r2s" else liars_dice_params(6)
    num_players = int(game.num_players())
    num_actions = int(game.num_distinct_actions())
    info_dim = int(game.information_state_tensor_shape()[0])

    info_keys: list[tuple[int, str]] = []
    info_to_idx: dict[tuple[int, str], int] = {}
    tensor_rows: list[np.ndarray] = []
    mask_rows: list[np.ndarray] = []

    def collect_infos(st):
        if st.is_terminal():
            return
        if st.is_chance_node():
            for a, _ in st.chance_outcomes():
                collect_infos(st.child(a))
            return
        p = int(st.current_player())
        s = st.information_state_string(p)
        key = (p, s)
        if key not in info_to_idx:
            idx = len(info_keys)
            info_to_idx[key] = idx
            info_keys.append(key)
            tensor_rows.append(np.asarray(st.information_state_tensor(p), dtype=np.float32))
            m = np.zeros(num_actions, dtype=bool)
            for a in st.legal_actions():
                m[int(a)] = True
            mask_rows.append(m)
        for a in st.legal_actions():
            collect_infos(st.child(a))

    collect_infos(game.new_initial_state())

    nodes: list[Any] = []
    state_to_hid: dict[tuple[int, ...], int] = {}
    max_chance_outcomes = 1

    def get_hid(st) -> int:
        h = tuple(int(x) for x in st.history())
        hid = state_to_hid.get(h)
        if hid is None:
            hid = len(nodes)
            state_to_hid[h] = hid
            nodes.append(st)
        return hid

    root = game.new_initial_state()
    get_hid(root)
    stack = [root]
    while stack:
        st = stack.pop()
        if st.is_terminal():
            continue
        if st.is_chance_node():
            outs = st.chance_outcomes()
            if len(outs) > max_chance_outcomes:
                max_chance_outcomes = len(outs)
            for a, _ in outs:
                ch = st.child(a)
                get_hid(ch)
                stack.append(ch)
        else:
            for a in st.legal_actions():
                ch = st.child(a)
                get_hid(ch)
                stack.append(ch)

    num_h = len(nodes)
    hist_is_terminal = np.zeros(num_h, dtype=bool)
    hist_returns0 = np.zeros(num_h, dtype=np.float64)
    hist_is_chance = np.zeros(num_h, dtype=bool)
    hist_player = np.full(num_h, -1, dtype=np.int32)
    hist_info_idx = np.full(num_h, -1, dtype=np.int32)
    hist_action_to_child = np.full((num_h, num_actions), -1, dtype=np.int32)
    hist_chance_to_child = np.full((num_h, max_chance_outcomes), -1, dtype=np.int32)
    hist_chance_prob = np.zeros((num_h, max_chance_outcomes), dtype=np.float64)

    for hid, st in enumerate(nodes):
        h = tuple(int(x) for x in st.history())
        if st.is_terminal():
            hist_is_terminal[hid] = True
            hist_returns0[hid] = float(st.returns()[0])
        elif st.is_chance_node():
            hist_is_chance[hid] = True
            for slot, (a, pc) in enumerate(st.chance_outcomes()):
                ai = int(a)
                hist_chance_to_child[hid, slot] = state_to_hid[h + (ai,)]
                hist_chance_prob[hid, slot] = float(pc)
        else:
            p = int(st.current_player())
            s = st.information_state_string(p)
            hist_player[hid] = p
            hist_info_idx[hid] = info_to_idx[(p, s)]
            for a in st.legal_actions():
                ai = int(a)
                hist_action_to_child[hid, ai] = state_to_hid[h + (ai,)]

    unif_pol = np.zeros((len(info_keys), num_actions), dtype=np.float64)
    for i, m in enumerate(mask_rows):
        if m.any():
            unif_pol[i, m] = 1.0 / float(m.sum())

    seat_reach_weights = np.zeros((num_players, len(info_keys)), dtype=np.float64)
    for seat in range(num_players):
        reach_info = np.zeros(len(info_keys), dtype=np.float64)

        def accum_reach(hid: int, w: float):
            if hist_is_terminal[hid]:
                return
            if hist_is_chance[hid]:
                for slot in range(max_chance_outcomes):
                    chid = int(hist_chance_to_child[hid, slot])
                    if chid >= 0:
                        accum_reach(chid, w * float(hist_chance_prob[hid, slot]))
                return
            p = int(hist_player[hid])
            ii = int(hist_info_idx[hid])
            if p == seat:
                reach_info[ii] += w
            for ai in range(num_actions):
                chid = int(hist_action_to_child[hid, ai])
                if chid >= 0:
                    accum_reach(chid, w * float(unif_pol[ii, ai]))

        accum_reach(0, 1.0)
        tot = float(reach_info.sum())
        if tot > 0.0:
            seat_reach_weights[seat] = reach_info / tot

    return CompiledTree(
        game_key=game_key,
        params=params,
        num_players=num_players,
        num_actions=num_actions,
        chance_width=max_chance_outcomes,
        info_dim=info_dim,
        info_keys=info_keys,
        info_to_idx=info_to_idx,
        info_tensors=np.vstack(tensor_rows) if tensor_rows else np.zeros((0, info_dim), dtype=np.float32),
        legal_masks=np.vstack(mask_rows) if mask_rows else np.zeros((0, num_actions), dtype=bool),
        hist_is_terminal=hist_is_terminal,
        hist_returns0=hist_returns0,
        hist_is_chance=hist_is_chance,
        hist_player=hist_player,
        hist_info_idx=hist_info_idx,
        hist_action_to_child=hist_action_to_child,
        hist_chance_to_child=hist_chance_to_child,
        hist_chance_prob=hist_chance_prob,
        seat_reach_weights=seat_reach_weights,
    )


def apply_legal_smoothing(ctree: CompiledTree, raw_probs: np.ndarray, smooth: float = 0.05) -> np.ndarray:
    """Project arbitrary action scores/probabilities onto the legal simplex with optional smoothing."""
    arr = np.asarray(raw_probs, dtype=np.float64).reshape(len(ctree.info_keys), ctree.num_actions)
    out = np.zeros_like(arr)
    for i in range(arr.shape[0]):
        m = ctree.legal_masks[i]
        k = int(m.sum())
        if k == 0:
            continue
        vals = np.clip(arr[i, m], 0.0, None)
        s = float(vals.sum())
        base = (vals / s) if s > 0.0 else (np.ones(k, dtype=np.float64) / k)
        out[i, m] = (1.0 - smooth) * base + smooth / k
    return out


def exact_closed_loop_ev0(ctree: CompiledTree, pol0: np.ndarray, pol1: np.ndarray) -> float:
    """Exact full-tree expectation of player-0 return over all terminal histories."""
    p0 = np.asarray(pol0, dtype=np.float64)
    p1 = np.asarray(pol1, dtype=np.float64)
    ev = 0.0
    mass = 0.0

    def walk(hid: int, w: float):
        nonlocal ev, mass
        if ctree.hist_is_terminal[hid]:
            ev += w * float(ctree.hist_returns0[hid])
            mass += w
            return
        if ctree.hist_is_chance[hid]:
            for slot in range(ctree.chance_width):
                chid = int(ctree.hist_chance_to_child[hid, slot])
                if chid >= 0:
                    walk(chid, w * float(ctree.hist_chance_prob[hid, slot]))
            return
        seat = int(ctree.hist_player[hid])
        ii = int(ctree.hist_info_idx[hid])
        row = p0[ii] if seat == 0 else p1[ii]
        for ai in range(ctree.num_actions):
            chid = int(ctree.hist_action_to_child[hid, ai])
            if chid >= 0:
                walk(chid, w * float(row[ai]))

    walk(0, 1.0)
    assert abs(mass - 1.0) < 1e-11, f"Reach mass drift: {mass}"
    return float(ev)


def exact_root_q_values(ctree: CompiledTree, pol0: np.ndarray, pol1: np.ndarray) -> np.ndarray:
    """Compute exact continuation Q_0(I, a) for player 0 at every player-0 infoset and legal action."""
    p0 = np.asarray(pol0, dtype=np.float64)
    p1 = np.asarray(pol1, dtype=np.float64)
    num_i = len(ctree.info_keys)
    q_sum = np.zeros((num_i, ctree.num_actions), dtype=np.float64)
    w_sum = np.zeros((num_i, ctree.num_actions), dtype=np.float64)

    def subtree_ev0(hid: int, w: float) -> float:
        if ctree.hist_is_terminal[hid]:
            return w * float(ctree.hist_returns0[hid])
        if ctree.hist_is_chance[hid]:
            tot = 0.0
            for slot in range(ctree.chance_width):
                chid = int(ctree.hist_chance_to_child[hid, slot])
                if chid >= 0:
                    tot += subtree_ev0(chid, w * float(ctree.hist_chance_prob[hid, slot]))
            return tot
        seat = int(ctree.hist_player[hid])
        ii = int(ctree.hist_info_idx[hid])
        row = p0[ii] if seat == 0 else p1[ii]
        tot = 0.0
        for ai in range(ctree.num_actions):
            chid = int(ctree.hist_action_to_child[hid, ai])
            if chid >= 0:
                tot += subtree_ev0(chid, w * float(row[ai]))
        return tot

    def walk(hid: int, w: float):
        if ctree.hist_is_terminal[hid]:
            return
        if ctree.hist_is_chance[hid]:
            for slot in range(ctree.chance_width):
                chid = int(ctree.hist_chance_to_child[hid, slot])
                if chid >= 0:
                    walk(chid, w * float(ctree.hist_chance_prob[hid, slot]))
            return
        seat = int(ctree.hist_player[hid])
        ii = int(ctree.hist_info_idx[hid])
        row = p0[ii] if seat == 0 else p1[ii]
        for ai in range(ctree.num_actions):
            chid = int(ctree.hist_action_to_child[hid, ai])
            if chid >= 0:
                if seat == 0 and w > 0.0:
                    val = subtree_ev0(chid, 1.0)
                    q_sum[ii, ai] += w * val
                    w_sum[ii, ai] += w
                walk(chid, w * float(row[ai]))

    walk(0, 1.0)
    out = np.zeros_like(q_sum)
    pos = w_sum > 0.0
    out[pos] = q_sum[pos] / w_sum[pos]
    return out


def build_pilot_opponent_pool(game_key: str, seeds: tuple[int, ...] = PILOT_SEEDS) -> dict[str, np.ndarray]:
    """Build small development opponent pool for Stage 1 pilot (4,096 MCCFR iters per seed + uniform)."""
    ctree = compile_tree(game_key)
    game = load_p2_game(game_key)
    pool: dict[str, np.ndarray] = {
        "uniform": apply_legal_smoothing(ctree, ctree.legal_masks.astype(np.float64), smooth=0.0)
    }
    for sd in seeds:
        solver = pyspiel.ExternalSamplingMCCFRSolver(game, int(sd))
        for _ in range(4096):
            solver.run_iteration()
        avg = solver.average_policy()
        raw = np.zeros((len(ctree.info_keys), ctree.num_actions), dtype=np.float64)
        seen_infos: set[tuple[int, str]] = set()

        def fill_from_tree(st):
            if st.is_terminal():
                return
            if st.is_chance_node():
                for a, _ in st.chance_outcomes():
                    fill_from_tree(st.child(a))
                return
            p = int(st.current_player())
            s = st.information_state_string(p)
            key = (p, s)
            if key not in seen_infos:
                seen_infos.add(key)
                idx = ctree.info_to_idx[key]
                ap = avg.action_probabilities(st)
                for a in st.legal_actions():
                    raw[idx, int(a)] = float(ap.get(int(a), 0.0))
            for a in st.legal_actions():
                fill_from_tree(st.child(a))

        fill_from_tree(game.new_initial_state())
        pool[f"mccfr_4k_s{sd}"] = apply_legal_smoothing(ctree, raw, smooth=0.05)
    return pool


def _require_torch():
    if torch is None or nn is None:
        raise ImportError("PyTorch is required for P2 neural opponent models")


if nn is not None:

    class OpponentModelNet(nn.Module):
        """Neural opponent predictor taking information_state_tensor and predicting action logits."""

        def __init__(self, in_dim: int, num_actions: int, capacity: str = "S"):
            super().__init__()
            self.capacity = capacity
            if capacity == "S":
                hidden = 64
                self.net = nn.Sequential(
                    nn.Linear(in_dim, hidden),
                    nn.ReLU(),
                    nn.Linear(hidden, hidden),
                    nn.ReLU(),
                    nn.Linear(hidden, num_actions),
                )
            elif capacity == "M":
                hidden = 128
                self.gru = nn.GRU(input_size=in_dim, hidden_size=hidden, num_layers=1, batch_first=True)
                self.head = nn.Linear(hidden, num_actions)
            else:
                raise ValueError(f"Unsupported capacity in Stage 1 pilot: {capacity}")

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.capacity == "S":
                return self.net(x)
            out, _ = self.gru(x.unsqueeze(1))
            return self.head(out[:, -1, :])

else:  # pragma: no cover

    class OpponentModelNet:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            _require_torch()


def predict_masked_probs_cpu(
    model: Any,
    ctree: CompiledTree,
    smooth: float = 0.05,
) -> np.ndarray:
    _require_torch()
    model.eval()
    device = next(model.parameters()).device
    x = torch.from_numpy(ctree.info_tensors).to(device=device, dtype=torch.float32)
    mask = torch.from_numpy(ctree.legal_masks).to(device=device)
    with torch.no_grad():
        logits = model(x)
        masked_logits = torch.where(mask, logits, torch.tensor(-1e9, device=device, dtype=logits.dtype))
        probs = torch.softmax(masked_logits, dim=-1).cpu().numpy().astype(np.float64)
    return apply_legal_smoothing(ctree, probs, smooth=smooth)


def benchmark_batch_inference(
    model: Any,
    ctree: CompiledTree,
    batch_size: int = 256,
    warmup: int = 5,
    repeats: int = 20,
    use_cuda: bool = False,
) -> dict[str, Any]:
    """Benchmark batched neural forward + legal mask/softmax per Stage 1 gating rules."""
    _require_torch()
    device = torch.device("cuda" if use_cuda else "cpu")
    model = model.to(device).eval()
    n_rows = ctree.info_tensors.shape[0]
    reps = max(1, (batch_size + n_rows - 1) // n_rows)
    xb = np.tile(ctree.info_tensors, (reps, 1))[:batch_size]
    mb = np.tile(ctree.legal_masks, (reps, 1))[:batch_size]
    xt = torch.from_numpy(xb).to(device=device, dtype=torch.float32)
    mt = torch.from_numpy(mb).to(device=device)
    neg_inf = torch.tensor(-1e9, device=device, dtype=torch.float32)

    def step_fn():
        logits = model(xt)
        masked = torch.where(mt, logits, neg_inf)
        return torch.softmax(masked, dim=-1)

    with torch.no_grad():
        for _ in range(warmup):
            _ = step_fn()
            if use_cuda:
                torch.cuda.synchronize(device)

        times_ms: list[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            _ = step_fn()
            if use_cuda:
                torch.cuda.synchronize(device)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "device": str(device),
        "batch_size": int(batch_size),
        "warmup": int(warmup),
        "repeats": int(repeats),
        "median_ms": round(float(np.median(arr)), 6),
        "mean_ms": round(float(np.mean(arr)), 6),
        "p95_ms": round(float(np.percentile(arr, 95)), 6),
    }
