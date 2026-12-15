"""P2 Neural Fictitious Self-Play (NFSP) opponent generator on CompiledTree.

Matches docs/p2-gatekeeper-ruling.md and docs/p2-stage1-prelaunch-audit.md:
- 2-hidden-layer 128-unit ReLU networks for both Q-value (RL) and average-policy (SL) heads.
- Reservoir sampling buffer (Vitter's Algorithm R) for the average-policy head.
- Anticipatory parameter eta = 0.1.
- Domain-separated training seed derived from (split, game, opponent_id, 0, "nfsp").
- Strict validation: finite losses and logits before smoothing, both RL and SL heads updated
  (when require_both_heads_updated=True), full legal support >= smooth/k, frozen behavior
  table, and deterministic SHA-256 hashes of both avg_net weights and behavior table.
"""
from __future__ import annotations

from hashlib import sha256
import math
import time
from typing import Any

import numpy as np

from src.p2_opponents import check_policy, layout_sha256, table_sha256
from src.p2_stage1_engine import CompiledTree, HAS_TORCH, apply_legal_smoothing, domain_seed

if HAS_TORCH:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F_nn
else:  # pragma: no cover
    torch = None
    nn = None
    F_nn = None

NFSP_PILOT_EPISODES = 4096
NFSP_FULL_EPISODES = 65536


def _require_torch():
    if torch is None or nn is None:
        raise ImportError("PyTorch is required for P2 NFSP opponent training")


def nfsp_train_seed(split: str, game_key: str, opponent_id: int | str) -> int:
    """Domain-separated training seed so identical opponent IDs never share streams across games."""
    return domain_seed(split, game_key, opponent_id, 0, "nfsp")


def hash_policy_table(pol: np.ndarray) -> str:
    return table_sha256(pol)


def hash_state_dict(state: dict[str, Any]) -> str:
    """Deterministic SHA-256 over a PyTorch state_dict (sorted keys, C-order little-endian float32)."""
    h = sha256()
    for k in sorted(state.keys()):
        arr = np.ascontiguousarray(state[k].detach().cpu().numpy(), dtype="<f4")
        h.update(k.encode("utf-8"))
        h.update(b":")
        h.update(str(arr.shape).encode("ascii"))
        h.update(b":")
        h.update(arr.tobytes(order="C"))
    return h.hexdigest()


if nn is not None:

    class NFSPMLP(nn.Module):
        """2-hidden-layer 128-unit ReLU network used for NFSP Q and average-policy heads."""

        def __init__(self, in_dim: int, num_actions: int, hidden: int = 128):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
                nn.ReLU(),
                nn.Linear(hidden, num_actions),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)

else:  # pragma: no cover

    class NFSPMLP:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            _require_torch()


class ReplayBuffer:
    """Circular replay buffer storing (info_idx, action, reward, next_info_idx, done)."""

    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self.info_idx = np.zeros(self.capacity, dtype=np.int32)
        self.action = np.zeros(self.capacity, dtype=np.int64)
        self.reward = np.zeros(self.capacity, dtype=np.float32)
        self.next_info = np.zeros(self.capacity, dtype=np.int32)
        self.done = np.zeros(self.capacity, dtype=np.bool_)
        self.size = 0
        self.ptr = 0

    def add(self, info_idx: int, action: int, reward: float, next_info: int, done: bool):
        i = self.ptr
        self.info_idx[i] = info_idx
        self.action[i] = action
        self.reward[i] = reward
        self.next_info[i] = next_info
        self.done[i] = done
        self.ptr = (i + 1) % self.capacity
        if self.size < self.capacity:
            self.size += 1

    def sample(self, rng: np.random.Generator, batch_size: int):
        idx = rng.integers(0, self.size, size=batch_size)
        return (
            self.info_idx[idx],
            self.action[idx],
            self.reward[idx],
            self.next_info[idx],
            self.done[idx],
        )


class ReservoirBuffer:
    """Reservoir sampling buffer (Vitter's Algorithm R) storing (info_idx, action) for SL."""

    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self.info_idx = np.zeros(self.capacity, dtype=np.int32)
        self.action = np.zeros(self.capacity, dtype=np.int64)
        self.size = 0
        self.seen = 0

    def add(self, rng: np.random.Generator, info_idx: int, action: int):
        self.seen += 1
        if self.size < self.capacity:
            self.info_idx[self.size] = info_idx
            self.action[self.size] = action
            self.size += 1
        else:
            j = int(rng.integers(0, self.seen))
            if j < self.capacity:
                self.info_idx[j] = info_idx
                self.action[j] = action

    def sample(self, rng: np.random.Generator, batch_size: int):
        idx = rng.integers(0, self.size, size=batch_size)
        return self.info_idx[idx], self.action[idx]


def _refresh_cached_tables(
    q_net: Any,
    avg_net: Any,
    info_t: Any,
    mask_t: Any,
    neg_inf: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute full [num_infos, num_actions] Q values and avg-policy probabilities in one batch."""
    q_net.eval()
    avg_net.eval()
    with torch.no_grad():
        q_raw = q_net(info_t)
        avg_raw = avg_net(info_t)
        if not torch.isfinite(q_raw).all() or not torch.isfinite(avg_raw).all():
            raise ValueError("Non-finite logits produced by NFSP networks")
        q_vals = torch.where(mask_t, q_raw, neg_inf).cpu().numpy()
        avg_logits = torch.where(mask_t, avg_raw, neg_inf)
        avg_probs = torch.softmax(avg_logits, dim=-1).cpu().numpy().astype(np.float64)
    if not np.isfinite(avg_probs).all():
        raise ValueError("Non-finite NFSP average probabilities before smoothing")
    return q_vals, avg_probs


def train_nfsp_opponent(
    ctree: CompiledTree,
    seed: int,
    num_episodes: int = NFSP_PILOT_EPISODES,
    eta: float = 0.1,
    device_str: str = "cpu",
    rl_capacity: int = 32768,
    sl_capacity: int = 65536,
    batch_size: int = 128,
    update_every: int = 32,
    target_sync_every: int = 256,
    lr_rl: float = 1e-3,
    lr_sl: float = 1e-3,
    eps_start: float = 0.12,
    eps_end: float = 0.02,
    smooth: float = 0.05,
    opponent_id: int | str | None = None,
    split: str = "dev",
    require_both_heads_updated: bool = True,
) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
    """Train a 2x128 ReLU NFSP agent via self-play on CompiledTree and return frozen policy."""
    _require_torch()
    t0 = time.perf_counter()
    device = torch.device(device_str)
    opp_id = seed if opponent_id is None else opponent_id
    derived_seed = nfsp_train_seed(split, ctree.game_key, opp_id) if opponent_id is not None else int(seed)
    numpy_seed = int(derived_seed)
    torch_seed = int(derived_seed % (2**31 - 1))

    torch.manual_seed(torch_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(torch_seed)
    rng = np.random.default_rng(numpy_seed)

    info_t = torch.from_numpy(ctree.info_tensors).to(device=device, dtype=torch.float32)
    mask_t = torch.from_numpy(ctree.legal_masks).to(device=device)
    neg_inf = torch.tensor(float("-inf"), device=device, dtype=torch.float32)

    q_net = NFSPMLP(ctree.info_dim, ctree.num_actions, hidden=128).to(device)
    q_target = NFSPMLP(ctree.info_dim, ctree.num_actions, hidden=128).to(device)
    q_target.load_state_dict(q_net.state_dict())
    avg_net = NFSPMLP(ctree.info_dim, ctree.num_actions, hidden=128).to(device)

    opt_rl = torch.optim.AdamW(q_net.parameters(), lr=lr_rl)
    opt_sl = torch.optim.AdamW(avg_net.parameters(), lr=lr_sl)

    rl_buf = ReplayBuffer(rl_capacity)
    sl_buf = ReservoirBuffer(sl_capacity)

    legal_lists = [np.flatnonzero(ctree.legal_masks[i]).astype(np.int32) for i in range(len(ctree.info_keys))]
    max_payoff = float(np.max(np.abs(ctree.hist_returns0[ctree.hist_is_terminal])))
    payoff_scale = max_payoff if max_payoff > 0.0 else 1.0

    q_cache, avg_cache = _refresh_cached_tables(q_net, avg_net, info_t, mask_t, neg_inf)

    rl_updates = 0
    sl_updates = 0
    last_rl_loss: float | None = None
    last_sl_loss: float | None = None
    br_episodes_count = 0

    for ep in range(1, num_episodes + 1):
        frac = ep / float(max(1, num_episodes))
        eps = eps_start + (eps_end - eps_start) * frac
        use_br = (bool(rng.random() < eta), bool(rng.random() < eta))
        br_episodes_count += int(use_br[0]) + int(use_br[1])

        hid = 0
        pending: list[tuple[int, int] | None] = [None, None]

        while not ctree.hist_is_terminal[hid]:
            if ctree.hist_is_chance[hid]:
                probs = ctree.hist_chance_prob[hid]
                slots = np.flatnonzero(probs > 0.0)
                slot = int(rng.choice(slots, p=probs[slots]))
                hid = int(ctree.hist_chance_to_child[hid, slot])
                continue

            seat = int(ctree.hist_player[hid])
            ii = int(ctree.hist_info_idx[hid])
            prev = pending[seat]
            if prev is not None:
                rl_buf.add(prev[0], prev[1], 0.0, ii, False)

            leg = legal_lists[ii]
            if use_br[seat]:
                if rng.random() < eps:
                    act = int(leg[int(rng.integers(0, len(leg)))])
                else:
                    q_row = q_cache[ii, leg]
                    max_q = float(np.max(q_row))
                    best = leg[np.abs(q_row - max_q) <= 1e-12]
                    act = int(best[int(rng.integers(0, len(best)))])
                sl_buf.add(rng, ii, act)
            else:
                p_row = avg_cache[ii, leg]
                s_p = float(p_row.sum())
                if not math.isfinite(s_p) or s_p <= 0.0:
                    raise ValueError(f"Invalid NFSP average policy row mass at info {ii}: {s_p}")
                act = int(rng.choice(leg, p=p_row / s_p))

            pending[seat] = (ii, act)
            hid = int(ctree.hist_action_to_child[hid, act])

        ret0 = float(ctree.hist_returns0[hid]) / payoff_scale
        rets = (ret0, -ret0)
        for seat in (0, 1):
            prev = pending[seat]
            if prev is not None:
                rl_buf.add(prev[0], prev[1], rets[seat], 0, True)

        if ep % update_every == 0:
            if rl_buf.size >= batch_size:
                q_net.train()
                bi, ba, br, bni, bd = rl_buf.sample(rng, batch_size)
                bi_t = torch.from_numpy(bi).to(device=device, dtype=torch.long)
                ba_t = torch.from_numpy(ba).to(device=device, dtype=torch.long)
                br_t = torch.from_numpy(br).to(device=device, dtype=torch.float32)
                bni_t = torch.from_numpy(bni).to(device=device, dtype=torch.long)
                bd_t = torch.from_numpy(bd).to(device=device, dtype=torch.bool)

                q_pred = q_net(info_t[bi_t]).gather(1, ba_t.unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    q_next_all = torch.where(mask_t[bni_t], q_target(info_t[bni_t]), neg_inf)
                    q_next_max = q_next_all.max(dim=1).values
                    target = torch.where(bd_t, br_t, br_t + q_next_max)

                loss_rl = F_nn.smooth_l1_loss(q_pred, target)
                if not torch.isfinite(loss_rl):
                    raise ValueError(f"Non-finite NFSP RL loss at episode {ep}")
                opt_rl.zero_grad(set_to_none=True)
                loss_rl.backward()
                opt_rl.step()
                rl_updates += 1
                last_rl_loss = float(loss_rl.item())

            if sl_buf.size >= batch_size:
                avg_net.train()
                si, sa = sl_buf.sample(rng, batch_size)
                si_t = torch.from_numpy(si).to(device=device, dtype=torch.long)
                sa_t = torch.from_numpy(sa).to(device=device, dtype=torch.long)

                logits = torch.where(mask_t[si_t], avg_net(info_t[si_t]), neg_inf)
                loss_sl = F_nn.cross_entropy(logits, sa_t)
                if not torch.isfinite(loss_sl):
                    raise ValueError(f"Non-finite NFSP SL loss at episode {ep}")
                opt_sl.zero_grad(set_to_none=True)
                loss_sl.backward()
                opt_sl.step()
                sl_updates += 1
                last_sl_loss = float(loss_sl.item())

            if ep % target_sync_every == 0:
                q_target.load_state_dict(q_net.state_dict())

            q_cache, avg_cache = _refresh_cached_tables(q_net, avg_net, info_t, mask_t, neg_inf)

    if require_both_heads_updated:
        if rl_updates <= 0 or last_rl_loss is None or not math.isfinite(last_rl_loss):
            raise ValueError(f"NFSP RL head failed to update: rl_updates={rl_updates}, loss={last_rl_loss}")
        if sl_updates <= 0 or last_sl_loss is None or not math.isfinite(last_sl_loss):
            raise ValueError(
                f"NFSP average-policy SL head failed to update: sl_updates={sl_updates}, "
                f"sl_seen={sl_buf.seen}, batch_size={batch_size}"
            )

    _, final_avg_raw = _refresh_cached_tables(q_net, avg_net, info_t, mask_t, neg_inf)
    if (not np.isfinite(final_avg_raw).all()) or np.any(final_avg_raw < 0) or np.any(final_avg_raw[~ctree.legal_masks] != 0) or float(np.max(np.abs(final_avg_raw.sum(axis=1) - 1.0))) > 1e-5:
        raise ValueError("Invalid FP32 softmax probabilities before smoothing")
    frozen_pol = apply_legal_smoothing(ctree, final_avg_raw, smooth=smooth)
    check_policy(ctree, frozen_pol, full_support=True)

    # Verify per-row minimum legal probability meets smooth / k floor
    k_vec = ctree.legal_masks.sum(axis=1).astype(np.float64)
    min_floor = smooth / k_vec
    row_mins = np.where(ctree.legal_masks, frozen_pol, np.inf).min(axis=1)
    if np.any(row_mins < min_floor - 1e-12):
        raise ValueError("NFSP smoothed policy violated smooth/k legal floor")
    frozen_pol.setflags(write=False)

    state = {k: v.detach().cpu().clone() for k, v in avg_net.state_dict().items()}
    meta = {
        "kind": "nfsp",
        "game": ctree.game_key,
        "split": split,
        "opponent_id": opp_id,
        "train_seed": int(derived_seed),
        "numpy_seed": int(numpy_seed),
        "torch_seed": int(torch_seed),
        "recipe": {
            "arch": "2x128_relu_mlp_q_and_avg",
            "num_episodes": int(num_episodes),
            "eta": float(eta),
            "batch_size": int(batch_size),
            "update_every": int(update_every),
            "target_sync_every": int(target_sync_every),
            "rl_capacity": int(rl_capacity),
            "sl_capacity": int(sl_capacity),
            "lr_rl": float(lr_rl),
            "lr_sl": float(lr_sl),
            "eps_start": float(eps_start),
            "eps_end": float(eps_end),
            "smooth": float(smooth),
        },
        "device": str(device),
        "rl_buffer_size": int(rl_buf.size),
        "sl_reservoir_size": int(sl_buf.size),
        "sl_reservoir_seen": int(sl_buf.seen),
        "br_seat_episodes": int(br_episodes_count),
        "rl_updates": int(rl_updates),
        "sl_updates": int(sl_updates),
        "last_rl_loss": float(last_rl_loss) if last_rl_loss is not None else None,
        "last_sl_loss": float(last_sl_loss) if last_sl_loss is not None else None,
        "layout_sha256": layout_sha256(ctree),
        "policy_sha256": table_sha256(frozen_pol),
        "avg_state_sha256": hash_state_dict(state),
        "min_legal_prob": float(frozen_pol[ctree.legal_masks].min()),
        "max_illegal_prob": float(np.max(np.abs(frozen_pol[~ctree.legal_masks])))
        if (~ctree.legal_masks).any()
        else 0.0,
        "wall_seconds": round(time.perf_counter() - t0, 4),
    }
    return frozen_pol, meta, state
