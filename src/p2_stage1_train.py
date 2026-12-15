"""P2 Stage 1 visible-history sampler and exact marginal-NLL neural opponent trainer.

Implements:
- Domain-separated alternating-seat visible hand sampling from CompiledTree.
- Exact marginal log-likelihood over compatible hidden opponent private types
  (both revealed-at-showdown/challenge and fully masked modes), with zero future leakage.
- Fixed Stage 1/2 optimizer recipe: AdamW (lr=1e-3, batch_size=64 hands, epochs=20, last epoch).
- Independent validation NLL reporting and CPU/GPU FP32 parity verification (<= 1e-5).
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import Any

import numpy as np

from src.p2_stage1_engine import (
    CompiledTree,
    HAS_TORCH,
    OpponentModelNet,
    apply_legal_smoothing,
    domain_seed,
    load_p2_game,
)

if HAS_TORCH:
    import torch
    import torch.nn.functional as F_nn
else:  # pragma: no cover
    torch = None
    F_nn = None


@dataclass
class HistoryTreeIndex:
    """Fast lookup from exact OpenSpiel action history tuples to compiled node metadata."""

    game_key: str
    hist_to_hid: dict[tuple[int, ...], int]
    chance_slot_to_action: np.ndarray  # [H, chance_width] int32 (-1 if unused)
    hid_history: list[tuple[int, ...]]
    num_priv_types: int


def build_history_index(ctree: CompiledTree) -> HistoryTreeIndex:
    """Reconstruct exact OpenSpiel history tuples matching compile_tree's DFS order."""
    game = load_p2_game(ctree.game_key)
    nodes: list[Any] = []
    hist_to_hid: dict[tuple[int, ...], int] = {}
    hid_history: list[tuple[int, ...]] = []

    def get_hid(st) -> int:
        h = tuple(int(x) for x in st.history())
        hid = hist_to_hid.get(h)
        if hid is None:
            hid = len(nodes)
            hist_to_hid[h] = hid
            nodes.append(st)
            hid_history.append(h)
        return hid

    root = game.new_initial_state()
    get_hid(root)
    stack = [root]
    while stack:
        st = stack.pop()
        if st.is_terminal():
            continue
        if st.is_chance_node():
            for a, _ in st.chance_outcomes():
                ch = st.child(a)
                get_hid(ch)
                stack.append(ch)
        else:
            for a in st.legal_actions():
                ch = st.child(a)
                get_hid(ch)
                stack.append(ch)

    assert len(nodes) == len(ctree.hist_is_terminal), "CompiledTree node count mismatch"
    chance_slot_to_action = np.full((len(nodes), ctree.chance_width), -1, dtype=np.int32)
    for hid, st in enumerate(nodes):
        if st.is_chance_node():
            for slot, (a, _) in enumerate(st.chance_outcomes()):
                chance_slot_to_action[hid, slot] = int(a)
    num_priv_types = 12 if ctree.game_key == "univ_6r2s" else 6
    return HistoryTreeIndex(
        game_key=ctree.game_key,
        hist_to_hid=hist_to_hid,
        chance_slot_to_action=chance_slot_to_action,
        hid_history=hid_history,
        num_priv_types=num_priv_types,
    )


@dataclass
class VisibleHandRecord:
    """One visible hand expanded into all compatible hidden-type opponent trajectories."""

    obs_seat: int
    own_priv: int
    true_opp_priv: int
    board_card: int | None
    is_showdown: bool
    compat_types: tuple[int, ...]
    compat_log_priors: tuple[float, ...]
    # For each compatible type z: list of (opp_info_idx, opp_action) along the visible prefix
    compat_steps: tuple[tuple[tuple[int, int], ...], ...]


def _extract_compatible_branches(
    ctree: CompiledTree,
    hindex: HistoryTreeIndex,
    obs_seat: int,
    own_priv: int,
    true_opp_priv: int,
    public_events: list[tuple[str, int]],
    board_card: int | None,
    is_showdown: bool,
    masked: bool,
) -> VisibleHandRecord:
    opp_seat = 1 - obs_seat
    if (not masked) and is_showdown:
        compat = (true_opp_priv,)
    elif ctree.game_key == "univ_6r2s":
        compat = tuple(
            z for z in range(12) if z != own_priv and (board_card is None or z != board_card)
        )
    else:
        compat = tuple(range(6))

    log_prior = -float(np.log(len(compat)))
    compat_log_priors = tuple(log_prior for _ in compat)
    compat_steps: list[tuple[tuple[int, int], ...]] = []

    for z in compat:
        c0 = own_priv if obs_seat == 0 else z
        c1 = z if obs_seat == 0 else own_priv
        prefix = [c0, c1]
        steps: list[tuple[int, int]] = []
        for kind, ev in public_events:
            hid = hindex.hist_to_hid[tuple(prefix)]
            if kind == "A":
                seat = int(ctree.hist_player[hid])
                if seat == opp_seat:
                    ii = int(ctree.hist_info_idx[hid])
                    assert ctree.legal_masks[ii, ev], f"Illegal action {ev} at info {ii}"
                    steps.append((ii, ev))
            prefix.append(ev)
        compat_steps.append(tuple(steps))

    return VisibleHandRecord(
        obs_seat=obs_seat,
        own_priv=own_priv,
        true_opp_priv=true_opp_priv,
        board_card=board_card,
        is_showdown=is_showdown,
        compat_types=compat,
        compat_log_priors=compat_log_priors,
        compat_steps=tuple(compat_steps),
    )


def sample_visible_hands(
    ctree: CompiledTree,
    hindex: HistoryTreeIndex,
    logger_pol: np.ndarray,
    opp_pol: np.ndarray,
    num_hands: int,
    seed: int,
    masked: bool = False,
) -> list[VisibleHandRecord]:
    """Sample num_hands alternating-seat visible hands against opp_pol."""
    rng = np.random.default_rng(int(seed))
    records: list[VisibleHandRecord] = []

    for t in range(num_hands):
        obs_seat = t % 2
        opp_seat = 1 - obs_seat
        hid = 0
        # Two initial private chance draws
        priv = [0, 0]
        for seat_c in (0, 1):
            probs = ctree.hist_chance_prob[hid]
            valid = probs > 0.0
            slots = np.flatnonzero(valid)
            slot = int(rng.choice(slots, p=probs[slots]))
            priv[seat_c] = int(hindex.chance_slot_to_action[hid, slot])
            hid = int(ctree.hist_chance_to_child[hid, slot])

        public_events: list[tuple[str, int]] = []
        board_card: int | None = None
        last_action = -1

        while not ctree.hist_is_terminal[hid]:
            if ctree.hist_is_chance[hid]:
                probs = ctree.hist_chance_prob[hid]
                slots = np.flatnonzero(probs > 0.0)
                slot = int(rng.choice(slots, p=probs[slots]))
                ev = int(hindex.chance_slot_to_action[hid, slot])
                board_card = ev
                public_events.append(("B", ev))
                hid = int(ctree.hist_chance_to_child[hid, slot])
            else:
                seat = int(ctree.hist_player[hid])
                ii = int(ctree.hist_info_idx[hid])
                row = logger_pol[ii] if seat == obs_seat else opp_pol[ii]
                legal = np.flatnonzero(ctree.legal_masks[ii])
                p_leg = row[legal]
                p_leg = p_leg / p_leg.sum()
                act = int(rng.choice(legal, p=p_leg))
                last_action = act
                public_events.append(("A", act))
                hid = int(ctree.hist_action_to_child[hid, act])

        if ctree.game_key == "univ_6r2s":
            is_showdown = last_action != 0  # 0 is Fold in universal_poker
        else:
            is_showdown = True  # Liar's Dice always ends in challenge revealing dice

        records.append(
            _extract_compatible_branches(
                ctree=ctree,
                hindex=hindex,
                obs_seat=obs_seat,
                own_priv=priv[obs_seat],
                true_opp_priv=priv[opp_seat],
                public_events=public_events,
                board_card=board_card,
                is_showdown=is_showdown,
                masked=masked,
            )
        )
    return records


def hash_visible_hands(records: list[VisibleHandRecord]) -> str:
    """Deterministic SHA-256 over sampled visible hand records (excluding hidden truth)."""
    h = sha256()
    for r in records:
        payload = (r.obs_seat, r.own_priv, r.board_card, r.is_showdown, r.compat_types, r.compat_steps)
        h.update(repr(payload).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


@dataclass
class PackedMarginalBatch:
    """Vectorized batch representation for exact marginal NLL over hidden opponent types."""

    num_hands: int
    max_compat: int
    step_info_idx: Any      # LongTensor [M]
    step_action: Any        # LongTensor [M]
    step_flat_branch: Any   # LongTensor [M], index into [num_hands * max_compat]
    branch_log_prior: Any   # FloatTensor [num_hands, max_compat] (-inf for padded slots)


def pack_marginal_batch(records: list[VisibleHandRecord], device: Any) -> PackedMarginalBatch:
    if torch is None:
        raise ImportError("PyTorch is required to pack marginal NLL batches")
    num_hands = len(records)
    max_compat = max(len(r.compat_types) for r in records)
    prior = np.full((num_hands, max_compat), -1e30, dtype=np.float32)

    step_infos: list[int] = []
    step_acts: list[int] = []
    step_branches: list[int] = []

    for hi, rec in enumerate(records):
        for bi, (lp, steps) in enumerate(zip(rec.compat_log_priors, rec.compat_steps)):
            prior[hi, bi] = float(lp)
            flat_b = hi * max_compat + bi
            for ii, act in steps:
                step_infos.append(ii)
                step_acts.append(act)
                step_branches.append(flat_b)

    return PackedMarginalBatch(
        num_hands=num_hands,
        max_compat=max_compat,
        step_info_idx=torch.tensor(step_infos, dtype=torch.long, device=device),
        step_action=torch.tensor(step_acts, dtype=torch.long, device=device),
        step_flat_branch=torch.tensor(step_branches, dtype=torch.long, device=device),
        branch_log_prior=torch.from_numpy(prior).to(device=device),
    )


def marginal_nll_loss(
    model: Any,
    info_tensors_dev: Any,
    legal_masks_dev: Any,
    batch: PackedMarginalBatch,
) -> Any:
    """Compute exact mean visible-trajectory marginal negative log-likelihood."""
    neg_inf = torch.tensor(-1e9, device=info_tensors_dev.device, dtype=torch.float32)
    if batch.step_info_idx.numel() == 0:
        hand_ll = torch.logsumexp(batch.branch_log_prior, dim=1)
        return -hand_ll.mean()

    uniq_idx, inv = torch.unique(batch.step_info_idx, return_inverse=True)
    logits = model(info_tensors_dev[uniq_idx])
    masked_logits = torch.where(legal_masks_dev[uniq_idx], logits, neg_inf)
    log_probs = F_nn.log_softmax(masked_logits, dim=-1)
    step_ll = log_probs[inv, batch.step_action]

    branch_ll = batch.branch_log_prior.reshape(-1).clone()
    branch_ll.scatter_add_(0, batch.step_flat_branch, step_ll)
    hand_ll = torch.logsumexp(branch_ll.view(batch.num_hands, batch.max_compat), dim=1)
    return -hand_ll.mean()


def evaluate_marginal_nll(
    model: Any,
    ctree: CompiledTree,
    records: list[VisibleHandRecord],
    device: Any,
) -> float:
    """Evaluate exact mean marginal NLL on a validation set without gradient tracking."""
    model.eval()
    info_t = torch.from_numpy(ctree.info_tensors).to(device=device, dtype=torch.float32)
    mask_t = torch.from_numpy(ctree.legal_masks).to(device=device)
    packed = pack_marginal_batch(records, device=device)
    with torch.no_grad():
        val = marginal_nll_loss(model, info_t, mask_t, packed)
    return float(val.item())


def train_neural_opponent(
    ctree: CompiledTree,
    train_records: list[VisibleHandRecord],
    val_records: list[VisibleHandRecord] | None,
    capacity: str,
    train_seed: int,
    device_str: str = "cpu",
    lr: float = 1e-3,
    batch_size: int = 64,
    epochs: int = 20,
    smooth: float = 0.05,
) -> tuple[Any, np.ndarray, dict[str, Any]]:
    """Train S/M neural opponent predictor from scratch via exact marginal NLL."""
    if torch is None:
        raise ImportError("PyTorch is required to train neural opponents")
    device = torch.device(device_str)
    torch.manual_seed(int(train_seed) % (2**31 - 1))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(train_seed) % (2**31 - 1))

    model = OpponentModelNet(ctree.info_dim, ctree.num_actions, capacity=capacity).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    info_t = torch.from_numpy(ctree.info_tensors).to(device=device, dtype=torch.float32)
    mask_t = torch.from_numpy(ctree.legal_masks).to(device=device)

    rng = np.random.default_rng(int(train_seed))
    n = len(train_records)
    epoch_losses: list[float] = []

    model.train()
    for _ in range(epochs):
        order = rng.permutation(n)
        tot_loss = 0.0
        tot_count = 0
        for start in range(0, n, batch_size):
            idxs = order[start : start + batch_size]
            sub = [train_records[int(i)] for i in idxs]
            packed = pack_marginal_batch(sub, device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = marginal_nll_loss(model, info_t, mask_t, packed)
            loss.backward()
            optimizer.step()
            tot_loss += float(loss.item()) * len(sub)
            tot_count += len(sub)
        epoch_losses.append(tot_loss / max(1, tot_count))

    model.eval()
    neg_inf = torch.tensor(-1e9, device=device, dtype=torch.float32)
    with torch.no_grad():
        logits = model(info_t)
        masked_logits = torch.where(mask_t, logits, neg_inf)
        probs = torch.softmax(masked_logits, dim=-1).cpu().numpy().astype(np.float64)
    fitted_pol = apply_legal_smoothing(ctree, probs, smooth=smooth)

    val_nll = evaluate_marginal_nll(model, ctree, val_records, device) if val_records else None
    metrics = {
        "capacity": capacity,
        "train_hands": n,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "initial_train_nll": round(epoch_losses[0], 6),
        "final_train_nll": round(epoch_losses[-1], 6),
        "val_nll": round(val_nll, 6) if val_nll is not None else None,
        "device": str(device),
    }
    return model, fitted_pol, metrics


def verify_cpu_gpu_fp32_parity(ctree: CompiledTree, capacity: str, seed: int = 31001) -> dict[str, Any]:
    """Verify CPU vs CUDA FP32 masked probabilities agree within <= 1e-5."""
    if torch is None or not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for CPU/GPU FP32 parity check")
    torch.manual_seed(int(seed))
    net_cpu = OpponentModelNet(ctree.info_dim, ctree.num_actions, capacity=capacity).eval()
    net_gpu = OpponentModelNet(ctree.info_dim, ctree.num_actions, capacity=capacity).eval().cuda()
    net_gpu.load_state_dict(net_cpu.state_dict())

    x_cpu = torch.from_numpy(ctree.info_tensors).to(dtype=torch.float32)
    m_cpu = torch.from_numpy(ctree.legal_masks)
    x_gpu = x_cpu.cuda()
    m_gpu = m_cpu.cuda()

    with torch.no_grad():
        lc = net_cpu(x_cpu)
        pc = torch.softmax(torch.where(m_cpu, lc, torch.tensor(-1e9)), dim=-1).numpy()
        lg = net_gpu(x_gpu)
        pg = torch.softmax(torch.where(m_gpu, lg, torch.tensor(-1e9, device="cuda")), dim=-1).cpu().numpy()

    max_abs_err = float(np.max(np.abs(pc - pg)))
    illegal_max_gpu = float(np.max(np.abs(pg[~ctree.legal_masks]))) if (~ctree.legal_masks).any() else 0.0
    assert max_abs_err <= 1e-5, f"CPU/GPU FP32 parity failed: {max_abs_err} > 1e-5"
    assert illegal_max_gpu < 1e-6, f"Illegal probability leak on GPU: {illegal_max_gpu}"
    return {
        "capacity": capacity,
        "max_abs_prob_diff": max_abs_err,
        "max_illegal_prob_gpu": illegal_max_gpu,
        "passed_1e5_gate": max_abs_err <= 1e-5,
    }
