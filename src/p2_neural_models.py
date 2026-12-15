"""P2 causal prefix sequence encoding and S / M / L neural opponent architectures.

Architectures strictly match docs/p2-gatekeeper-ruling.md and docs/p2-stage1-prelaunch-audit.md:
- S: 2-layer 64 ReLU MLP over [info_tensor, legal_mask].
- M: 1-layer 128 GRU over strictly causal prefix tokens [seat, own_priv, public_events...] + legal_mask.
- L: StratFormer-lite 4-layer 4-head causal Transformer (d_model=128, d_ff=512) over the same
     strictly causal prefix tokens + legal_mask.

Includes exact visible-trajectory marginal NLL training, raw & smoothed validation NLL,
strict full-infoset chunked CPU/GPU FP32 parity verification (explicit mask/finite/support
checks without relying on assert), and unrounded batched inference timing benchmarks sharing
the exact same frozen model weights and deterministic row indices.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import math
import time
from typing import Any, Sequence

import numpy as np

from src.p2_opponents import check_policy, table_sha256
from src.p2_stage1_engine import CompiledTree, HAS_TORCH, apply_legal_smoothing
from src.p2_stage1_train import (
    HistoryTreeIndex,
    PackedMarginalBatch,
    VisibleHandRecord,
    build_history_index,
    exact_table_marginal_nll,
    pack_marginal_batch,
)

if HAS_TORCH:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F_nn
else:  # pragma: no cover
    torch = None
    nn = None
    F_nn = None

ALL_CAPACITIES = ("S", "M", "L")


@dataclass
class PrefixFeatureTable:
    """Per-infoset causal token sequences and flat feature tensors (0 collisions verified)."""

    game_key: str
    vocab_size: int
    max_seq_len: int
    seq_tokens: np.ndarray   # [num_infos, max_seq_len] int64 (0 = PAD)
    seq_lens: np.ndarray     # [num_infos] int64 (>= 2)
    info_tensors: np.ndarray # [num_infos, info_dim] float32
    legal_masks: np.ndarray  # [num_infos, num_actions] bool
    num_priv_types: int


def build_prefix_features(
    ctree: CompiledTree,
    hindex: HistoryTreeIndex | None = None,
) -> PrefixFeatureTable:
    """Construct strictly causal token sequences for every infoset and verify 0 collisions."""
    if hindex is None:
        hindex = build_history_index(ctree)

    num_infos = len(ctree.info_keys)
    num_priv = hindex.num_priv_types
    num_board = 12 if ctree.game_key == "univ_6r2s" else 0
    seat_off = 1
    priv_off = seat_off + 2
    board_off = priv_off + num_priv
    act_off = board_off + num_board
    vocab_size = act_off + 2 * ctree.num_actions

    info_seqs: list[tuple[int, ...] | None] = [None] * num_infos
    for hid, hist in enumerate(hindex.hid_history):
        ii = int(ctree.hist_info_idx[hid])
        if ii < 0:
            continue
        seat = int(ctree.hist_player[hid])
        if len(hist) < 2:
            raise ValueError(f"History too short at decision node {hid}")
        tokens = [seat_off + seat, priv_off + int(hist[seat])]
        for k in range(2, len(hist)):
            parent_hid = hindex.hist_to_hid[hist[:k]]
            ev = int(hist[k])
            if ctree.hist_is_chance[parent_hid]:
                if num_board <= 0:
                    raise ValueError(f"Unexpected board chance event in {ctree.game_key}")
                tokens.append(board_off + ev)
            else:
                actor = int(ctree.hist_player[parent_hid])
                tokens.append(act_off + actor * ctree.num_actions + ev)
        tok_tup = tuple(tokens)
        prev = info_seqs[ii]
        if prev is None:
            info_seqs[ii] = tok_tup
        elif prev != tok_tup:
            raise ValueError(f"Hidden-state leakage in infoset {ii}: {prev} != {tok_tup}")

    if any(s is None for s in info_seqs):
        raise ValueError("Unvisited infoset in build_prefix_features")
    unique_seqs = set(info_seqs)
    if len(unique_seqs) != num_infos:
        raise ValueError(f"Prefix sequence collision: {len(unique_seqs)} != {num_infos}")

    max_len = max(len(s) for s in info_seqs if s is not None)
    seq_tokens = np.zeros((num_infos, max_len), dtype=np.int64)
    seq_lens = np.zeros(num_infos, dtype=np.int64)
    for ii, s in enumerate(info_seqs):
        if s is None:
            raise ValueError(f"Missing sequence for infoset {ii}")
        seq_lens[ii] = len(s)
        seq_tokens[ii, : len(s)] = s

    return PrefixFeatureTable(
        game_key=ctree.game_key,
        vocab_size=vocab_size,
        max_seq_len=max_len,
        seq_tokens=seq_tokens,
        seq_lens=seq_lens,
        info_tensors=ctree.info_tensors.astype(np.float32, copy=False),
        legal_masks=ctree.legal_masks.astype(bool, copy=False),
        num_priv_types=num_priv,
    )


def select_benchmark_row_indices(feats: PrefixFeatureTable, batch_size: int) -> np.ndarray:
    """Deterministic evenly-spaced row indices maximizing private-type coverage on fixed batch_size."""
    n_rows = feats.info_tensors.shape[0]
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if batch_size <= n_rows:
        return np.linspace(0, n_rows - 1, num=batch_size, dtype=np.int64)
    reps = (batch_size + n_rows - 1) // n_rows
    return np.tile(np.arange(n_rows, dtype=np.int64), reps)[:batch_size]


def private_type_coverage(feats: PrefixFeatureTable, row_indices: np.ndarray) -> dict[str, Any]:
    """Report how many distinct private-type tokens are covered by row_indices."""
    priv_tokens = feats.seq_tokens[row_indices, 1]
    uniq = sorted(int(x) for x in np.unique(priv_tokens))
    return {
        "covered": len(uniq),
        "total": int(feats.num_priv_types),
        "tokens": uniq,
    }


def _require_torch():
    if torch is None or nn is None:
        raise ImportError("PyTorch is required for P2 neural models")


def model_state_sha256(model: Any) -> str:
    """Deterministic SHA-256 over a PyTorch model state_dict (sorted keys, C-order <f4)."""
    _require_torch()
    h = sha256()
    sd = model.state_dict()
    for k in sorted(sd.keys()):
        arr = np.ascontiguousarray(sd[k].detach().cpu().numpy(), dtype="<f4")
        h.update(k.encode("utf-8"))
        h.update(b":")
        h.update(str(arr.shape).encode("ascii"))
        h.update(b":")
        h.update(arr.tobytes(order="C"))
    return h.hexdigest()


if nn is not None:

    class P2NeuralOpponentModel(nn.Module):
        """Unified S (MLP-64) / M (GRU-128) / L (StratFormer-lite 4L-4H-128-512) predictor."""

        def __init__(
            self,
            capacity: str,
            info_dim: int,
            num_actions: int,
            vocab_size: int,
            max_seq_len: int,
        ):
            super().__init__()
            if capacity not in ALL_CAPACITIES:
                raise ValueError(f"Unsupported capacity: {capacity!r}")
            self.capacity = capacity
            self.info_dim = int(info_dim)
            self.num_actions = int(num_actions)
            self.vocab_size = int(vocab_size)
            self.max_seq_len = int(max_seq_len)

            if capacity == "S":
                self.net = nn.Sequential(
                    nn.Linear(info_dim + num_actions, 64),
                    nn.ReLU(),
                    nn.Linear(64, 64),
                    nn.ReLU(),
                    nn.Linear(64, num_actions),
                )
            elif capacity == "M":
                self.emb = nn.Embedding(vocab_size, 64, padding_idx=0)
                self.gru = nn.GRU(input_size=64, hidden_size=128, num_layers=1, batch_first=True)
                self.head = nn.Linear(128 + num_actions, num_actions)
            else:  # capacity == "L" (StratFormer-lite: 4 layers, 4 heads, d_model=128, FFN=512)
                self.d_model = 128
                self.tok_emb = nn.Embedding(vocab_size, self.d_model, padding_idx=0)
                self.pos_emb = nn.Embedding(max_seq_len, self.d_model)
                layer = nn.TransformerEncoderLayer(
                    d_model=self.d_model,
                    nhead=4,
                    dim_feedforward=512,
                    dropout=0.0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                self.encoder = nn.TransformerEncoder(layer, num_layers=4, enable_nested_tensor=False)
                self.norm = nn.LayerNorm(self.d_model)
                self.head = nn.Linear(self.d_model + num_actions, num_actions)
                causal = torch.triu(torch.full((max_seq_len, max_seq_len), float("-inf")), diagonal=1)
                self.register_buffer("causal_mask", causal, persistent=False)

        def forward(
            self,
            info_x: torch.Tensor,
            legal_mask: torch.Tensor,
            seq_tokens: torch.Tensor,
            seq_lens: torch.Tensor,
        ) -> torch.Tensor:
            mask_f = legal_mask.to(dtype=info_x.dtype)
            if self.capacity == "S":
                return self.net(torch.cat([info_x, mask_f], dim=-1))

            bsz, seq_len = seq_tokens.shape
            last_idx = (seq_lens - 1).clamp(min=0, max=seq_len - 1)
            batch_arange = torch.arange(bsz, device=seq_tokens.device)

            if self.capacity == "M":
                emb = self.emb(seq_tokens)
                out, _ = self.gru(emb)
                last_h = out[batch_arange, last_idx]
                return self.head(torch.cat([last_h, mask_f], dim=-1))

            pos = torch.arange(seq_len, device=seq_tokens.device).unsqueeze(0)
            x = self.tok_emb(seq_tokens) + self.pos_emb(pos)
            key_pad = torch.zeros_like(seq_tokens, dtype=x.dtype).masked_fill(seq_tokens == 0, float("-inf"))
            causal = self.causal_mask[:seq_len, :seq_len]
            h = self.encoder(x, mask=causal, src_key_padding_mask=key_pad)
            last_h = self.norm(h[batch_arange, last_idx])
            return self.head(torch.cat([last_h, mask_f], dim=-1))

else:  # pragma: no cover

    class P2NeuralOpponentModel:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            _require_torch()


def build_p2_model(capacity: str, feats: PrefixFeatureTable) -> Any:
    _require_torch()
    return P2NeuralOpponentModel(
        capacity=capacity,
        info_dim=int(feats.info_tensors.shape[1]),
        num_actions=int(feats.legal_masks.shape[1]),
        vocab_size=feats.vocab_size,
        max_seq_len=feats.max_seq_len,
    )


def count_parameters(model: Any) -> int:
    _require_torch()
    return int(sum(p.numel() for p in model.parameters()))


def _to_device_features(feats: PrefixFeatureTable, device: Any):
    return (
        torch.from_numpy(feats.info_tensors).to(device=device, dtype=torch.float32),
        torch.from_numpy(feats.legal_masks).to(device=device),
        torch.from_numpy(feats.seq_tokens).to(device=device, dtype=torch.long),
        torch.from_numpy(feats.seq_lens).to(device=device, dtype=torch.long),
    )


def marginal_nll_loss_prefix(
    model: Any,
    info_t: Any,
    mask_t: Any,
    seq_t: Any,
    len_t: Any,
    batch: PackedMarginalBatch,
) -> Any:
    """Exact mean visible-trajectory marginal NLL for prefix-sequence S/M/L models."""
    neg_inf = torch.tensor(float("-inf"), device=info_t.device, dtype=torch.float32)
    if batch.step_info_idx.numel() == 0:
        return -torch.logsumexp(batch.branch_log_prior, dim=1).mean()

    uniq_idx, inv = torch.unique(batch.step_info_idx, return_inverse=True)
    logits = model(info_t[uniq_idx], mask_t[uniq_idx], seq_t[uniq_idx], len_t[uniq_idx])
    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite logits in marginal_nll_loss_prefix")
    masked_logits = torch.where(mask_t[uniq_idx], logits, neg_inf)
    log_probs = F_nn.log_softmax(masked_logits, dim=-1)
    step_ll = log_probs[inv, batch.step_action]

    branch_ll = batch.branch_log_prior.reshape(-1).clone()
    branch_ll.scatter_add_(0, batch.step_flat_branch, step_ll)
    hand_ll = torch.logsumexp(branch_ll.view(batch.num_hands, batch.max_compat), dim=1)
    loss = -hand_ll.mean()
    if not torch.isfinite(loss):
        raise ValueError(f"Non-finite prefix marginal NLL loss: {loss.item()}")
    return loss


def evaluate_marginal_nll_prefix(
    model: Any,
    feats: PrefixFeatureTable,
    records: Sequence[VisibleHandRecord],
    device: Any,
) -> float:
    _require_torch()
    model.eval()
    info_t, mask_t, seq_t, len_t = _to_device_features(feats, device)
    packed = pack_marginal_batch(records, device=device)
    with torch.no_grad():
        val = marginal_nll_loss_prefix(model, info_t, mask_t, seq_t, len_t, packed)
    return float(val.item())


def predict_policy_table(
    model: Any,
    ctree: CompiledTree,
    feats: PrefixFeatureTable,
    device: Any,
    smooth: float = 0.05,
    chunk_size: int = 2048,
) -> np.ndarray:
    """Run batched masked inference over all infosets and return frozen float64 table."""
    _require_torch()
    model.eval()
    num_i = len(ctree.info_keys)
    raw_probs = np.zeros((num_i, ctree.num_actions), dtype=np.float64)
    neg_inf = torch.tensor(float("-inf"), device=device, dtype=torch.float32)

    with torch.no_grad():
        for start in range(0, num_i, chunk_size):
            end = min(num_i, start + chunk_size)
            ix = torch.from_numpy(feats.info_tensors[start:end]).to(device=device, dtype=torch.float32)
            mk = torch.from_numpy(feats.legal_masks[start:end]).to(device=device)
            st = torch.from_numpy(feats.seq_tokens[start:end]).to(device=device, dtype=torch.long)
            sl = torch.from_numpy(feats.seq_lens[start:end]).to(device=device, dtype=torch.long)
            logits = model(ix, mk, st, sl)
            if not torch.isfinite(logits).all():
                raise ValueError(f"Non-finite logits in predict_policy_table chunk [{start}:{end}]")
            masked = torch.where(mk, logits, neg_inf)
            chunk_p = torch.softmax(masked, dim=-1).cpu().numpy().astype(np.float64)
            if not np.isfinite(chunk_p).all():
                raise ValueError(f"Non-finite softmax probabilities in chunk [{start}:{end}]")
            raw_probs[start:end] = chunk_p

    if (not np.isfinite(raw_probs).all()) or np.any(raw_probs < 0) or np.any(raw_probs[~ctree.legal_masks] != 0) or float(np.max(np.abs(raw_probs.sum(axis=1) - 1.0))) > 1e-5:
        raise ValueError("Invalid FP32 softmax probabilities before smoothing")
    fitted = apply_legal_smoothing(ctree, raw_probs, smooth=smooth)
    check_policy(ctree, fitted, full_support=(smooth > 0.0))
    if smooth > 0.0:
        k_vec = ctree.legal_masks.sum(axis=1).astype(np.float64)
        row_mins = np.where(ctree.legal_masks, fitted, np.inf).min(axis=1)
        if np.any(row_mins < smooth / k_vec - 1e-12):
            raise ValueError("Smoothed fitted policy violated smooth/k legal floor")
    fitted.setflags(write=False)
    return fitted


def train_p2_neural_opponent(
    ctree: CompiledTree,
    feats: PrefixFeatureTable,
    train_records: Sequence[VisibleHandRecord],
    val_records: Sequence[VisibleHandRecord] | None,
    capacity: str,
    train_seed: int,
    device_str: str = "cpu",
    lr: float = 1e-3,
    batch_size: int = 64,
    epochs: int = 20,
    smooth: float = 0.05,
) -> tuple[Any, np.ndarray, dict[str, Any]]:
    """Train S/M/L prefix-sequence neural opponent model from scratch via exact marginal NLL."""
    _require_torch()
    device = torch.device(device_str)
    torch_seed = int(train_seed) % (2**31 - 1)
    torch.manual_seed(torch_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(torch_seed)

    model = build_p2_model(capacity, feats).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    info_t, mask_t, seq_t, len_t = _to_device_features(feats, device)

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
            loss = marginal_nll_loss_prefix(model, info_t, mask_t, seq_t, len_t, packed)
            loss.backward()
            optimizer.step()
            tot_loss += float(loss.item()) * len(sub)
            tot_count += len(sub)
        epoch_losses.append(tot_loss / max(1, tot_count))

    fitted_pol = predict_policy_table(model, ctree, feats, device=device, smooth=smooth)
    val_nll_raw = evaluate_marginal_nll_prefix(model, feats, val_records, device) if val_records else None
    val_nll_smoothed = exact_table_marginal_nll(ctree, fitted_pol, val_records) if val_records else None

    metrics = {
        "capacity": capacity,
        "num_params": count_parameters(model),
        "train_hands": n,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "smooth": smooth,
        "initial_train_nll": float(epoch_losses[0]),
        "final_train_nll": float(epoch_losses[-1]),
        "val_nll": float(val_nll_raw) if val_nll_raw is not None else None,
        "val_nll_raw": float(val_nll_raw) if val_nll_raw is not None else None,
        "val_nll_smoothed": float(val_nll_smoothed) if val_nll_smoothed is not None else None,
        "fitted_policy_sha256": table_sha256(fitted_pol),
        "model_state_sha256": model_state_sha256(model),
        "device": str(device),
    }
    return model, fitted_pol, metrics


def verify_p2_cpu_gpu_fp32_parity(
    feats: PrefixFeatureTable,
    capacity: str,
    seed: int = 31001,
    chunk_size: int = 1024,
    model: Any | None = None,
) -> dict[str, Any]:
    """Verify full-infoset chunked CPU vs CUDA FP32 parity (explicit checks, no assert)."""
    _require_torch()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for CPU/GPU FP32 parity check")

    prev_tf32_matmul = bool(torch.backends.cuda.matmul.allow_tf32)
    prev_tf32_cudnn = bool(torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        if model is None:
            torch.manual_seed(int(seed) % (2**31 - 1))
            net_cpu = build_p2_model(capacity, feats).to("cpu").eval()
        else:
            net_cpu = build_p2_model(capacity, feats).to("cpu").eval()
            net_cpu.load_state_dict({k: v.detach().cpu() for k, v in model.state_dict().items()})
        net_gpu = build_p2_model(capacity, feats).to("cuda").eval()
        net_gpu.load_state_dict(net_cpu.state_dict())

        weight_sha = model_state_sha256(net_cpu)
        n_total = int(feats.info_tensors.shape[0])
        neg_inf_c = torch.tensor(float("-inf"), dtype=torch.float32)
        neg_inf_g = torch.tensor(float("-inf"), device="cuda", dtype=torch.float32)

        mask_cpu_eq_tree = True
        mask_gpu_eq_tree = True
        finite_cpu = True
        finite_gpu = True
        max_abs_diff = 0.0
        max_illeg_cpu = 0.0
        max_illeg_gpu = 0.0
        max_row_err_cpu = 0.0
        max_row_err_gpu = 0.0

        with torch.no_grad():
            for start in range(0, n_total, chunk_size):
                end = min(n_total, start + chunk_size)
                mk_tree = feats.legal_masks[start:end]
                ix_c = torch.from_numpy(feats.info_tensors[start:end]).to(dtype=torch.float32)
                mk_c = torch.from_numpy(mk_tree)
                st_c = torch.from_numpy(feats.seq_tokens[start:end]).to(dtype=torch.long)
                sl_c = torch.from_numpy(feats.seq_lens[start:end]).to(dtype=torch.long)

                ix_g, mk_g, st_g, sl_g = ix_c.cuda(), mk_c.cuda(), st_c.cuda(), sl_c.cuda()
                if not np.array_equal(mk_c.numpy(), mk_tree):
                    mask_cpu_eq_tree = False
                if not np.array_equal(mk_g.cpu().numpy(), mk_tree):
                    mask_gpu_eq_tree = False

                lc = net_cpu(ix_c, mk_c, st_c, sl_c)
                pc = torch.softmax(torch.where(mk_c, lc, neg_inf_c), dim=-1).numpy()
                lg = net_gpu(ix_g, mk_g, st_g, sl_g)
                pg = torch.softmax(torch.where(mk_g, lg, neg_inf_g), dim=-1).cpu().numpy()

                if not np.isfinite(pc).all():
                    finite_cpu = False
                if not np.isfinite(pg).all():
                    finite_gpu = False
                if finite_cpu and finite_gpu:
                    max_abs_diff = max(max_abs_diff, float(np.max(np.abs(pc - pg))))
                    max_row_err_cpu = max(max_row_err_cpu, float(np.max(np.abs(pc.sum(axis=1) - 1.0))))
                    max_row_err_gpu = max(max_row_err_gpu, float(np.max(np.abs(pg.sum(axis=1) - 1.0))))
                    if (~mk_tree).any():
                        max_illeg_cpu = max(max_illeg_cpu, float(np.max(np.abs(pc[~mk_tree]))))
                        max_illeg_gpu = max(max_illeg_gpu, float(np.max(np.abs(pg[~mk_tree]))))

        failures: list[str] = []
        if not mask_cpu_eq_tree or not mask_gpu_eq_tree:
            failures.append("mask_mismatch")
        if not finite_cpu or not finite_gpu:
            failures.append("non_finite_probs")
        if max_illeg_cpu != 0.0 or max_illeg_gpu != 0.0:
            failures.append(f"illegal_prob_nonzero(cpu={max_illeg_cpu},gpu={max_illeg_gpu})")
        if max_row_err_cpu > 1e-5 or max_row_err_gpu > 1e-5:
            failures.append(f"row_sum_error(cpu={max_row_err_cpu},gpu={max_row_err_gpu})")
        if max_abs_diff > 1e-5:
            failures.append(f"max_abs_prob_diff={max_abs_diff}>1e-5")

        return {
            "capacity": capacity,
            "model_state_sha256": weight_sha,
            "total_rows_checked": n_total,
            "chunk_size": int(chunk_size),
            "precision": {
                "dtype": "float32",
                "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
                "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
                "autocast_enabled": bool(torch.is_autocast_enabled()),
            },
            "mask_cpu_matches_tree": mask_cpu_eq_tree,
            "mask_gpu_matches_tree": mask_gpu_eq_tree,
            "finite_cpu": finite_cpu,
            "finite_gpu": finite_gpu,
            "max_abs_prob_diff": float(max_abs_diff),
            "max_illegal_prob_cpu": float(max_illeg_cpu),
            "max_illegal_prob_gpu": float(max_illeg_gpu),
            "max_row_sum_err_cpu": float(max_row_err_cpu),
            "max_row_sum_err_gpu": float(max_row_err_gpu),
            "failures": failures,
            "passed_1e5_gate": len(failures) == 0,
        }
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32_matmul
        torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn


def benchmark_p2_batch_inference(
    model: Any,
    feats: PrefixFeatureTable,
    batch_size: int = 1024,
    warmup: int = 5,
    repeats: int = 20,
    use_cuda: bool = False,
    row_indices: np.ndarray | None = None,
) -> dict[str, Any]:
    """Benchmark batched neural forward + legal mask/softmax including H2D/D2H and sync.

    Returns exact unrounded raw timings and median_ms (never rounds before ratio calculation).
    """
    _require_torch()
    device = torch.device("cuda" if use_cuda else "cpu")
    prev_tf32_matmul = bool(torch.backends.cuda.matmul.allow_tf32)
    prev_tf32_cudnn = bool(torch.backends.cudnn.allow_tf32)
    if use_cuda:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    try:
        model = model.to(device).eval()
        weight_sha = model_state_sha256(model)
        if row_indices is None:
            row_indices = select_benchmark_row_indices(feats, batch_size)
        else:
            row_indices = np.asarray(row_indices, dtype=np.int64)
            batch_size = int(len(row_indices))

        ix_host = torch.from_numpy(feats.info_tensors[row_indices].copy())
        mk_host = torch.from_numpy(feats.legal_masks[row_indices].copy())
        st_host = torch.from_numpy(feats.seq_tokens[row_indices].copy())
        sl_host = torch.from_numpy(feats.seq_lens[row_indices].copy())
        neg_inf = torch.tensor(float("-inf"), device=device, dtype=torch.float32)

        def step_fn():
            ix = ix_host.to(device=device, dtype=torch.float32)
            mk = mk_host.to(device=device)
            st = st_host.to(device=device, dtype=torch.long)
            sl = sl_host.to(device=device, dtype=torch.long)
            logits = model(ix, mk, st, sl)
            masked = torch.where(mk, logits, neg_inf)
            out = torch.softmax(masked, dim=-1)
            return out.cpu() if use_cuda else out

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
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if not math.isfinite(dt_ms) or dt_ms <= 0.0:
                    raise ValueError(f"Invalid non-positive or non-finite timing: {dt_ms}")
                times_ms.append(float(dt_ms))

        arr = np.asarray(times_ms, dtype=np.float64)
        idx_sha = sha256(np.ascontiguousarray(row_indices, dtype="<i8").tobytes()).hexdigest()
        return {
            "device": str(device),
            "capacity": model.capacity,
            "model_state_sha256": weight_sha,
            "batch_size": int(batch_size),
            "input_indices_sha256": idx_sha,
            "private_type_coverage": private_type_coverage(feats, row_indices),
            "warmup": int(warmup),
            "repeats": int(repeats),
            "raw_times_ms": times_ms,
            "median_ms": float(np.median(arr)),
            "mean_ms": float(np.mean(arr)),
            "p95_ms": float(np.percentile(arr, 95)),
            "unit": "milliseconds_per_batch_forward_mask_softmax_with_transfer_and_sync",
        }
    finally:
        if use_cuda:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32_matmul
            torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn
