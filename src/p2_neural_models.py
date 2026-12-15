"""P2 causal prefix sequence encoding and S / M / L neural opponent architectures.

Architectures strictly match docs/p2-gatekeeper-ruling.md:
- S: 2-layer 64 ReLU MLP over [info_tensor, legal_mask].
- M: 1-layer 128 GRU over strictly causal prefix tokens [seat, own_priv, public_events...] + legal_mask.
- L: StratFormer-lite 4-layer 4-head causal Transformer (d_model=128, d_ff=512) over the same
     strictly causal prefix tokens + legal_mask.

Includes exact visible-trajectory marginal NLL training, validation NLL, CPU/GPU FP32 parity
check (<= 1e-5), and batched inference speedup benchmarking (5 warmup, 20 repeats).
"""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import numpy as np

from src.p2_stage1_engine import CompiledTree, HAS_TORCH, apply_legal_smoothing
from src.p2_stage1_train import (
    HistoryTreeIndex,
    PackedMarginalBatch,
    VisibleHandRecord,
    build_history_index,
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
        assert len(hist) >= 2
        tokens = [seat_off + seat, priv_off + int(hist[seat])]
        for k in range(2, len(hist)):
            parent_hid = hindex.hist_to_hid[hist[:k]]
            ev = int(hist[k])
            if ctree.hist_is_chance[parent_hid]:
                assert num_board > 0
                tokens.append(board_off + ev)
            else:
                actor = int(ctree.hist_player[parent_hid])
                tokens.append(act_off + actor * ctree.num_actions + ev)
        tok_tup = tuple(tokens)
        prev = info_seqs[ii]
        if prev is None:
            info_seqs[ii] = tok_tup
        else:
            assert prev == tok_tup, f"Hidden-state leakage in infoset {ii}: {prev} != {tok_tup}"

    assert all(s is not None for s in info_seqs), "Unvisited infoset in build_prefix_features"
    unique_seqs = set(info_seqs)
    assert len(unique_seqs) == num_infos, f"Prefix sequence collision: {len(unique_seqs)} != {num_infos}"

    max_len = max(len(s) for s in info_seqs if s is not None)
    seq_tokens = np.zeros((num_infos, max_len), dtype=np.int64)
    seq_lens = np.zeros(num_infos, dtype=np.int64)
    for ii, s in enumerate(info_seqs):
        assert s is not None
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
    )


def _require_torch():
    if torch is None or nn is None:
        raise ImportError("PyTorch is required for P2 neural models")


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
    neg_inf = torch.tensor(-1e9, device=info_t.device, dtype=torch.float32)
    if batch.step_info_idx.numel() == 0:
        return -torch.logsumexp(batch.branch_log_prior, dim=1).mean()

    uniq_idx, inv = torch.unique(batch.step_info_idx, return_inverse=True)
    logits = model(info_t[uniq_idx], mask_t[uniq_idx], seq_t[uniq_idx], len_t[uniq_idx])
    masked_logits = torch.where(mask_t[uniq_idx], logits, neg_inf)
    log_probs = F_nn.log_softmax(masked_logits, dim=-1)
    step_ll = log_probs[inv, batch.step_action]

    branch_ll = batch.branch_log_prior.reshape(-1).clone()
    branch_ll.scatter_add_(0, batch.step_flat_branch, step_ll)
    hand_ll = torch.logsumexp(branch_ll.view(batch.num_hands, batch.max_compat), dim=1)
    return -hand_ll.mean()


def evaluate_marginal_nll_prefix(
    model: Any,
    feats: PrefixFeatureTable,
    records: list[VisibleHandRecord],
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
    """Run batched masked inference over all infosets and return [num_infos, num_actions] float64."""
    _require_torch()
    model.eval()
    num_i = len(ctree.info_keys)
    probs = np.zeros((num_i, ctree.num_actions), dtype=np.float64)
    neg_inf = torch.tensor(-1e9, device=device, dtype=torch.float32)

    with torch.no_grad():
        for start in range(0, num_i, chunk_size):
            end = min(num_i, start + chunk_size)
            ix = torch.from_numpy(feats.info_tensors[start:end]).to(device=device, dtype=torch.float32)
            mk = torch.from_numpy(feats.legal_masks[start:end]).to(device=device)
            st = torch.from_numpy(feats.seq_tokens[start:end]).to(device=device, dtype=torch.long)
            sl = torch.from_numpy(feats.seq_lens[start:end]).to(device=device, dtype=torch.long)
            logits = model(ix, mk, st, sl)
            masked = torch.where(mk, logits, neg_inf)
            probs[start:end] = torch.softmax(masked, dim=-1).cpu().numpy().astype(np.float64)
    return apply_legal_smoothing(ctree, probs, smooth=smooth)


def train_p2_neural_opponent(
    ctree: CompiledTree,
    feats: PrefixFeatureTable,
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
    val_nll = evaluate_marginal_nll_prefix(model, feats, val_records, device) if val_records else None
    metrics = {
        "capacity": capacity,
        "num_params": count_parameters(model),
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


def verify_p2_cpu_gpu_fp32_parity(
    feats: PrefixFeatureTable,
    capacity: str,
    seed: int = 31001,
    sample_rows: int = 1024,
) -> dict[str, Any]:
    """Verify CPU vs CUDA FP32 masked probability parity (<= 1e-5) for S/M/L."""
    _require_torch()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for CPU/GPU FP32 parity check")
    torch.manual_seed(int(seed))
    net_cpu = build_p2_model(capacity, feats).eval()
    net_gpu = build_p2_model(capacity, feats).eval().cuda()
    net_gpu.load_state_dict(net_cpu.state_dict())

    n = min(sample_rows, feats.info_tensors.shape[0])
    ix_c = torch.from_numpy(feats.info_tensors[:n]).to(dtype=torch.float32)
    mk_c = torch.from_numpy(feats.legal_masks[:n])
    st_c = torch.from_numpy(feats.seq_tokens[:n]).to(dtype=torch.long)
    sl_c = torch.from_numpy(feats.seq_lens[:n]).to(dtype=torch.long)

    ix_g, mk_g, st_g, sl_g = ix_c.cuda(), mk_c.cuda(), st_c.cuda(), sl_c.cuda()
    with torch.no_grad():
        lc = net_cpu(ix_c, mk_c, st_c, sl_c)
        pc = torch.softmax(torch.where(mk_c, lc, torch.tensor(-1e9)), dim=-1).numpy()
        lg = net_gpu(ix_g, mk_g, st_g, sl_g)
        pg = torch.softmax(torch.where(mk_g, lg, torch.tensor(-1e9, device="cuda")), dim=-1).cpu().numpy()

    max_abs = float(np.max(np.abs(pc - pg)))
    illeg = float(np.max(np.abs(pg[~feats.legal_masks[:n]]))) if (~feats.legal_masks[:n]).any() else 0.0
    assert max_abs <= 1e-5, f"CPU/GPU FP32 parity failed for {capacity}: {max_abs} > 1e-5"
    assert illeg < 1e-6, f"Illegal action probability leak on GPU: {illeg}"
    return {
        "capacity": capacity,
        "sample_rows": int(n),
        "max_abs_prob_diff": max_abs,
        "max_illegal_prob_gpu": illeg,
        "passed_1e5_gate": max_abs <= 1e-5,
    }


def benchmark_p2_batch_inference(
    model: Any,
    feats: PrefixFeatureTable,
    batch_size: int = 1024,
    warmup: int = 5,
    repeats: int = 20,
    use_cuda: bool = False,
) -> dict[str, Any]:
    """Benchmark batched neural forward + legal mask/softmax including host-to-device transfer."""
    _require_torch()
    device = torch.device("cuda" if use_cuda else "cpu")
    model = model.to(device).eval()
    n_rows = feats.info_tensors.shape[0]
    reps = max(1, (batch_size + n_rows - 1) // n_rows)
    ix_np = np.tile(feats.info_tensors, (reps, 1))[:batch_size]
    mk_np = np.tile(feats.legal_masks, (reps, 1))[:batch_size]
    st_np = np.tile(feats.seq_tokens, (reps, 1))[:batch_size]
    sl_np = np.tile(feats.seq_lens, reps)[:batch_size]

    ix_host = torch.from_numpy(ix_np)
    mk_host = torch.from_numpy(mk_np)
    st_host = torch.from_numpy(st_np)
    sl_host = torch.from_numpy(sl_np)
    neg_inf = torch.tensor(-1e9, device=device, dtype=torch.float32)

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
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "device": str(device),
        "capacity": model.capacity,
        "batch_size": int(batch_size),
        "warmup": int(warmup),
        "repeats": int(repeats),
        "median_ms": round(float(np.median(arr)), 6),
        "mean_ms": round(float(np.mean(arr)), 6),
        "p95_ms": round(float(np.percentile(arr, 95)), 6),
    }
