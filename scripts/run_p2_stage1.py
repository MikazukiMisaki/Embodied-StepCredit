"""P2 Stage 1 Pilot Runner — Gatekeeper-compliant supervised launcher and worker.

Implements all P0/P1 requirements in docs/p2-stage1-prelaunch-audit.md:
1. CPU parent holds /tmp/alfworld-a40-shared.lock (LOCK_EX | LOCK_NB), selects and binds
   an explicit NVIDIA A40 UUID, verifies >= 24,576 MiB free VRAM before and inside the lock,
   tracks cumulative Stage 1 (<= 14,400 s) and total (<= 72,000 s) GPU wall time in a ledger,
   launches an isolated worker with CUDA_VISIBLE_DEVICES=<approved_uuid>, enforces hard
   deadline termination (SIGTERM -> SIGKILL of process group) + reaping before unlocking,
   and atomically writes receipts on success, stop, timeout, or failure.
2. Loads and hash-verifies the pinned 1,000-iter CFR+ 5%-smoothed reference policy for both
   games outside the lock; locks the formal Stage 1 matrix (2 games x 2 NFSP seeds x S/M x
   16 batches x 256 hands x 20 epochs x {64,256,1024} x 256 mc_repeats x 10,000 bootstrap).
3. Runs full-infoset chunked CPU/GPU FP32 parity (<= 1e-5, explicit mask/finite/support
   checks) and unrounded 5-warmup/20-repeat batched speedup benchmark (>= 3.0x) sharing the
   exact same frozen model weights and deterministic row indices.
4. Persists complete per-batch R/V for all 4 cells x 3 budgets, NFSP avg weights & table
   hashes, raw & smoothed validation NLL, and runs independent math recomputation checks.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version as pkg_version
import json
import math
import os
from pathlib import Path
import platform
import re
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.p2_opponents import check_policy, layout_sha256, table_sha256  # noqa: E402
from src.p2_stage1_engine import (  # noqa: E402
    PILOT_SEEDS,
    apply_legal_smoothing,
    compile_tree,
    domain_seed,
)
from src.p2_stage1_eval import (  # noqa: E402
    STAGE1_BUDGETS,
    STAGE1_EFFECT_DELTAS,
    build_fast_tree_dp,
    evaluate_four_cells_batch,
    paired_seed_bootstrap_gate,
    verify_stage1_receipt_math,
)
from src.p2_stage1_train import (  # noqa: E402
    build_history_index,
    hash_visible_hands,
    sample_visible_hands,
)

LOCK_PATH = Path("/tmp/alfworld-a40-shared.lock")
DEFAULT_LEDGER_PATH = Path("/tmp/p2_gpu_budget_ledger.json")
MIN_FREE_MIB = 24576
STAGE1_BUDGET_CAP_S = 4 * 3600.0
TOTAL_P2_BUDGET_CAP_S = 20 * 3600.0
CLEANUP_MARGIN_S = 30.0
KILL_GRACE_S = 10.0

GAMES = ("univ_6r2s", "liars_dice_1x6")
FORMAL_CAPACITIES = ("S", "M")
FORMAL_BOOTSTRAP_SEED = 31099
FORMAL_NFSP_EPISODES = 4096
FORMAL_BATCHES = 16
FORMAL_TRAIN_HANDS = 256
FORMAL_VAL_HANDS = 256
FORMAL_EPOCHS = 20
FORMAL_MC_REPEATS = 256
FORMAL_BENCH_BATCH = 1024
FORMAL_BOOTSTRAP_REPS = 10000

PINNED_CFR_PLUS_REF = {
    "univ_6r2s": {
        "raw_avg_sha256": "60f7e782044e74b9419c415081161c378c231db90751b2e317bba8781b162e4a",
        "ref_pol_sha256": "b23bb53a3259fc3a6495909385194eb08b18e748fec1faf4d0d090641f9a8b6f",
    },
    "liars_dice_1x6": {
        "raw_avg_sha256": "16e4fd07dc07be6d1241f6b0027dc3a72efe8d1ed0cb5469e88f69be624ffcf6",
        "ref_pol_sha256": "0f089a134cb3ca23a7bce9b556333c19066ffc5c82b7218476adb0372ddd452a",
    },
}

TRACKED_SOURCES = (
    "docs/p2-gatekeeper-ruling.md",
    "docs/p2-stage1-prelaunch-audit.md",
    "src/p2_stage1_engine.py",
    "src/p2_stage1_train.py",
    "src/p2_stage1_eval.py",
    "src/p2_neural_models.py",
    "src/p2_nfsp.py",
    "scripts/run_p2_stage1.py",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_lf(path: Path) -> str:
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def collect_provenance(root: Path = ROOT) -> dict[str, Any]:
    src_hashes: dict[str, str] = {}
    for rel in TRACKED_SOURCES:
        p = root / rel
        if p.exists():
            src_hashes[rel] = sha256_lf(p)
    git_head = None
    try:
        git_head = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        pass
    env_versions: dict[str, Any] = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "open_spiel": pkg_version("open_spiel"),
        "hostname": platform.node(),
        "cpu_count": os.cpu_count(),
    }
    try:
        env_versions["torch"] = pkg_version("torch")
    except Exception:
        env_versions["torch"] = None
    return {"git_head": git_head, "source_sha256": src_hashes, "env": env_versions}


def atomic_write_json(path: Path, payload: dict[str, Any], write_sidecar: bool = True) -> str:
    """Atomically serialize JSON with allow_nan=False and optionally write .sha256 sidecar."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    digest = sha256(raw).hexdigest()
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    if write_sidecar:
        sidecar = path.with_suffix(path.suffix + ".sha256")
        sidecar.write_text(f"{digest}  {path.name}\n", encoding="utf-8")
    return digest


def verify_writable_output(out_path: Path) -> None:
    """Verify the target receipt path's directory is writable before acquiring any lock."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(out_path.parent), prefix=".probe_", suffix=".tmp")
    os.close(fd)
    os.unlink(tmp_name)


def load_verified_cfr_plus_reference(
    game_key: str,
    ctree: Any,
    root: Path = ROOT,
    cache_dir: Path | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Read-only verification of CPU pool receipt + NPZ cache and derivation of smoothed CFR+ ref_pol."""
    receipt_path = root / "results/p2_dev_cpu_opponents_2026-12-15.json"
    if not receipt_path.exists():
        raise FileNotFoundError(f"Missing CPU pool receipt: {receipt_path}")
    pool_receipt = json.loads(receipt_path.read_bytes())
    entry = pool_receipt["games"][game_key]

    if entry["params"] != ctree.params:
        raise ValueError(f"{game_key}: game params mismatch against CPU pool receipt")
    actual_layout = layout_sha256(ctree)
    if entry["layout_sha256"] != actual_layout:
        raise ValueError(f"{game_key}: layout_sha256 mismatch ({actual_layout} != {entry['layout_sha256']})")

    cdir = cache_dir if cache_dir is not None else (root / "cache")
    npz_path = cdir / entry["cache"]
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing frozen CPU pool cache: {npz_path}")
    npz_bytes = npz_path.read_bytes()
    npz_sha = sha256(npz_bytes).hexdigest()
    if len(npz_bytes) != int(entry["bytes"]) or npz_sha != entry["cache_sha256"]:
        raise ValueError(f"{game_key}: cache SHA-256 or size mismatch at {npz_path}")

    with np.load(npz_path, allow_pickle=False) as archive:
        raw_avg = np.array(archive["avg_cfr_plus"], dtype=np.float64, copy=True)

    raw_sha = table_sha256(raw_avg)
    pinned = PINNED_CFR_PLUS_REF[game_key]
    if raw_sha != entry["average_sha256"]["avg_cfr_plus"] or raw_sha != pinned["raw_avg_sha256"]:
        raise ValueError(f"{game_key}: avg_cfr_plus SHA-256 mismatch ({raw_sha} != {pinned['raw_avg_sha256']})")

    check_policy(ctree, raw_avg, full_support=False)
    ref_pol = apply_legal_smoothing(ctree, raw_avg, smooth=0.05)
    check_policy(ctree, ref_pol, full_support=True)
    ref_sha = table_sha256(ref_pol)
    if ref_sha != pinned["ref_pol_sha256"]:
        raise ValueError(f"{game_key}: derived smoothed ref_pol SHA-256 mismatch ({ref_sha} != {pinned['ref_pol_sha256']})")
    ref_pol.setflags(write=False)

    meta = {
        "game": game_key,
        "cpu_pool_receipt_sha256": sha256(receipt_path.read_bytes()).hexdigest(),
        "cache_file": str(npz_path.name),
        "cache_sha256": npz_sha,
        "layout_sha256": actual_layout,
        "raw_avg_cfr_plus_sha256": raw_sha,
        "ref_pol_sha256": ref_sha,
        "smoothing": 0.05,
    }
    return ref_pol, meta


def query_all_gpus(timeout_s: float = 15.0) -> list[dict[str, Any]]:
    """Query all visible NVIDIA GPUs via nvidia-smi with a hard timeout."""
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,name,memory.used,memory.free,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=max(1.0, float(timeout_s)),
    ).strip()
    gpus: list[dict[str, Any]] = []
    for line in out.splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        gpus.append({
            "index": int(parts[0]),
            "uuid": parts[1],
            "name": parts[2],
            "memory_used_mib": int(parts[3]),
            "memory_free_mib": int(parts[4]),
            "memory_total_mib": int(parts[5]),
            "utilization_gpu": int(parts[6]),
        })
    return gpus


def _is_a40_name(name: str) -> bool:
    return bool(re.search(r"\bA40\b", name, flags=re.IGNORECASE))


def select_a40_device(
    gpus: list[dict[str, Any]],
    target_uuid: str | None = None,
    min_free_mib: int = MIN_FREE_MIB,
) -> tuple[dict[str, Any] | None, str | None]:
    """Select and validate a unique A40 GPU with sufficient free VRAM."""
    if not gpus:
        return None, "no_gpus_detected"
    if target_uuid is not None:
        matches = [g for g in gpus if g["uuid"] == target_uuid]
        if len(matches) != 1:
            return None, f"target_uuid_not_found_or_changed({target_uuid})"
        dev = matches[0]
        if not _is_a40_name(dev["name"]):
            return None, f"wrong_gpu_model({dev['name']})"
    else:
        a40s = [g for g in gpus if _is_a40_name(g["name"])]
        if len(a40s) == 0:
            models = ",".join(g["name"] for g in gpus)
            return None, f"wrong_gpu_model({models})"
        if len(a40s) > 1:
            return None, f"ambiguous_multiple_a40(count={len(a40s)})"
        dev = a40s[0]

    if int(dev["memory_free_mib"]) < int(min_free_mib):
        return dev, f"insufficient_vram({dev['memory_free_mib']}<{min_free_mib})"
    return dev, None


def load_budget_ledger(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {
            "stage1_used_seconds": 0.0,
            "stage2_used_seconds": 0.0,
            "total_used_seconds": 0.0,
            "attempts": [],
        }
    data = json.loads(path.read_bytes())
    s1 = float(data.get("stage1_used_seconds", 0.0))
    s2 = float(data.get("stage2_used_seconds", 0.0))
    return {
        "stage1_used_seconds": s1,
        "stage2_used_seconds": s2,
        "total_used_seconds": s1 + s2,
        "attempts": list(data.get("attempts", [])),
    }


def remaining_stage1_budget(ledger: dict[str, Any]) -> float:
    s1_rem = STAGE1_BUDGET_CAP_S - float(ledger["stage1_used_seconds"])
    tot_rem = TOTAL_P2_BUDGET_CAP_S - float(ledger["total_used_seconds"])
    return max(0.0, min(s1_rem, tot_rem))


def record_budget_attempt(
    ledger_path: Path,
    ledger: dict[str, Any],
    elapsed_seconds: float,
    outcome: str,
    receipt_path: Path,
    gpu_uuid: str | None,
) -> dict[str, Any]:
    elapsed = max(0.0, float(elapsed_seconds))
    ledger["stage1_used_seconds"] = float(ledger["stage1_used_seconds"]) + elapsed
    ledger["total_used_seconds"] = float(ledger["stage1_used_seconds"]) + float(ledger["stage2_used_seconds"])
    ledger["attempts"].append({
        "recorded_utc": utc_now(),
        "stage": "stage1",
        "lock_elapsed_seconds": elapsed,
        "outcome": outcome,
        "gpu_uuid": gpu_uuid,
        "receipt_path": str(receipt_path),
    })
    atomic_write_json(ledger_path, ledger, write_sidecar=False)
    return ledger


def validate_formal_stage1_args(args: argparse.Namespace) -> None:
    """Strictly enforce the locked Stage 1 matrix for formal runs."""
    if args.out is None:
        raise ValueError("Formal Stage 1 requires an explicit --out JSON path")
    caps = tuple(args.capacities)
    if caps != FORMAL_CAPACITIES:
        raise ValueError(f"Formal Stage 1 requires --capacities S M exactly, got {caps}")
    if args.opp_mode != "nfsp":
        raise ValueError(f"Formal Stage 1 requires --opp-mode nfsp, got {args.opp_mode}")
    if int(args.nfsp_episodes) != FORMAL_NFSP_EPISODES:
        raise ValueError(f"Formal Stage 1 requires --nfsp-episodes {FORMAL_NFSP_EPISODES}, got {args.nfsp_episodes}")
    if int(args.batches) != FORMAL_BATCHES:
        raise ValueError(f"Formal Stage 1 requires --batches {FORMAL_BATCHES}, got {args.batches}")
    if int(args.train_hands) != FORMAL_TRAIN_HANDS:
        raise ValueError(f"Formal Stage 1 requires --train-hands {FORMAL_TRAIN_HANDS}, got {args.train_hands}")
    if int(args.val_hands) != FORMAL_VAL_HANDS:
        raise ValueError(f"Formal Stage 1 requires --val-hands {FORMAL_VAL_HANDS}, got {args.val_hands}")
    if int(args.epochs) != FORMAL_EPOCHS:
        raise ValueError(f"Formal Stage 1 requires --epochs {FORMAL_EPOCHS}, got {args.epochs}")
    if int(args.mc_repeats) != FORMAL_MC_REPEATS:
        raise ValueError(f"Formal Stage 1 requires --mc-repeats {FORMAL_MC_REPEATS}, got {args.mc_repeats}")
    if int(args.bench_batch_size) != FORMAL_BENCH_BATCH:
        raise ValueError(f"Formal Stage 1 requires --bench-batch-size {FORMAL_BENCH_BATCH}, got {args.bench_batch_size}")
    if int(args.bootstrap_reps) != FORMAL_BOOTSTRAP_REPS:
        raise ValueError(f"Formal Stage 1 requires --bootstrap-reps {FORMAL_BOOTSTRAP_REPS}, got {args.bootstrap_reps}")
    if int(args.bootstrap_seed) != FORMAL_BOOTSTRAP_SEED:
        raise ValueError(f"Formal Stage 1 requires --bootstrap-seed {FORMAL_BOOTSTRAP_SEED}, got {args.bootstrap_seed}")


def _default_flock(fd: int, op: int) -> None:
    import fcntl

    fcntl.flock(fd, op)


def _terminate_process_group(proc: Any, grace_s: float = KILL_GRACE_S) -> dict[str, Any]:
    """Terminate and reap a worker subprocess (entire process group on POSIX)."""
    actions: list[str] = []
    if proc.poll() is None:
        use_pg = hasattr(os, "killpg") and hasattr(os, "getpgid") and isinstance(getattr(proc, "pid", None), int) and proc.pid > 0
        if use_pg:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                actions.append("sigterm_pgroup")
            except (ProcessLookupError, PermissionError, OSError):
                proc.terminate()
                actions.append("terminate")
        else:
            proc.terminate()
            actions.append("terminate")
        try:
            proc.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            if use_pg:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    actions.append("sigkill_pgroup")
                except (ProcessLookupError, PermissionError, OSError):
                    proc.kill()
                    actions.append("kill")
            else:
                proc.kill()
                actions.append("kill")
            proc.wait(timeout=grace_s)
    return {"terminated": True, "reaped_returncode": proc.returncode, "signals": actions}


def run_supervised_gpu_stage1(
    out_path: Path,
    worker_cmd_builder: Callable[[str, Path, Path], list[str]],
    *,
    lock_path: Path = LOCK_PATH,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    target_uuid: str | None = None,
    cleanup_margin_s: float = CLEANUP_MARGIN_S,
    kill_grace_s: float = KILL_GRACE_S,
    query_fn: Callable[[float], list[dict[str, Any]]] = query_all_gpus,
    clock_fn: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
    flock_fn: Callable[[int, int], None] = _default_flock,
    lock_flags: tuple[int, int] | None = None,
    popen_fn: Callable[..., Any] | None = None,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """CPU-only supervisor: pre-check -> flock -> ledger -> in-lock check -> worker -> reap -> unlock."""
    verify_writable_output(out_path)
    prov = provenance if provenance is not None else collect_provenance()
    started_utc = utc_now()
    ledger = load_budget_ledger(ledger_path)
    rem_before = remaining_stage1_budget(ledger)

    def _finish_no_lock(outcome: str, reason: str, pre_snap: Any = None) -> dict[str, Any]:
        rec = {
            "status": "DEVELOPMENT_ONLY",
            "stage": "P2_STAGE1_PILOT",
            "mode": outcome,
            "formal_gate_eligible": False,
            "stage1_formal_passed": None,
            "effect_gate_status": "not_run",
            "sealed_opponents_touched": False,
            "gpu_used": False,
            "hold_or_failure_reason": reason,
            "pre_lock_gpu_snapshot": pre_snap,
            "in_lock_gpu_snapshot": None,
            "budget": {
                "stage1_used_before_s": ledger["stage1_used_seconds"],
                "total_used_before_s": ledger["total_used_seconds"],
                "remaining_before_s": rem_before,
                "lock_elapsed_seconds": 0.0,
                "stage1_cap_s": STAGE1_BUDGET_CAP_S,
                "total_cap_s": TOTAL_P2_BUDGET_CAP_S,
            },
            "started_utc": started_utc,
            "finished_utc": utc_now(),
            **prov,
        }
        atomic_write_json(out_path, rec)
        return rec

    if rem_before <= cleanup_margin_s:
        return _finish_no_lock("budget_exhausted", f"remaining_budget_s={rem_before:.2f}<=margin({cleanup_margin_s})")

    # 1. Pre-lock GPU query (no CUDA initialization)
    try:
        pre_gpus = query_fn(15.0)
    except Exception as exc:
        return _finish_no_lock("hold_pre_lock_query_failed", f"{type(exc).__name__}: {exc}")

    pre_dev, pre_err = select_a40_device(pre_gpus, target_uuid=target_uuid)
    if pre_err is not None or pre_dev is None:
        return _finish_no_lock("hold_pre_lock", pre_err or "no_approved_a40", pre_snap=pre_gpus)

    # 2. Acquire non-blocking exclusive flock
    if lock_flags is None:
        import fcntl

        lock_ex_nb = fcntl.LOCK_EX | fcntl.LOCK_NB
        lock_un = fcntl.LOCK_UN
    else:
        lock_ex_nb, lock_un = lock_flags

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
    lock_held = False
    t_lock_start: float | None = None
    approved_uuid = pre_dev["uuid"]
    in_snap: Any = None
    outcome = "error"
    reason: str | None = None
    worker_receipt: dict[str, Any] | None = None
    reap_info: dict[str, Any] | None = None
    progress_path = out_path.with_suffix(".progress.json")
    worker_out_path = out_path.with_suffix(".worker.json")

    try:
        try:
            flock_fn(fd, lock_ex_nb)
            lock_held = True
            t_lock_start = float(clock_fn())
        except BlockingIOError:
            os.close(fd)
            fd = -1
            return _finish_no_lock("hold_lock_busy", f"lock_busy:{lock_path}", pre_snap=pre_dev)

        # Re-read ledger inside lock in case another run finished just before us
        ledger = load_budget_ledger(ledger_path)
        rem_inside = remaining_stage1_budget(ledger)
        if rem_inside <= cleanup_margin_s:
            outcome = "budget_exhausted"
            reason = f"remaining_budget_inside_lock={rem_inside:.2f}<=margin({cleanup_margin_s})"
        else:
            # 3. Re-query nvidia-smi inside lock with bounded timeout
            q_timeout = min(15.0, max(1.0, rem_inside - cleanup_margin_s))
            try:
                in_gpus = query_fn(q_timeout)
                in_snap = in_gpus
                in_dev, in_err = select_a40_device(in_gpus, target_uuid=approved_uuid)
            except Exception as exc:
                in_dev, in_err = None, f"in_lock_query_failed:{type(exc).__name__}:{exc}"

            if in_err is not None or in_dev is None:
                outcome = "hold_in_lock"
                reason = in_err or "in_lock_validation_failed"
            else:
                in_snap = in_dev
                os.ftruncate(fd, 0)
                os.lseek(fd, 0, os.SEEK_SET)
                os.write(
                    fd,
                    f"pid={os.getpid()} uuid={approved_uuid} utc={utc_now()}\n".encode("utf-8"),
                )

                # 4. Launch isolated worker bound strictly to approved_uuid
                cmd = worker_cmd_builder(approved_uuid, worker_out_path, progress_path)
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = approved_uuid
                env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
                deadline = t_lock_start + rem_inside - cleanup_margin_s

                launcher = popen_fn if popen_fn is not None else subprocess.Popen
                popen_kwargs: dict[str, Any] = {"env": env}
                if popen_fn is None and os.name == "posix":
                    popen_kwargs["start_new_session"] = True
                proc = launcher(cmd, **popen_kwargs)

                timed_out = False
                while proc.poll() is None:
                    now = float(clock_fn())
                    if now >= deadline:
                        timed_out = True
                        reap_info = _terminate_process_group(proc, grace_s=kill_grace_s)
                        break
                    sleep_fn(min(0.5, max(0.01, deadline - now)))

                if timed_out:
                    outcome = "stopped_budget_timeout"
                    reason = f"worker_exceeded_deadline(remaining={rem_inside:.2f}s,margin={cleanup_margin_s:.2f}s)"
                elif proc.returncode != 0:
                    outcome = "failed_worker_exit"
                    reason = f"worker_returncode={proc.returncode}"
                else:
                    if worker_out_path.exists():
                        worker_receipt = json.loads(worker_out_path.read_bytes())
                        outcome = worker_receipt.get("mode", "a40_completed")
                        reason = worker_receipt.get("hold_or_failure_reason")
                    else:
                        outcome = "failed_missing_worker_receipt"
                        reason = "worker_exited_0_without_writing_receipt"
    finally:
        lock_elapsed = (float(clock_fn()) - t_lock_start) if t_lock_start is not None else 0.0
        if lock_held:
            try:
                flock_fn(fd, lock_un)
            finally:
                if fd >= 0:
                    os.close(fd)
        elif fd >= 0:
            os.close(fd)

    # Update cumulative ledger for every locked attempt (including failures, holds inside lock, timeouts)
    updated_ledger = record_budget_attempt(
        ledger_path=ledger_path,
        ledger=ledger,
        elapsed_seconds=lock_elapsed,
        outcome=outcome,
        receipt_path=out_path,
        gpu_uuid=approved_uuid,
    )

    progress_data = json.loads(progress_path.read_bytes()) if progress_path.exists() else None
    budget_block = {
        "stage1_used_before_s": float(updated_ledger["stage1_used_seconds"] - lock_elapsed),
        "stage1_used_after_s": float(updated_ledger["stage1_used_seconds"]),
        "stage2_used_s": float(updated_ledger["stage2_used_seconds"]),
        "total_used_after_s": float(updated_ledger["total_used_seconds"]),
        "lock_elapsed_seconds": float(lock_elapsed),
        "stage1_cap_s": STAGE1_BUDGET_CAP_S,
        "total_cap_s": TOTAL_P2_BUDGET_CAP_S,
        "remaining_after_s": remaining_stage1_budget(updated_ledger),
    }

    if worker_receipt is not None:
        final = dict(worker_receipt)
        final["pre_lock_gpu_snapshot"] = pre_dev
        final["in_lock_gpu_snapshot"] = in_snap
        final["budget"] = budget_block
        final["started_utc"] = started_utc
        final["finished_utc"] = utc_now()
        final["reap_info"] = reap_info
        final.setdefault("progress", progress_data)
    else:
        final = {
            "status": "DEVELOPMENT_ONLY",
            "stage": "P2_STAGE1_PILOT",
            "mode": outcome,
            "formal_gate_eligible": False,
            "stage1_formal_passed": False if outcome.startswith(("failed", "stopped")) else None,
            "effect_gate_status": "not_run",
            "sealed_opponents_touched": False,
            "gpu_used": outcome not in ("hold_in_lock", "budget_exhausted"),
            "hold_or_failure_reason": reason,
            "pre_lock_gpu_snapshot": pre_dev,
            "in_lock_gpu_snapshot": in_snap,
            "reap_info": reap_info,
            "progress": progress_data,
            "budget": budget_block,
            "started_utc": started_utc,
            "finished_utc": utc_now(),
            **prov,
        }

    atomic_write_json(out_path, final)
    return final


def run_gpu_speedup_and_parity_gate(
    feats_by_game: dict[str, Any],
    capacities: tuple[str, ...],
    batch_size: int = FORMAL_BENCH_BATCH,
) -> dict[str, Any]:
    """Run full-infoset FP32 parity first, then unrounded 5w/20r timing on the EXACT same models."""
    import torch
    from src.p2_neural_models import (
        benchmark_p2_batch_inference,
        build_p2_model,
        select_benchmark_row_indices,
        verify_p2_cpu_gpu_fp32_parity,
    )

    parity_results: dict[str, Any] = {}
    models_by_key: dict[str, Any] = {}
    all_parity_ok = True

    # 1. Parity across ALL 4 combinations first, using deterministic frozen models
    for game_key, feats in feats_by_game.items():
        for cap in capacities:
            key = f"{game_key}:{cap}"
            sd = domain_seed("dev", game_key, 31001, 0, f"gate_model_{cap}") % (2**31 - 1)
            torch.manual_seed(sd)
            net = build_p2_model(cap, feats).eval()
            models_by_key[key] = net
            par = verify_p2_cpu_gpu_fp32_parity(feats, cap, chunk_size=1024, model=net)
            parity_results[key] = par
            if not par["passed_1e5_gate"]:
                all_parity_ok = False

    if not all_parity_ok:
        return {
            "batch_size": int(batch_size),
            "parity": parity_results,
            "all_parity_passed": False,
            "benchmarks": None,
            "passes_3x_gate": False,
        }

    # 2. Benchmark on the EXACT SAME frozen models and fixed 1,024 rows; unrounded ratio
    bench_results: dict[str, Any] = {}
    cpu_sum = 0.0
    gpu_sum = 0.0
    for game_key, feats in feats_by_game.items():
        row_idx = select_benchmark_row_indices(feats, batch_size)
        for cap in capacities:
            key = f"{game_key}:{cap}"
            net = models_by_key[key]
            b_cpu = benchmark_p2_batch_inference(
                net, feats, batch_size=batch_size, warmup=5, repeats=20, use_cuda=False, row_indices=row_idx
            )
            b_gpu = benchmark_p2_batch_inference(
                net, feats, batch_size=batch_size, warmup=5, repeats=20, use_cuda=True, row_indices=row_idx
            )
            if b_cpu["model_state_sha256"] != parity_results[key]["model_state_sha256"]:
                raise ValueError(f"Weight hash drift between parity and CPU bench for {key}")
            if b_gpu["model_state_sha256"] != parity_results[key]["model_state_sha256"]:
                raise ValueError(f"Weight hash drift between parity and GPU bench for {key}")
            cpu_sum += float(b_cpu["median_ms"])
            gpu_sum += float(b_gpu["median_ms"])
            bench_results[key] = {
                "cpu": b_cpu,
                "gpu": b_gpu,
                "speedup": float(b_cpu["median_ms"]) / float(b_gpu["median_ms"]),
            }

    agg_speedup = float(cpu_sum) / float(gpu_sum)
    if not math.isfinite(agg_speedup) or agg_speedup <= 0.0:
        raise ValueError(f"Non-finite aggregate speedup: {agg_speedup}")
    return {
        "batch_size": int(batch_size),
        "parity": parity_results,
        "all_parity_passed": True,
        "benchmarks": bench_results,
        "cpu_median_sum_ms": float(cpu_sum),
        "gpu_median_sum_ms": float(gpu_sum),
        "aggregate_speedup": float(agg_speedup),
        "passes_3x_gate": bool(agg_speedup >= 3.0),
        "note": "Kernel-level batched forward+mask+softmax+transfer+sync speedup; do not extrapolate to end-to-end speedup.",
    }


def _save_nfsp_artifact(artifact_dir: Path, game_key: str, opp_id: int, pol: np.ndarray, state: dict[str, Any]) -> dict[str, str]:
    import torch

    artifact_dir.mkdir(parents=True, exist_ok=True)
    pol_path = artifact_dir / f"nfsp_{game_key}_{opp_id}_policy.npy"
    wt_path = artifact_dir / f"nfsp_{game_key}_{opp_id}_avg_state.pt"
    np.save(pol_path, np.asarray(pol, dtype="<f8"))
    torch.save(state, wt_path)
    return {
        "policy_file": str(pol_path),
        "policy_file_sha256": sha256(pol_path.read_bytes()).hexdigest(),
        "weights_file": str(wt_path),
        "weights_file_sha256": sha256(wt_path.read_bytes()).hexdigest(),
    }


def execute_worker_pilot(
    *,
    cpu_smoke: bool,
    formal_mode: bool,
    capacities: tuple[str, ...],
    nfsp_episodes: int,
    batches_per_seed: int,
    train_hands: int,
    val_hands: int,
    epochs: int,
    mc_repeats: int,
    bootstrap_reps: int,
    bootstrap_seed: int,
    masked: bool,
    bench_batch_size: int,
    expected_gpu_uuid: str | None,
    cache_dir: Path | None,
    artifact_dir: Path,
    progress_path: Path | None,
    allow_synthetic_ref: bool = False,
) -> dict[str, Any]:
    """Execute Stage 1 pilot (either 0-GPU --cpu-smoke or CUDA-bound formal worker)."""
    import torch
    from src.p2_neural_models import build_prefix_features, train_p2_neural_opponent
    from src.p2_nfsp import train_nfsp_opponent

    t_wall0 = time.perf_counter()
    t_cpu0 = time.process_time()
    prov = collect_provenance()
    prov["env"]["torch_num_threads"] = int(torch.get_num_threads())

    device_reconciliation: dict[str, Any] = {
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "expected_gpu_uuid": expected_gpu_uuid,
    }
    if cpu_smoke:
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
            raise RuntimeError("CPU smoke mode requires CUDA_VISIBLE_DEVICES=''")
        if torch.cuda.is_initialized():
            raise RuntimeError("CUDA must not be initialized in CPU smoke mode")
        device_str = "cpu"
        device_reconciliation["cuda_initialized"] = False
    else:
        if not expected_gpu_uuid or os.environ.get("CUDA_VISIBLE_DEVICES") != expected_gpu_uuid:
            raise RuntimeError("Formal GPU worker must have CUDA_VISIBLE_DEVICES bound to approved UUID")
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError(f"Expected exactly 1 bound CUDA device, saw {torch.cuda.device_count()}")
        dev_name = torch.cuda.get_device_name(0)
        if not _is_a40_name(dev_name):
            raise RuntimeError(f"Bound CUDA device is not an A40: {dev_name}")
        torch.cuda.reset_peak_memory_stats(0)
        device_str = "cuda"
        device_reconciliation["cuda_device_count"] = int(torch.cuda.device_count())
        device_reconciliation["cuda_device_name"] = dev_name

    # Build trees, DP indices, prefix features, and verified CFR+ reference policies
    t_pre0 = time.perf_counter()
    trees = {gk: compile_tree(gk) for gk in GAMES}
    dps = {gk: build_fast_tree_dp(trees[gk]) for gk in GAMES}
    hindices = {gk: build_history_index(trees[gk]) for gk in GAMES}
    feats_by_game = {gk: build_prefix_features(trees[gk], hindices[gk]) for gk in GAMES}

    ref_pols: dict[str, np.ndarray] = {}
    ref_metas: dict[str, dict[str, Any]] = {}
    for gk in GAMES:
        if allow_synthetic_ref and cpu_smoke:
            unif = apply_legal_smoothing(trees[gk], trees[gk].legal_masks.astype(np.float64), smooth=0.0)
            unif.setflags(write=False)
            ref_pols[gk] = unif
            ref_metas[gk] = {"game": gk, "synthetic_uniform_smoke_only": True, "ref_pol_sha256": table_sha256(unif)}
        else:
            ref_pols[gk], ref_metas[gk] = load_verified_cfr_plus_reference(gk, trees[gk], cache_dir=cache_dir)
    precompute_wall_s = time.perf_counter() - t_pre0

    base_config = {
        "games": list(GAMES),
        "capacities": list(capacities),
        "opp_mode": "nfsp",
        "nfsp_episodes": int(nfsp_episodes),
        "pilot_seeds": list(PILOT_SEEDS),
        "budgets": list(STAGE1_BUDGETS),
        "batches_per_seed": int(batches_per_seed),
        "train_hands": int(train_hands),
        "val_hands": int(val_hands),
        "epochs": int(epochs),
        "train_batch_size": 64,
        "lr": 1e-3,
        "mc_repeats": int(mc_repeats),
        "bench_batch_size": int(bench_batch_size),
        "bootstrap_reps": int(bootstrap_reps),
        "bootstrap_seed": int(bootstrap_seed),
        "masked": bool(masked),
        "visibility_role": "paired_masked_diagnostic" if masked else "primary_revealed",
    }

    def _save_progress(stage_label: str, completed: list[str], pending: list[str]) -> None:
        if progress_path is not None:
            atomic_write_json(
                progress_path,
                {
                    "updated_utc": utc_now(),
                    "stage": stage_label,
                    "completed": completed,
                    "pending": pending,
                    "wall_seconds": time.perf_counter() - t_wall0,
                },
                write_sidecar=False,
            )

    # Gate 1 & 2 on GPU: FP32 parity across all infosets + >= 3.0x speedup on exact same weights
    gpu_gate = None
    if not cpu_smoke:
        _save_progress("gpu_parity_and_speedup_gate", [], ["gpu_gate", "nfsp_opponents", "effect_matrix"])
        gpu_gate = run_gpu_speedup_and_parity_gate(feats_by_game, capacities=capacities, batch_size=bench_batch_size)
        if not gpu_gate["all_parity_passed"]:
            return {
                "status": "DEVELOPMENT_ONLY",
                "stage": "P2_STAGE1_PILOT",
                "mode": "a40_stopped_fp32_parity_gate",
                "formal_gate_eligible": False,
                "stage1_formal_passed": False,
                "effect_gate_status": "not_run",
                "sealed_opponents_touched": False,
                "gpu_used": True,
                "device_reconciliation": device_reconciliation,
                "reference_policies": ref_metas,
                "config": base_config,
                "gpu_gate": gpu_gate,
                "pending_items": ["nfsp_opponents", "effect_matrix"],
                "hold_or_failure_reason": "fp32_parity_gate_failed",
                "peak_vram_bytes": int(torch.cuda.max_memory_allocated(0)),
                "timings": {
                    "precompute_wall_seconds": precompute_wall_s,
                    "end_to_end_wall_seconds": time.perf_counter() - t_wall0,
                    "cpu_seconds": time.process_time() - t_cpu0,
                },
                **prov,
            }
        if not gpu_gate["passes_3x_gate"]:
            return {
                "status": "DEVELOPMENT_ONLY",
                "stage": "P2_STAGE1_PILOT",
                "mode": "a40_stopped_speedup_gate",
                "formal_gate_eligible": False,
                "stage1_formal_passed": False,
                "effect_gate_status": "not_run",
                "sealed_opponents_touched": False,
                "gpu_used": True,
                "device_reconciliation": device_reconciliation,
                "reference_policies": ref_metas,
                "config": base_config,
                "gpu_gate": gpu_gate,
                "pending_items": ["nfsp_opponents", "effect_matrix"],
                "hold_or_failure_reason": f"speedup_below_3x({gpu_gate['aggregate_speedup']})",
                "peak_vram_bytes": int(torch.cuda.max_memory_allocated(0)),
                "timings": {
                    "precompute_wall_seconds": precompute_wall_s,
                    "end_to_end_wall_seconds": time.perf_counter() - t_wall0,
                    "cpu_seconds": time.process_time() - t_cpu0,
                },
                **prov,
            }

    # 3. Train & freeze NFSP pilot opponents (domain-separated per game & opponent ID)
    all_tasks = [f"{gk}:{cap}:{sd}:{rep}" for gk in GAMES for cap in capacities for sd in PILOT_SEEDS for rep in range(batches_per_seed)]
    completed_tasks: list[str] = []
    _save_progress("nfsp_opponents", completed_tasks, all_tasks)

    opps_by_game: dict[str, dict[int, np.ndarray]] = {}
    opp_metas: dict[str, dict[str, Any]] = {}
    for gk in GAMES:
        opps_by_game[gk] = {}
        opp_metas[gk] = {}
        seen_hashes: set[str] = set()
        for sd in PILOT_SEEDS:
            pol, meta, state = train_nfsp_opponent(
                ctree=trees[gk],
                seed=sd,
                opponent_id=sd,
                split="dev",
                num_episodes=nfsp_episodes,
                eta=0.1,
                device_str=device_str,
                smooth=0.05,
                require_both_heads_updated=True,
            )
            if meta["policy_sha256"] in seen_hashes:
                raise ValueError(f"{gk}: duplicate NFSP opponent policy hash for seed {sd}")
            seen_hashes.add(meta["policy_sha256"])
            saved = _save_nfsp_artifact(artifact_dir, gk, sd, pol, state)
            meta["artifacts"] = saved
            opps_by_game[gk][sd] = pol
            opp_metas[gk][str(sd)] = meta

    # 4. Pre-sample validation and paired training histories per (game, opp_id), verifying isolation
    val_records_map: dict[tuple[str, int], list[Any]] = {}
    val_hashes_map: dict[str, dict[str, str]] = {gk: {} for gk in GAMES}
    train_records_map: dict[tuple[str, int, int], list[Any]] = {}
    train_hashes_map: dict[tuple[str, int, int], str] = {}

    for gk in GAMES:
        ctree = trees[gk]
        hindex = hindices[gk]
        ref_pol = ref_pols[gk]
        for sd in PILOT_SEEDS:
            opp_pol = opps_by_game[gk][sd]
            val_seed = domain_seed("dev", gk, sd, 0, "val_hands")
            val_recs = sample_visible_hands(ctree, hindex, ref_pol, opp_pol, val_hands, val_seed, masked=masked)
            val_h = hash_visible_hands(val_recs)
            val_records_map[(gk, sd)] = val_recs
            val_hashes_map[gk][str(sd)] = val_h

            batch_hashes: set[str] = set()
            for rep in range(batches_per_seed):
                h_seed = domain_seed("dev", gk, sd, rep, "train_hands")
                tr_recs = sample_visible_hands(ctree, hindex, ref_pol, opp_pol, train_hands, h_seed, masked=masked)
                tr_h = hash_visible_hands(tr_recs)
                if tr_h == val_h:
                    raise ValueError(f"{gk} opp {sd} rep {rep}: training history matches validation history")
                if tr_h in batch_hashes:
                    raise ValueError(f"{gk} opp {sd} rep {rep}: duplicate training history batch")
                batch_hashes.add(tr_h)
                train_records_map[(gk, sd, rep)] = tr_recs
                train_hashes_map[(gk, sd, rep)] = tr_h

    # 5. Fit S/M (shared histories) & evaluate 4-cell Flat MC across all 3 budgets
    results_by_config: dict[str, Any] = {}
    any_effect_pass = False

    for gk in GAMES:
        ctree = trees[gk]
        dp = dps[gk]
        feats = feats_by_game[gk]
        ref_pol = ref_pols[gk]
        for cap in capacities:
            cfg_key = f"{gk}:{cap}"
            per_seed_batches: dict[str, list[dict[str, Any]]] = {}
            for sd in PILOT_SEEDS:
                opp_pol = opps_by_game[gk][sd]
                val_recs = val_records_map[(gk, sd)]
                seed_list: list[dict[str, Any]] = []
                for rep in range(batches_per_seed):
                    t_batch0 = time.perf_counter()
                    h_seed = domain_seed("dev", gk, sd, rep, "train_hands")
                    t_seed = domain_seed("dev", gk, sd, rep, f"train_{cap}")
                    e_seed = domain_seed("dev", gk, sd, rep, f"eval_{cap}")
                    tr_recs = train_records_map[(gk, sd, rep)]
                    tr_h = train_hashes_map[(gk, sd, rep)]

                    t_fit0 = time.perf_counter()
                    _, fitted_pol, tr_metrics = train_p2_neural_opponent(
                        ctree=ctree,
                        feats=feats,
                        train_records=tr_recs,
                        val_records=val_recs,
                        capacity=cap,
                        train_seed=t_seed,
                        device_str=device_str,
                        lr=1e-3,
                        batch_size=64,
                        epochs=epochs,
                        smooth=0.05,
                    )
                    fit_wall_s = time.perf_counter() - t_fit0

                    t_eval0 = time.perf_counter()
                    ev = evaluate_four_cells_batch(
                        dp=dp,
                        ref_pol=ref_pol,
                        true_opp=opp_pol,
                        fitted_opp=fitted_pol,
                        budgets=STAGE1_BUDGETS,
                        mc_seed=e_seed,
                        mc_repeats=mc_repeats,
                    )
                    eval_wall_s = time.perf_counter() - t_eval0

                    seed_list.append({
                        "rep": int(rep),
                        "history_sha256": tr_h,
                        "val_history_sha256": val_hashes_map[gk][str(sd)],
                        "fitted_policy_sha256": tr_metrics["fitted_policy_sha256"],
                        "streams": {
                            "train_hands_seed": int(h_seed),
                            "val_hands_seed": int(domain_seed("dev", gk, sd, 0, "val_hands")),
                            "train_model_seed": int(t_seed),
                            "eval_mc_seed": int(e_seed),
                            "eval_substreams": ev["eval_substreams"],
                        },
                        "train": tr_metrics,
                        "R": ev["R"],
                        "V": ev["V"],
                        "D": ev["D"],
                        "dV": ev["dV"],
                        "H": ev["H"],
                        "I": ev["I"],
                        "dV11": ev["dV"]["11"],
                        "eval_accounting": {
                            "offline_projection_method": "cpu_exact_tree_dp_plus_pmf_flat_mc",
                            "mc_repeats_per_infoset": int(ev["mc_repeats"]),
                            "nominal_root_budgets": list(STAGE1_BUDGETS),
                            "forced_action_infosets_zero_draws": int(ev["forced_action_infosets_zero_draws"]),
                            "non_forced_infosets": int(ev["non_forced_infosets"]),
                            "fit_wall_seconds": fit_wall_s,
                            "offline_eval_wall_seconds": eval_wall_s,
                            "batch_wall_seconds": time.perf_counter() - t_batch0,
                            "timing_note": "offline_eval_wall_seconds measures full-tree table evaluation, not per-decision online latency.",
                        },
                    })
                    task_id = f"{gk}:{cap}:{sd}:{rep}"
                    completed_tasks.append(task_id)
                    _save_progress("effect_matrix", completed_tasks, all_tasks[len(completed_tasks):])
                per_seed_batches[str(sd)] = seed_list

            gate = paired_seed_bootstrap_gate(
                per_seed_records=per_seed_batches,
                delta_threshold=STAGE1_EFFECT_DELTAS[gk],
                replicates=bootstrap_reps,
                bootstrap_seed=bootstrap_seed,
            )
            if gate["passes_effect_gate"]:
                any_effect_pass = True
            results_by_config[cfg_key] = {
                "game": gk,
                "capacity": cap,
                "gate": gate,
                "per_seed": per_seed_batches,
            }

    # Verify S and M shared identical training histories for every (game, seed, rep)
    if "S" in capacities and "M" in capacities:
        for gk in GAMES:
            for sd in PILOT_SEEDS:
                s_h = [b["history_sha256"] for b in results_by_config[f"{gk}:S"]["per_seed"][str(sd)]]
                m_h = [b["history_sha256"] for b in results_by_config[f"{gk}:M"]["per_seed"][str(sd)]]
                if s_h != m_h:
                    raise ValueError(f"{gk} opp {sd}: S and M did not share identical training history batches")

    peak_vram = int(torch.cuda.max_memory_allocated(0)) if not cpu_smoke else 0
    stage1_formal_passed: bool | None
    if cpu_smoke or not formal_mode:
        stage1_formal_passed = None
        effect_status = "smoke_only"
        mode_str = "cpu_smoke"
    else:
        effect_status = "evaluated"
        stage1_formal_passed = bool(
            (gpu_gate is not None)
            and gpu_gate["all_parity_passed"]
            and gpu_gate["passes_3x_gate"]
            and any_effect_pass
            and (not masked)
        )
        mode_str = "a40_formal_passed" if stage1_formal_passed else "a40_formal_no_signal"

    receipt = {
        "status": "DEVELOPMENT_ONLY",
        "stage": "P2_STAGE1_CPU_SMOKE" if cpu_smoke else "P2_STAGE1_PILOT",
        "mode": mode_str,
        "formal_gate_eligible": bool((not cpu_smoke) and formal_mode and (not masked)),
        "stage1_formal_passed": stage1_formal_passed,
        "effect_gate_status": effect_status,
        "effect_gate_passed": bool(any_effect_pass),
        "sealed_opponents_touched": False,
        "gpu_used": not cpu_smoke,
        "device_reconciliation": device_reconciliation,
        "reference_policies": ref_metas,
        "validation_history_sha256": val_hashes_map,
        "config": base_config,
        "opponents": opp_metas,
        "gpu_gate": gpu_gate,
        "results": results_by_config,
        "pending_items": [],
        "hold_or_failure_reason": None,
        "peak_vram_bytes": peak_vram,
        "timings": {
            "precompute_wall_seconds": precompute_wall_s,
            "end_to_end_wall_seconds": time.perf_counter() - t_wall0,
            "cpu_seconds": time.process_time() - t_cpu0,
        },
        "generated_utc": utc_now(),
        **prov,
    }
    # Independent recomputation verification before returning
    verify_stage1_receipt_math(receipt)
    return receipt


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-smoke", action="store_true", help="Run 0-GPU end-to-end CPU smoke (non-formal)")
    parser.add_argument("--out", type=Path, required=True, help="Required JSON receipt output path")
    parser.add_argument("--masked", action="store_true", help="Run paired masked visibility diagnostic")
    parser.add_argument("--opp-mode", choices=("nfsp",), default="nfsp")
    parser.add_argument("--nfsp-episodes", type=int, default=FORMAL_NFSP_EPISODES)
    parser.add_argument("--capacities", nargs="+", default=list(FORMAL_CAPACITIES))
    parser.add_argument("--batches", type=int, default=FORMAL_BATCHES)
    parser.add_argument("--train-hands", type=int, default=FORMAL_TRAIN_HANDS)
    parser.add_argument("--val-hands", type=int, default=FORMAL_VAL_HANDS)
    parser.add_argument("--epochs", type=int, default=FORMAL_EPOCHS)
    parser.add_argument("--mc-repeats", type=int, default=FORMAL_MC_REPEATS)
    parser.add_argument("--bootstrap-reps", type=int, default=FORMAL_BOOTSTRAP_REPS)
    parser.add_argument("--bootstrap-seed", type=int, default=FORMAL_BOOTSTRAP_SEED)
    parser.add_argument("--bench-batch-size", type=int, default=FORMAL_BENCH_BATCH)
    parser.add_argument("--gpu-uuid", type=str, default=None, help="Optional explicit A40 GPU UUID")
    parser.add_argument("--lock-path", type=Path, default=LOCK_PATH)
    parser.add_argument("--budget-ledger", type=Path, default=DEFAULT_LEDGER_PATH)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--artifact-dir", type=Path, default=Path("/tmp/p2-stage1-artifacts"))
    parser.add_argument("--allow-synthetic-ref", action="store_true", help="CPU-smoke fallback when NPZ cache absent")
    # Internal flag used only by the CPU supervisor when launching the bound GPU worker
    parser.add_argument("--internal-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--progress-out", type=Path, default=None, help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    caps = tuple(args.capacities)

    if args.internal_worker:
        receipt = execute_worker_pilot(
            cpu_smoke=False,
            formal_mode=True,
            capacities=caps,
            nfsp_episodes=args.nfsp_episodes,
            batches_per_seed=args.batches,
            train_hands=args.train_hands,
            val_hands=args.val_hands,
            epochs=args.epochs,
            mc_repeats=args.mc_repeats,
            bootstrap_reps=args.bootstrap_reps,
            bootstrap_seed=args.bootstrap_seed,
            masked=args.masked,
            bench_batch_size=args.bench_batch_size,
            expected_gpu_uuid=args.gpu_uuid,
            cache_dir=args.cache_dir,
            artifact_dir=args.artifact_dir,
            progress_path=args.progress_out,
        )
        atomic_write_json(args.out, receipt, write_sidecar=False)
        return 0

    if args.cpu_smoke:
        verify_writable_output(args.out)
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
        receipt = execute_worker_pilot(
            cpu_smoke=True,
            formal_mode=False,
            capacities=caps,
            nfsp_episodes=min(args.nfsp_episodes, 1024),
            batches_per_seed=min(args.batches, 2),
            train_hands=min(args.train_hands, 64),
            val_hands=min(args.val_hands, 64),
            epochs=min(args.epochs, 4),
            mc_repeats=min(args.mc_repeats, 64),
            bootstrap_reps=min(args.bootstrap_reps, 500),
            bootstrap_seed=args.bootstrap_seed,
            masked=args.masked,
            bench_batch_size=args.bench_batch_size,
            expected_gpu_uuid=None,
            cache_dir=args.cache_dir,
            artifact_dir=args.artifact_dir,
            progress_path=args.out.with_suffix(".progress.json"),
            allow_synthetic_ref=args.allow_synthetic_ref,
        )
        digest = atomic_write_json(args.out, receipt)
    else:
        validate_formal_stage1_args(args)

        def _build_worker_cmd(approved_uuid: str, worker_out: Path, progress_out: Path) -> list[str]:
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--internal-worker",
                "--out", str(worker_out),
                "--progress-out", str(progress_out),
                "--gpu-uuid", approved_uuid,
                "--nfsp-episodes", str(args.nfsp_episodes),
                "--batches", str(args.batches),
                "--train-hands", str(args.train_hands),
                "--val-hands", str(args.val_hands),
                "--epochs", str(args.epochs),
                "--mc-repeats", str(args.mc_repeats),
                "--bootstrap-reps", str(args.bootstrap_reps),
                "--bootstrap-seed", str(args.bootstrap_seed),
                "--bench-batch-size", str(args.bench_batch_size),
                "--artifact-dir", str(args.artifact_dir),
                "--capacities", *caps,
            ]
            if args.masked:
                cmd.append("--masked")
            if args.cache_dir is not None:
                cmd.extend(["--cache-dir", str(args.cache_dir)])
            return cmd

        receipt = run_supervised_gpu_stage1(
            out_path=args.out,
            worker_cmd_builder=_build_worker_cmd,
            lock_path=args.lock_path,
            ledger_path=args.budget_ledger,
            target_uuid=args.gpu_uuid,
        )
        digest = sha256(args.out.read_bytes()).hexdigest()

    summary = {
        "stage": receipt["stage"],
        "mode": receipt["mode"],
        "formal_gate_eligible": receipt.get("formal_gate_eligible"),
        "stage1_formal_passed": receipt.get("stage1_formal_passed"),
        "effect_gate_status": receipt.get("effect_gate_status"),
        "gpu_used": receipt["gpu_used"],
        "receipt_sha256": digest,
        "hold_or_failure_reason": receipt.get("hold_or_failure_reason"),
    }
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
