"""P2 Stage 1 Pilot Runner (supports --cpu-smoke at 0 GPU, and locked A40 execution <= 4 GPU-h).

Follows docs/p2-gatekeeper-ruling.md Stage 1 gates:
1. Non-blocking exclusive flock on /tmp/alfworld-a40-shared.lock + >= 24,576 MiB free VRAM
   verified both before and inside the lock before CUDA initialization.
2. CPU vs GPU FP32 masked probability parity (max abs diff <= 1e-5) for S/M causal prefix models.
3. Batched neural inference + legal normalization speedup gate (including host/device transfer
   and sync, 5 warmup, 20 repeats, aggregate CPU_sum / GPU_sum >= 3.0x; stops if < 3.0x).
4. Pilot matrix: 2 games (univ_6r2s, liars_dice_1x6) x 2 dev seeds (31001, 31002; NFSP 4,096
   episodes, 5% smoothed) x S/M x 16 batches (T=256) x 4 cells (00/10/01/11) x N in {64, 256, 1024},
   plus 10,000-rep within-seed paired bootstrap (seed 31099) against delta = 0.005 (poker) / 0.002 (dice).
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.p2_neural_models import (  # noqa: E402
    benchmark_p2_batch_inference,
    build_p2_model,
    build_prefix_features,
    train_p2_neural_opponent,
    verify_p2_cpu_gpu_fp32_parity,
)
from src.p2_nfsp import NFSP_PILOT_EPISODES, hash_policy_table, train_nfsp_opponent  # noqa: E402
from src.p2_stage1_engine import (  # noqa: E402
    PILOT_SEEDS,
    apply_legal_smoothing,
    build_pilot_opponent_pool,
    compile_tree,
    domain_seed,
)
from src.p2_stage1_eval import (  # noqa: E402
    STAGE1_BUDGETS,
    STAGE1_EFFECT_DELTAS,
    build_fast_tree_dp,
    evaluate_four_cells_batch,
    paired_seed_bootstrap_gate,
)
from src.p2_stage1_train import (  # noqa: E402
    build_history_index,
    hash_visible_hands,
    sample_visible_hands,
)

LOCK_PATH = Path("/tmp/alfworld-a40-shared.lock")
MIN_FREE_MIB = 24576
MAX_STAGE1_GPU_SECONDS = 4 * 3600
GAMES = ("univ_6r2s", "liars_dice_1x6")
DEFAULT_CAPACITIES = ("S", "M")


def query_gpu_status() -> dict[str, Any]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=uuid,name,memory.used,memory.free,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    parts = [p.strip() for p in out.splitlines()[0].split(",")]
    return {
        "uuid": parts[0],
        "name": parts[1],
        "memory_used_mib": int(parts[2]),
        "memory_free_mib": int(parts[3]),
        "memory_total_mib": int(parts[4]),
        "utilization_gpu": int(parts[5]),
    }


@contextmanager
def acquire_a40_lock(lock_path: Path = LOCK_PATH):
    import fcntl

    pre = query_gpu_status()
    if pre["memory_free_mib"] < MIN_FREE_MIB:
        raise RuntimeError(
            f"HOLD Stage 1: A40 free VRAM {pre['memory_free_mib']} MiB < {MIN_FREE_MIB} MiB (UUID {pre['uuid']})"
        )
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"HOLD Stage 1: lock {lock_path} is currently held by another process") from exc
        inside = query_gpu_status()
        if inside["uuid"] != pre["uuid"] or inside["memory_free_mib"] < MIN_FREE_MIB:
            raise RuntimeError(
                f"HOLD Stage 1 inside lock: UUID/VRAM check failed ({inside['uuid']}, free={inside['memory_free_mib']} MiB)"
            )
        os.ftruncate(fd, 0)
        os.write(fd, f"pid={os.getpid()} uuid={inside['uuid']} utc={datetime.now(timezone.utc).isoformat()}\n".encode())
        yield inside
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def run_gpu_speedup_and_parity_gate(
    feats_by_game: dict[str, Any],
    capacities: tuple[str, ...],
    batch_size: int = 1024,
) -> dict[str, Any]:
    import torch

    parity_results: dict[str, Any] = {}
    bench_results: dict[str, Any] = {}
    cpu_sum = 0.0
    gpu_sum = 0.0

    for game_key, feats in feats_by_game.items():
        for cap in capacities:
            key = f"{game_key}:{cap}"
            parity_results[key] = verify_p2_cpu_gpu_fp32_parity(feats, cap, seed=31001)
            torch.manual_seed(domain_seed("dev", game_key, 31001, 0, f"bench_{cap}") % (2**31 - 1))
            net = build_p2_model(cap, feats)
            b_cpu = benchmark_p2_batch_inference(net, feats, batch_size=batch_size, warmup=5, repeats=20, use_cuda=False)
            b_gpu = benchmark_p2_batch_inference(net, feats, batch_size=batch_size, warmup=5, repeats=20, use_cuda=True)
            cpu_sum += b_cpu["median_ms"]
            gpu_sum += b_gpu["median_ms"]
            bench_results[key] = {
                "cpu": b_cpu,
                "gpu": b_gpu,
                "speedup": round(b_cpu["median_ms"] / max(b_gpu["median_ms"], 1e-9), 4),
            }

    agg_speedup = cpu_sum / max(gpu_sum, 1e-9)
    return {
        "batch_size": batch_size,
        "parity": parity_results,
        "benchmarks": bench_results,
        "cpu_median_sum_ms": round(cpu_sum, 6),
        "gpu_median_sum_ms": round(gpu_sum, 6),
        "aggregate_speedup": round(agg_speedup, 4),
        "passes_3x_gate": bool(agg_speedup >= 3.0),
    }


def _build_pilot_opponents(
    trees: dict[str, Any],
    opp_mode: str,
    nfsp_episodes: int,
    device_str: str,
) -> tuple[dict[str, dict[int, np.ndarray]], dict[str, dict[str, Any]]]:
    opps: dict[str, dict[int, np.ndarray]] = {}
    metas: dict[str, dict[str, Any]] = {}
    for gk, ctree in trees.items():
        opps[gk] = {}
        metas[gk] = {}
        if opp_mode == "nfsp":
            for sd in PILOT_SEEDS:
                pol, meta, _ = train_nfsp_opponent(
                    ctree=ctree,
                    seed=sd,
                    num_episodes=nfsp_episodes,
                    eta=0.1,
                    device_str=device_str,
                    smooth=0.05,
                )
                opps[gk][sd] = pol
                metas[gk][str(sd)] = meta
        elif opp_mode == "mccfr":
            pool = build_pilot_opponent_pool(gk, seeds=PILOT_SEEDS)
            for sd in PILOT_SEEDS:
                pol = pool[f"mccfr_4k_s{sd}"]
                opps[gk][sd] = pol
                metas[gk][str(sd)] = {
                    "kind": "mccfr_4k",
                    "seed": int(sd),
                    "policy_sha256": hash_policy_table(pol),
                }
        else:
            raise ValueError(f"Unsupported opp_mode: {opp_mode}")
    return opps, metas


def execute_pilot(
    cpu_smoke: bool,
    capacities: tuple[str, ...],
    opp_mode: str,
    nfsp_episodes: int,
    batches_per_seed: int,
    train_hands: int,
    val_hands: int,
    epochs: int,
    mc_repeats: int,
    bootstrap_reps: int,
    masked: bool,
    bench_batch_size: int,
    gpu_info: dict[str, Any] | None,
) -> dict[str, Any]:
    t_wall0 = time.perf_counter()
    t_cpu0 = time.process_time()
    device_str = "cpu" if cpu_smoke else "cuda"

    trees = {gk: compile_tree(gk) for gk in GAMES}
    dps = {gk: build_fast_tree_dp(trees[gk]) for gk in GAMES}
    hindices = {gk: build_history_index(trees[gk]) for gk in GAMES}
    feats_by_game = {gk: build_prefix_features(trees[gk], hindices[gk]) for gk in GAMES}

    gpu_gate = None
    if not cpu_smoke:
        gpu_gate = run_gpu_speedup_and_parity_gate(feats_by_game, capacities=capacities, batch_size=bench_batch_size)
        if not gpu_gate["passes_3x_gate"]:
            return {
                "status": "DEVELOPMENT_ONLY",
                "stage": "P2_STAGE1_PILOT",
                "mode": "a40_stopped_speedup_gate",
                "sealed_opponents_touched": False,
                "gpu_used": True,
                "gpu_info": gpu_info,
                "gpu_gate": gpu_gate,
                "effect_gate_passed": False,
                "wall_seconds": round(time.perf_counter() - t_wall0, 4),
                "cpu_seconds": round(time.process_time() - t_cpu0, 6),
            }

    opps_by_game, opp_metas = _build_pilot_opponents(
        trees=trees,
        opp_mode=opp_mode,
        nfsp_episodes=nfsp_episodes,
        device_str=device_str,
    )
    ref_pols = {
        gk: apply_legal_smoothing(trees[gk], trees[gk].legal_masks.astype(np.float64), smooth=0.0)
        for gk in GAMES
    }

    results_by_config: dict[str, Any] = {}
    any_effect_pass = False

    for gk in GAMES:
        ctree = trees[gk]
        dp = dps[gk]
        hindex = hindices[gk]
        feats = feats_by_game[gk]
        ref_pol = ref_pols[gk]
        for cap in capacities:
            cfg_key = f"{gk}:{cap}"
            per_seed_batches: dict[str, list[dict[str, Any]]] = {}
            for sd in PILOT_SEEDS:
                opp_pol = opps_by_game[gk][sd]
                seed_list: list[dict[str, Any]] = []
                val_seed = domain_seed("dev", gk, sd, 0, "val_hands")
                val_records = sample_visible_hands(ctree, hindex, ref_pol, opp_pol, val_hands, val_seed, masked=masked)

                for rep in range(batches_per_seed):
                    if (not cpu_smoke) and (time.perf_counter() - t_wall0) > MAX_STAGE1_GPU_SECONDS:
                        raise TimeoutError("Stage 1 exceeded 4 GPU-h hard cap")
                    h_seed = domain_seed("dev", gk, sd, rep, "train_hands")
                    t_seed = domain_seed("dev", gk, sd, rep, f"train_{cap}")
                    e_seed = domain_seed("dev", gk, sd, rep, f"eval_{cap}")

                    train_recs = sample_visible_hands(ctree, hindex, ref_pol, opp_pol, train_hands, h_seed, masked=masked)
                    _, fitted_pol, tr_metrics = train_p2_neural_opponent(
                        ctree=ctree,
                        feats=feats,
                        train_records=train_recs,
                        val_records=val_records,
                        capacity=cap,
                        train_seed=t_seed,
                        device_str=device_str,
                        lr=1e-3,
                        batch_size=64,
                        epochs=epochs,
                        smooth=0.05,
                    )
                    ev = evaluate_four_cells_batch(
                        dp=dp,
                        ref_pol=ref_pol,
                        true_opp=opp_pol,
                        fitted_opp=fitted_pol,
                        budgets=STAGE1_BUDGETS,
                        mc_seed=e_seed,
                        mc_repeats=mc_repeats,
                    )
                    seed_list.append({
                        "rep": rep,
                        "history_sha256": hash_visible_hands(train_recs),
                        "train": tr_metrics,
                        "H": ev["H"],
                        "I": ev["I"],
                        "D": ev["D"],
                        "dV": ev["dV"],
                        "dV11": ev["dV"]["11"],
                    })
                per_seed_batches[str(sd)] = seed_list

            gate = paired_seed_bootstrap_gate(
                per_seed_records=per_seed_batches,
                delta_threshold=STAGE1_EFFECT_DELTAS[gk],
                replicates=bootstrap_reps,
                bootstrap_seed=31099,
            )
            if gate["passes_effect_gate"]:
                any_effect_pass = True
            results_by_config[cfg_key] = {
                "game": gk,
                "capacity": cap,
                "gate": gate,
                "per_seed": per_seed_batches,
            }

    return {
        "status": "DEVELOPMENT_ONLY",
        "stage": "P2_STAGE1_CPU_SMOKE" if cpu_smoke else "P2_STAGE1_PILOT",
        "mode": "cpu_smoke" if cpu_smoke else "a40_locked",
        "sealed_opponents_touched": False,
        "gpu_used": not cpu_smoke,
        "gpu_info": gpu_info,
        "hostname": platform.node(),
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config": {
            "games": list(GAMES),
            "capacities": list(capacities),
            "opp_mode": opp_mode,
            "nfsp_episodes": nfsp_episodes if opp_mode == "nfsp" else None,
            "pilot_seeds": list(PILOT_SEEDS),
            "budgets": list(STAGE1_BUDGETS),
            "batches_per_seed": batches_per_seed,
            "train_hands": train_hands,
            "val_hands": val_hands,
            "epochs": epochs,
            "mc_repeats": mc_repeats,
            "bootstrap_reps": bootstrap_reps,
            "masked": masked,
        },
        "opponents": opp_metas,
        "gpu_gate": gpu_gate,
        "results": results_by_config,
        "effect_gate_passed": bool(any_effect_pass),
        "wall_seconds": round(time.perf_counter() - t_wall0, 4),
        "cpu_seconds": round(time.process_time() - t_cpu0, 6),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-smoke", action="store_true", help="Run tiny 0-GPU end-to-end CPU smoke test")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON receipt path")
    parser.add_argument("--masked", action="store_true", help="Mask showdown/challenge private labels")
    parser.add_argument("--opp-mode", choices=("nfsp", "mccfr"), default="nfsp")
    parser.add_argument("--nfsp-episodes", type=int, default=NFSP_PILOT_EPISODES)
    parser.add_argument("--capacities", nargs="+", default=list(DEFAULT_CAPACITIES))
    parser.add_argument("--batches", type=int, default=16)
    parser.add_argument("--train-hands", type=int, default=256)
    parser.add_argument("--val-hands", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--mc-repeats", type=int, default=256)
    parser.add_argument("--bootstrap-reps", type=int, default=10000)
    parser.add_argument("--bench-batch-size", type=int, default=1024)
    args = parser.parse_args()

    caps = tuple(args.capacities)
    if args.cpu_smoke:
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
        receipt = execute_pilot(
            cpu_smoke=True,
            capacities=caps,
            opp_mode=args.opp_mode,
            nfsp_episodes=min(args.nfsp_episodes, 256),
            batches_per_seed=min(args.batches, 2),
            train_hands=min(args.train_hands, 64),
            val_hands=min(args.val_hands, 64),
            epochs=min(args.epochs, 4),
            mc_repeats=min(args.mc_repeats, 64),
            bootstrap_reps=min(args.bootstrap_reps, 500),
            masked=args.masked,
            bench_batch_size=args.bench_batch_size,
            gpu_info=None,
        )
    else:
        with acquire_a40_lock() as gpu_info:
            receipt = execute_pilot(
                cpu_smoke=False,
                capacities=caps,
                opp_mode=args.opp_mode,
                nfsp_episodes=args.nfsp_episodes,
                batches_per_seed=args.batches,
                train_hands=args.train_hands,
                val_hands=args.val_hands,
                epochs=args.epochs,
                mc_repeats=args.mc_repeats,
                bootstrap_reps=args.bootstrap_reps,
                masked=args.masked,
                bench_batch_size=args.bench_batch_size,
                gpu_info=gpu_info,
            )

    payload = (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode("utf-8")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes(payload)

    summary = {
        "stage": receipt["stage"],
        "gpu_used": receipt["gpu_used"],
        "receipt_sha256": sha256(payload).hexdigest(),
        "effect_gate_passed": receipt["effect_gate_passed"],
        "wall_seconds": receipt["wall_seconds"],
        "cpu_seconds": receipt["cpu_seconds"],
    }
    if "results" in receipt:
        summary["configs"] = {
            k: {
                "H": v["gate"]["H"]["mean"],
                "I": v["gate"]["I"]["mean"],
                "dV11": v["gate"]["dV11"]["mean"],
                "passes": v["gate"]["passes_effect_gate"],
            }
            for k, v in receipt["results"].items()
        }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
