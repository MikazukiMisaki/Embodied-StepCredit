"""Check the portable P2 CPU receipt, or --cache to rederive all tables on sdxsrv03.

Generate only in ~/p2-dev with CUDA_VISIBLE_DEVICES="" ~/.venvs/esc-a40/bin/python
scripts/verify_p2_cpu_pool.py --generate. No weights are needed for the portable check.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import re
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.p2_opponents import (
    NFSP_SEEDS, RAW_KEYS, check_policy, cpu_specs, layout_sha256, materialize_pool,
    table_sha256, train_averages,
)
from src.p2_stage0_preflight import liars_dice_params, univ_poker_params
from src.p2_stage1_engine import apply_legal_smoothing, compile_tree, domain_seed

RECEIPT = ROOT / "results/p2_dev_cpu_opponents_2026-12-15.json"
CACHE = ROOT / "cache"
SHAPES = {"univ_6r2s": [4032, 3], "liars_dice_1x6": [24576, 13]}
# Independent portable commitment to the nine ordered behavior digests, excluding timings.
FROZEN_POOLS = {
    "univ_6r2s": "be30bad125dfa01dcd467d768bf451abd70ca5c69ec7aadd61249f6efaa48b9d",
    "liars_dice_1x6": "83fa36a53ac3aa03c972ee5f5e3e526823342bf09660f78564ff233480f12ef7",
}
SOURCES = ("src/p2_opponents.py", "src/p2_stage1_engine.py", "src/p2_stage0_preflight.py",
           "docs/p2-gatekeeper-ruling.md")


def _require(ok, label: str) -> None:
    if not ok:
        raise ValueError(label)


def _source_hashes() -> dict:
    return {s: sha256((ROOT / s).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for s in SOURCES}


def _cache_path(game: str) -> Path:
    return CACHE / f"p2_dev_cpu_{game}.npz"


def _check_commitment(game: str, rows: list[dict]) -> None:
    digest = sha256("".join(r["sha256"] for r in rows).encode("ascii")).hexdigest()
    _require(digest == FROZEN_POOLS[game], f"{game} frozen policy hashes changed")


def _environment() -> dict:
    prefix = Path.home() / ".venvs/esc-a40"
    _require(ROOT == Path.home() / "p2-dev" and Path(sys.prefix) == prefix, "Wrong development root or venv")
    _require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only: hide CUDA devices")
    _require("include-system-site-packages = false" in (prefix / "pyvenv.cfg").read_text().splitlines(),
             "System packages enabled")
    import torch

    for name in ("torch", "numpy", "pyspiel"):
        _require(Path(sys.modules[name].__file__).resolve().is_relative_to(prefix), f"External {name}")
    _require(not torch.cuda.is_initialized(), "Unexpected CUDA initialization")
    free = shutil.disk_usage(Path.home()).free
    _require(free >= 10 * 2**30, "Insufficient home headroom")
    return dict(prefix=str(prefix), python=platform.python_version(), numpy=np.__version__,
                open_spiel=version("open_spiel"), cuda_visible_devices=os.environ["CUDA_VISIBLE_DEVICES"],
                cuda_initialized=torch.cuda.is_initialized(), home_free_bytes=free)


def _stats(tree, policy) -> dict:
    check_policy(tree, policy, full_support=True)
    return dict(sha256=table_sha256(policy), min_legal=float(policy[tree.legal_masks].min()),
                max_illegal=float(np.max(np.abs(policy[~tree.legal_masks]))),
                max_row_error=float(np.max(np.abs(policy.sum(axis=1) - 1.0))))


def _freeze(game: str) -> dict:
    wall, cpu = time.perf_counter(), time.process_time()
    _environment()
    tree = compile_tree(game)
    raw = train_averages(tree)
    pool = materialize_pool(tree, raw)
    rows = [dict(**spec, **_stats(tree, pool[spec["name"]])) for spec in cpu_specs(game)]
    _check_commitment(game, rows)
    path = _cache_path(game)
    np.savez_compressed(path, **raw, **pool)
    result = dict(shape=list(tree.legal_masks.shape), params=tree.params, layout_sha256=layout_sha256(tree),
                  cache=path.name, cache_sha256=sha256(path.read_bytes()).hexdigest(), bytes=path.stat().st_size,
                  average_sha256={name: table_sha256(a) for name, a in raw.items()}, opponents=rows)
    _environment()
    result.update(cpu_seconds=time.process_time() - cpu, wall_seconds=time.perf_counter() - wall)
    return result


def generate() -> None:
    _environment()
    CACHE.mkdir(exist_ok=True)
    started = time.perf_counter()
    sources = _source_hashes()
    with ProcessPoolExecutor(max_workers=2) as workers:
        games = dict(zip(SHAPES, workers.map(_freeze, SHAPES)))
    receipt = dict(status="DEVELOPMENT_ONLY", stage="P2_DEV_CPU_OPPONENTS", split="dev",
                   gpu_used=False, sealed_opponents_touched=False, env=_environment(),
                   source_sha256=sources, reserved_nfsp_seeds=list(NFSP_SEEDS), games=games,
                   table_encoding="CompiledTree row order, C-order little-endian float64",
                   wall_seconds=time.perf_counter() - started)
    verify(receipt, cache=True)
    _environment()
    if RECEIPT.exists():
        # Rebuilding the cache should preserve the original generation timings.
        verify(cache=True)
    else:
        RECEIPT.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _check_cache(game: str, entry: dict):
    path = _cache_path(game)
    _require(path.stat().st_size == entry["bytes"] and sha256(path.read_bytes()).hexdigest() == entry["cache_sha256"],
             f"{game} cache SHA-256 mismatch")
    tree = compile_tree(game)
    _require(layout_sha256(tree) == entry["layout_sha256"] and tree.params == entry["params"], "Layout mismatch")
    with np.load(path, allow_pickle=False) as archive:
        raw = {k: archive[k] for k in RAW_KEYS}
        _require({k: table_sha256(a) for k, a in raw.items()} == entry["average_sha256"], "Average mismatch")
        pool = materialize_pool(tree, raw)
        _require(set(archive.files) == set(raw) | set(pool), "Cache inventory mismatch")
        for rec in entry["opponents"]:
            name = rec["name"]
            table = archive[name]
            _require(np.array_equal(table, pool[name]), f"{name} replay mismatch")
            _require(all(rec[k] == v for k, v in _stats(tree, table).items()), f"{name} statistics mismatch")
    return tree, raw, pool


def _baseline_smoke(tree, raw, pool) -> dict:
    """Small integration check on visible development hands, outside the effect gates."""
    from src.p2_search_baselines import (
        TreeSearch, discrete_map, fit_dirichlet_em, half_blueprint, solve_cs_rnr, solve_rnr,
    )
    from src.p2_stage1_train import build_history_index, sample_visible_hands

    def seed(purpose, replicate=0):
        return domain_seed("dev", tree.game_key, 32006, replicate, f"cpu_smoke_{purpose}")

    ref = apply_legal_smoothing(tree, raw["avg_cfr_plus"])
    records = sample_visible_hands(tree, build_history_index(tree), ref, pool["mccfr_1"], 64, seed("fit"))
    library = {"uniform": pool["uniform"], "reference": ref}
    chosen = discrete_map(tree, records, library)
    fit = fit_dirichlet_em(tree, records)
    half = half_blueprint(tree, fit, ref)
    check_policy(tree, half.policy, full_support=True)
    ctx = TreeSearch(tree, ref, fit.policy, fit.policy)
    rng = np.random.default_rng(seed("roots"))
    roots = [rng.choice(len(tree.info_keys), p=tree.seat_reach_weights[j % 2]) for j in range(32)]
    searches = [ctx.summarize([ctx.search(i, 64, seed("search", j), method) for j, i in enumerate(roots)])
                for method in ("is_mcts", "uct")]
    responses = {}
    for sol in (solve_rnr(tree, fit.policy, 64), solve_cs_rnr(tree, fit.policy, ref, records, 64)):
        responses[sol.method] = dict(detection_rate=sol.detection_rate, observed_rows=sol.observed_rows,
                                     iterations=sol.iterations, solver_residual=sol.solver_residual,
                                     certificate=sol.safety_certificate)
    return dict(game=tree.game_key, hands=len(records), map_choice=next(iter(chosen.candidates)),
                fit_sha256=table_sha256(fit.policy), half_blueprint_is_rnr=half.is_rnr,
                searches=searches, responses=responses)


def verify(data: dict | None = None, *, cache: bool = False, baselines: bool = False) -> None:
    if data is None:
        data = json.loads(RECEIPT.read_bytes())
    _require(data["stage"] == "P2_DEV_CPU_OPPONENTS" and data["status"] == "DEVELOPMENT_ONLY"
             and data["split"] == "dev" and data["sealed_opponents_touched"] is False, "Wrong scope")
    env = data["env"]
    _require(data["gpu_used"] is False and env["cuda_initialized"] is False and env["cuda_visible_devices"] == ""
             and env["prefix"].endswith("/.venvs/esc-a40") and env["home_free_bytes"] >= 10 * 2**30, "CPU isolation")
    _require(data["source_sha256"] == _source_hashes(), "Source or ruling changed")
    _require(data["reserved_nfsp_seeds"] == list(range(32001, 32006)), "NFSP reservations changed")
    _require(set(data["games"]) == set(SHAPES), "Game inventory mismatch")
    for game, entry in data["games"].items():
        _require(entry["shape"] == SHAPES[game] and entry["cache"] == _cache_path(game).name, game)
        params = univ_poker_params(6, 2) if game == "univ_6r2s" else liars_dice_params(6)
        _require(entry["params"] == params, "Game parameters changed")
        _require(set(entry["average_sha256"]) == set(RAW_KEYS), "Average inventory mismatch")
        rows = entry["opponents"]
        hashes = {r["sha256"] for r in rows}
        _require(len(rows) == len(hashes) == 9, f"{game} duplicate or missing policy")
        for h in (*hashes, *entry["average_sha256"].values(), entry["cache_sha256"], entry["layout_sha256"]):
            _require(re.fullmatch("[0-9a-f]{64}", h), "Malformed SHA-256")
        _check_commitment(game, rows)
        for spec, rec in zip(cpu_specs(game), rows):
            _require(all(rec[k] == v for k, v in spec.items()), "Opponent recipe mismatch")
            _require(0 < rec["min_legal"] <= 1 and rec["max_illegal"] == 0
                     and 0 <= rec["max_row_error"] <= 1e-12, "Invalid policy support or row sum")
        if cache or baselines:
            tables = _check_cache(game, entry)
            if baselines:
                print(json.dumps(_baseline_smoke(*tables), allow_nan=False))
            del tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--generate", action="store_true", help="train, cache, verify, write receipt")
    mode.add_argument("--baselines", action="store_true", help="verify cache and exercise CPU baselines")
    parser.add_argument("--cache", action="store_true", help="also verify local NPZs against the receipt")
    args = parser.parse_args()
    with_cache = args.cache or args.generate or args.baselines
    if with_cache:
        _environment()
    if args.generate:
        generate()
    else:
        verify(cache=args.cache, baselines=args.baselines)
    if with_cache:
        _environment()
    print(f"P2_CPU_POOL_OK games=2 unique_per_game=9 cache={with_cache} "
          f"receipt={sha256(RECEIPT.read_bytes()).hexdigest()}")
