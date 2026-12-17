"""Verify the derived public P2 dual-game CPU opponent-pool receipt (read-only, 0 GPU)."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / "results/p2_dev_cpu_opponents_2026-12-15_public.json"

SHAPES = {"univ_6r2s": [4032, 3], "liars_dice_1x6": [24576, 13]}
FROZEN_POOLS = {
    "univ_6r2s": "be30bad125dfa01dcd467d768bf451abd70ca5c69ec7aadd61249f6efaa48b9d",
    "liars_dice_1x6": "83fa36a53ac3aa03c972ee5f5e3e526823342bf09660f78564ff233480f12ef7",
}
RAW_KEYS = ("avg_mccfr_1", "avg_mccfr_2", "avg_cfr_plus")
EXPECTED_PARAMS = {
    "univ_6r2s": {
        "betting": "limit",
        "numPlayers": 2,
        "numRounds": 2,
        "blind": "1 1",
        "raiseSize": "2 4",
        "firstPlayer": "1 1",
        "maxRaises": "2 2",
        "numSuits": 2,
        "numRanks": 6,
        "numHoleCards": 1,
        "numBoardCards": "0 1",
        "stack": "100 100",
    },
    "liars_dice_1x6": {
        "players": 2,
        "numdice": 1,
        "dice_sides": 6,
        "bidding_rule": "reset-face",
    },
}
EXPECTED_NAMES = {
    "univ_6r2s": (
        "mccfr_1",
        "mccfr_2",
        "cfr_plus_tau_0.6",
        "cfr_plus_tau_1.8",
        "slow_play_pair",
        "polarized",
        "call_biased",
        "tempo",
        "uniform",
    ),
    "liars_dice_1x6": (
        "mccfr_1",
        "mccfr_2",
        "cfr_plus_tau_0.6",
        "cfr_plus_tau_1.8",
        "conservative_bid",
        "jump_bid",
        "early_challenge",
        "late_challenge",
        "uniform",
    ),
}
EXPECTED_FAMILIES = (
    "external_sampling_mccfr",
    "external_sampling_mccfr",
    "cfr_plus",
    "cfr_plus",
    "rule",
    "rule",
    "rule",
    "rule",
    "uniform",
)


def _require(ok: bool, label: str) -> None:
    if not ok:
        raise ValueError(label)


def verify() -> str:
    raw = RECEIPT.read_bytes()
    data = json.loads(raw)

    _require(
        data["stage"] == "P2_DEV_CPU_OPPONENTS"
        and data["status"] == "DEVELOPMENT_ONLY"
        and data["split"] == "dev"
        and data["sealed_opponents_touched"] is False,
        "Wrong scope",
    )
    red = data["public_redaction"]
    _require(
        red["derived_from_role"] == "p2_dev_cpu_opponents"
        and red["scientific_payload_modified"] is False,
        "Invalid redaction metadata",
    )
    env = data["env"]
    _require(
        data["gpu_used"] is False
        and env["cuda_initialized"] is False
        and env["cuda_visible_devices"] == ""
        and env["prefix"] == "<redacted-venv>/esc-a40"
        and env["home_free_bytes"] >= 10 * 2**30,
        "CPU isolation check failed",
    )
    _require(data["reserved_nfsp_seeds"] == list(range(32001, 32006)), "NFSP reservations changed")
    _require(set(data["games"]) == set(SHAPES), "Game inventory mismatch")

    for game, entry in data["games"].items():
        _require(entry["shape"] == SHAPES[game], f"{game} shape mismatch")
        _require(entry["cache"] == f"p2_dev_cpu_{game}.npz", f"{game} cache name mismatch")
        _require(entry["params"] == EXPECTED_PARAMS[game], f"{game} parameters mismatch")
        _require(set(entry["average_sha256"]) == set(RAW_KEYS), f"{game} average inventory mismatch")

        rows = entry["opponents"]
        hashes = {r["sha256"] for r in rows}
        _require(len(rows) == len(hashes) == 9, f"{game} duplicate or missing policy")
        _require(tuple(r["name"] for r in rows) == EXPECTED_NAMES[game], f"{game} opponent names mismatch")
        _require(tuple(r["family"] for r in rows) == EXPECTED_FAMILIES, f"{game} opponent families mismatch")
        _require([r["seed"] for r in rows] == list(range(32006, 32015)), f"{game} opponent seeds mismatch")

        for h in (*hashes, *entry["average_sha256"].values(), entry["cache_sha256"], entry["layout_sha256"]):
            _require(bool(re.fullmatch(r"[0-9a-f]{64}", h)), "Malformed SHA-256")

        commitment = sha256("".join(r["sha256"] for r in rows).encode("ascii")).hexdigest()
        _require(commitment == FROZEN_POOLS[game], f"{game} frozen policy commitment changed")

        for rec in rows:
            _require(
                0 < rec["min_legal"] <= 1
                and rec["max_illegal"] == 0
                and 0 <= rec["max_row_error"] <= 1e-12,
                f"{game} invalid policy support or row sum",
            )

    return sha256(raw).hexdigest()


if __name__ == "__main__":
    receipt_sha = verify()
    print(f"P2_CPU_POOL_PUBLIC_OK games=2 unique_per_game=9 cache=False receipt={receipt_sha}")
