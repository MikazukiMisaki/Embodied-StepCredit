"""Verify the P2 Stage 0 CPU preflight receipt and source integrity (0 GPU)."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src/p2_stage0_preflight.py"
RULING = ROOT / "docs/p2-gatekeeper-ruling.md"
RECEIPT = ROOT / "results/p2_stage0_preflight_2026-12-15.json"


def sha256_lf(path: Path) -> str:
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def verify() -> dict:
    raw = RECEIPT.read_bytes()
    data = json.loads(raw)

    assert data["status"] == "DEVELOPMENT_ONLY"
    assert data["stage"] == "P2_STAGE0_CPU_PREFLIGHT"
    assert data["sealed_opponents_touched"] is False
    assert data["gpu_used"] is False
    assert data["source_sha256"] == sha256_lf(SOURCE), "Source SHA-256 mismatch"
    assert data["ruling_sha256"] == sha256_lf(RULING), "Ruling SHA-256 mismatch"
    assert data["wall_seconds"] < 900.0

    env = data["env"]
    assert env["prefix"].endswith("/.venvs/esc-a40")
    assert env["base_prefix"] == "/usr"
    assert env["system_site_packages"] is False
    assert env["pip_cache_removed"] is True
    assert env["home_free_ge_10gib"] is True and env["home_free_gib"] >= 10.0
    assert env["alfworld_env_untouched"] is True
    assert set(env["module_paths"]) == {"numpy", "pyspiel", "torch"}
    assert all(not p.startswith("/") and "alfworld" not in p.lower() for p in env["module_paths"].values())
    torch_info = env["torch"]
    assert torch_info["installed"] is True
    assert torch_info["cuda_build"] == "12.4"
    assert torch_info["cuda_visible_devices"] == ""
    assert torch_info["cpu_tensor_check_ok"] is True
    assert torch_info["cuda_initialized"] is False

    tc = data["tree_census"]
    assert tc["leduc_iso_3r2s"]["total_infosets"] == 288
    assert tc["leduc_raw_3r2s"]["total_infosets"] == tc["univ_3r2s"]["total_infosets"] == 936
    assert tc["leduc_raw_3r2s"]["decision_nodes"] == tc["univ_3r2s"]["decision_nodes"] == 3780
    assert tc["leduc_raw_3r2s"]["terminal_nodes"] == tc["univ_3r2s"]["terminal_nodes"] == 5520
    assert tc["univ_5r2s"]["total_infosets"] == 2760
    assert tc["univ_6r2s"]["total_infosets"] == 4032
    assert tc["univ_6r2s"]["decision_nodes"] == 40392
    assert tc["univ_6r2s"]["terminal_nodes"] == 59928
    assert tc["liars_dice_1x3"]["total_infosets"] == 192
    assert tc["liars_dice_1x6"]["total_infosets"] == 24576
    assert tc["liars_dice_1x6"]["decision_nodes"] == 147456
    assert tc["liars_dice_1x6"]["terminal_nodes"] == 147420
    assert all(entry["zero_sum_verified"] is True for entry in tc.values())

    l6 = data["leduc_6rank_theorem2_recovery"]
    assert l6["showdown_cases_verified"] == 1320
    assert l6["rank_isomorphic_sets"]["total"] == 1116
    assert l6["physical_12card_sets"]["total"] == 4032
    assert l6["kappa2"]["rank_r1"] == 11.0 and l6["kappa2"]["physical_r1"] == 11.0
    assert l6["inverse_col_norm_sq"]["rank_r1"] == 101
    assert l6["inverse_col_norm_sq"]["physical_r1"] == 111
    assert l6["inverse_inf_norm"] == {
        "rank_r1": 19,
        "rank_r2_joint": 154,
        "physical_r1": 21,
        "physical_r2_joint": 209,
    }
    assert max(l6["recovery_float64"]["rank_max_errors"].values()) < 1e-12
    assert max(l6["recovery_float64"]["physical_max_errors"].values()) < 1e-12
    assert max(l6["recovery_longdouble"]["rank_max_errors"].values()) < 1e-14
    assert max(l6["recovery_longdouble"]["physical_max_errors"].values()) < 1e-14
    assert abs(l6["exact_projection_mass"] - 1.0) < 1e-12

    d6 = data["liars_dice_1x6_channel"]
    assert d6["chance_matrix_rank"] == 1
    assert d6["rank1_scope"] == "initial_chance_mixing_channel_only"
    assert d6["distinct_response_witness"]["max_observed_diff"] < 1e-15
    te = d6["tensor_encoding_check"]
    assert te["visited_infosets"] == 24576
    assert te["info_tensor_collisions"] == 0
    assert te["obs_tensor_collisions"] == 540
    assert abs(d6["exact_projection_mass"] - 1.0) < 1e-12

    rt = data["evaluator_routing"]
    for key in ("univ_6r2s", "liars_dice_1x6"):
        assert rt[key]["passes_all_three"] is True
        assert rt[key]["selected_evaluator"] == "cpu_exact_projection"
        assert rt[key]["proj_wall_seconds"] <= 10.0
        assert rt[key]["decision_nodes"] <= 1_000_000
        assert rt[key]["estimated_terminal_index_mib"] <= 512.0

    return {
        "receipt_sha256": sha256(raw).hexdigest(),
        "source_sha256": data["source_sha256"],
        "ruling_sha256": data["ruling_sha256"],
        "univ_6r2s_infosets": tc["univ_6r2s"]["total_infosets"],
        "liars_dice_1x6_infosets": tc["liars_dice_1x6"]["total_infosets"],
        "routing": {k: v["selected_evaluator"] for k, v in rt.items()},
    }


if __name__ == "__main__":
    summary = verify()
    print(
        f"P2_STAGE0_OK receipt={summary['receipt_sha256']} "
        f"univ_6r2s={summary['univ_6r2s_infosets']} "
        f"liars_dice_1x6={summary['liars_dice_1x6_infosets']} "
        f"routing={summary['routing']}"
    )
