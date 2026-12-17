"""Generate and verify metadata-redacted public copies of the three P2 receipts.

Repository-internal helper (not bundled in the public release archive).
- Preserves the three original internal P2 receipts untouched byte-for-byte.
- Produces derived public copies with host/account/path/GPU-UUID/internal-doc
  metadata removed or replaced by explicit redacted placeholders.
- Programmatically verifies that 100% of scientific payloads are identical
  between each original receipt and its derived public copy.
"""
from __future__ import annotations

import argparse
import copy
from hashlib import sha256
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]

PAIRS = (
    ("results/p2_stage0_preflight_2026-12-15.json", "results/p2_stage0_preflight_2026-12-15_public.json"),
    ("results/p2_stage1_formal_724dd77.json", "results/p2_stage1_formal_724dd77_public.json"),
    ("results/p2_dev_cpu_opponents_2026-12-15.json", "results/p2_dev_cpu_opponents_2026-12-15_public.json"),
)

# Regex patterns that must never appear in derived public receipts.
FORBIDDEN_PUBLIC_RE = re.compile(
    r"lizening|acce1|sdxsrv03|acc28b43e0d2|GPU-[0-9a-f-]+|/home/|/tmp/|alfworld|Backups|gatekeeper-ruling|prelaunch-audit",
    re.IGNORECASE,
)


def _canonical_json(obj: dict) -> bytes:
    return (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def _redact_stage0(orig: dict) -> dict:
    pub = copy.deepcopy(orig)
    env = pub["env"]
    env["hostname"] = "<redacted-linux-host>"
    env["prefix"] = "<redacted-venv>/esc-a40"
    env.pop("alfworld_env_untouched", None)
    pub.pop("ruling_sha256", None)
    pub.pop("source_sha256", None)
    pub["public_redaction"] = {
        "derived_from_role": "p2_stage0_cpu_preflight",
        "scientific_payload_modified": False,
        "replaced_fields": {
            "env.hostname": "<redacted-linux-host>",
            "env.prefix": "<redacted-venv>/esc-a40",
        },
        "removed_fields": [
            "env.<internal_sibling_env_flag>",
            "ruling_sha256",
            "source_sha256",
        ],
    }
    return pub


def _assert_stage0_equal(orig: dict, pub: dict) -> None:
    scientific_keys = (
        "status",
        "stage",
        "sealed_opponents_touched",
        "gpu_used",
        "generated_utc",
        "cpu_seconds",
        "wall_seconds",
        "tree_census",
        "leduc_6rank_theorem2_recovery",
        "liars_dice_1x6_channel",
        "evaluator_routing",
    )
    for k in scientific_keys:
        if orig[k] != pub[k]:
            raise ValueError(f"Stage 0 scientific mismatch in key {k}")
    env_keys = (
        "base_prefix",
        "home_free_bytes",
        "home_free_ge_10gib",
        "home_free_gib",
        "module_paths",
        "numpy",
        "open_spiel",
        "pip_cache_removed",
        "platform",
        "python",
        "system_site_packages",
        "torch",
    )
    for k in env_keys:
        if orig["env"][k] != pub["env"][k]:
            raise ValueError(f"Stage 0 env scientific mismatch in key {k}")


def _redact_stage1(orig: dict) -> dict:
    pub = copy.deepcopy(orig)
    pub["env"]["hostname"] = "<redacted-linux-host>"
    pub["device_reconciliation"]["cuda_visible_devices"] = "<redacted-a40-uuid>"
    pub["device_reconciliation"]["expected_gpu_uuid"] = "<redacted-a40-uuid>"
    pub["in_lock_gpu_snapshot"]["uuid"] = "<redacted-a40-uuid>"
    pub["pre_lock_gpu_snapshot"]["uuid"] = "<redacted-a40-uuid>"
    for game_entry in pub["opponents"].values():
        for opp_entry in game_entry.values():
            arts = opp_entry.get("artifacts", {})
            for field in ("policy_file", "weights_file"):
                if field in arts and isinstance(arts[field], str):
                    arts[field] = Path(arts[field]).name
    for internal_key in ("source_sha256", "dispatch_manifest_sha256", "dispatcher_sha256"):
        pub.pop(internal_key, None)
    pub["public_redaction"] = {
        "derived_from_role": "p2_stage1_formal_revealed_matrix",
        "scientific_payload_modified": False,
        "replaced_fields": {
            "env.hostname": "<redacted-linux-host>",
            "device_reconciliation.cuda_visible_devices": "<redacted-a40-uuid>",
            "device_reconciliation.expected_gpu_uuid": "<redacted-a40-uuid>",
            "in_lock_gpu_snapshot.uuid": "<redacted-a40-uuid>",
            "pre_lock_gpu_snapshot.uuid": "<redacted-a40-uuid>",
            "opponents.*.*.artifacts.{policy_file,weights_file}": "basename_only",
        },
        "removed_fields": [
            "source_sha256",
            "dispatch_manifest_sha256",
            "dispatcher_sha256",
        ],
    }
    return pub


def _assert_stage1_equal(orig: dict, pub: dict) -> None:
    scientific_keys = (
        "status",
        "stage",
        "mode",
        "formal_gate_eligible",
        "stage1_formal_passed",
        "effect_gate_status",
        "effect_gate_passed",
        "gpu_used",
        "sealed_opponents_touched",
        "dispatch_revision",
        "git_head",
        "hold_or_failure_reason",
        "pending_items",
        "reap_info",
        "started_utc",
        "finished_utc",
        "generated_utc",
        "budget",
        "config",
        "timings",
        "peak_vram_bytes",
        "gpu_gate",
        "progress",
        "reference_policies",
        "validation_history_sha256",
        "results",
    )
    for k in scientific_keys:
        if orig[k] != pub[k]:
            raise ValueError(f"Stage 1 scientific mismatch in key {k}")
    for k in ("cpu_count", "numpy", "open_spiel", "python", "torch", "torch_num_threads"):
        if orig["env"][k] != pub["env"][k]:
            raise ValueError(f"Stage 1 env scientific mismatch in key {k}")
    for k in ("cuda_device_count", "cuda_device_name"):
        if orig["device_reconciliation"][k] != pub["device_reconciliation"][k]:
            raise ValueError(f"Stage 1 device_reconciliation mismatch in key {k}")
    for snap in ("in_lock_gpu_snapshot", "pre_lock_gpu_snapshot"):
        for k in ("index", "memory_free_mib", "memory_total_mib", "memory_used_mib", "name", "utilization_gpu"):
            if orig[snap][k] != pub[snap][k]:
                raise ValueError(f"Stage 1 {snap} mismatch in key {k}")
    if set(orig["opponents"]) != set(pub["opponents"]):
        raise ValueError("Stage 1 opponents games mismatch")
    for gk in orig["opponents"]:
        for sk in orig["opponents"][gk]:
            o_opp = copy.deepcopy(orig["opponents"][gk][sk])
            p_opp = copy.deepcopy(pub["opponents"][gk][sk])
            for field in ("policy_file", "weights_file"):
                o_opp["artifacts"][field] = Path(o_opp["artifacts"][field]).name
            if o_opp != p_opp:
                raise ValueError(f"Stage 1 opponent mismatch for {gk}:{sk}")


def _redact_cpu_pool(orig: dict) -> dict:
    pub = copy.deepcopy(orig)
    pub["env"]["prefix"] = "<redacted-venv>/esc-a40"
    pub.pop("source_sha256", None)
    pub["public_redaction"] = {
        "derived_from_role": "p2_dev_cpu_opponents",
        "scientific_payload_modified": False,
        "replaced_fields": {
            "env.prefix": "<redacted-venv>/esc-a40",
        },
        "removed_fields": [
            "source_sha256",
        ],
    }
    return pub


def _assert_cpu_pool_equal(orig: dict, pub: dict) -> None:
    scientific_keys = (
        "status",
        "stage",
        "split",
        "gpu_used",
        "sealed_opponents_touched",
        "reserved_nfsp_seeds",
        "games",
        "table_encoding",
        "wall_seconds",
    )
    for k in scientific_keys:
        if orig[k] != pub[k]:
            raise ValueError(f"CPU pool scientific mismatch in key {k}")
    for k in ("python", "numpy", "open_spiel", "cuda_visible_devices", "cuda_initialized", "home_free_bytes"):
        if orig["env"][k] != pub["env"][k]:
            raise ValueError(f"CPU pool env mismatch in key {k}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Write derived public P2 receipts")
    args = parser.parse_args()

    handlers = (
        (_redact_stage0, _assert_stage0_equal),
        (_redact_stage1, _assert_stage1_equal),
        (_redact_cpu_pool, _assert_cpu_pool_equal),
    )

    for (orig_rel, pub_rel), (redactor, checker) in zip(PAIRS, handlers):
        orig = json.loads((ROOT / orig_rel).read_bytes())
        pub = redactor(orig)
        checker(orig, pub)
        pub_bytes = _canonical_json(pub)
        hits = sorted(set(FORBIDDEN_PUBLIC_RE.findall(pub_bytes.decode("utf-8"))))
        if hits:
            raise ValueError(f"Residual identifying token in {pub_rel}: {hits}")
        out_path = ROOT / pub_rel
        if args.write:
            out_path.write_bytes(pub_bytes)
        if not out_path.exists():
            raise FileNotFoundError(f"Missing {pub_rel}; run with --write")
        if out_path.read_bytes() != pub_bytes:
            raise ValueError(f"Derived receipt drift in {pub_rel}")
        print(f"OK {pub_rel} | bytes={len(pub_bytes)} | sha256={sha256(pub_bytes).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
