"""Standalone public verifier and deterministic Typst builder for the v5.3 preprint.

Checks:
1. LF-normalized SHA-256 of all v5.3 public release sources (no internal audit docs).
2. Archived v5.1 manifest and v51-evidence.csv integrity (read-only).
3. Derived public Stage 0 & Stage 1 P2 receipts in paper/v53-evidence.csv, including
   pure-NumPy receipt-level verification over all 1,536 archived Stage 1 (R, V) pairs:
   finiteness, three-budget monotonicity of all 16 configuration-by-cell mean paths
   (R(64) > R(256) > R(1024) and V(64) < V(256) < V(1024)), endpoint differences D/dV,
   contrasts H/I, 10,000-replicate within-seed paired bootstrap intervals (seed 31099),
   effect-gate decisions, and unrounded 20-repeat benchmark medians / aggregate speedup.
   (Does not regenerate raw R/V tables from policies, retrain models, or re-run games.)
4. arXiv ASCII abstract companion (<= 1,920 chars, pure ASCII).
5. Zero-warning deterministic Typst compilation using the active Python environment's
   typst==0.15.2 binding (embedding compiler 0.15.1; no external fallback cache),
   layout/section/wording invariants, and byte-exact PDF and build receipt matching.
"""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "paper/manuscript-v5.3.typ"
INDEX53 = ROOT / "paper/v53-evidence.csv"
INDEX51 = ROOT / "paper/v51-evidence.csv"
ARCHIVE51 = ROOT / "results/paper_v5_1_2026-12-14.json"
ARXIV_ABS = ROOT / "paper/arxiv-abstract-v5.3.txt"
PDF = ROOT / "paper/manuscript-v5.3-2026-12-18.pdf"
RECEIPT = ROOT / "results/paper_v5_3_2026-12-18.json"
STAMP_V53 = 1797552000  # 2026-12-18T00:00:00Z
SECTIONS = ("1", "2", "3", "4", "5", "6", "References", "A", "B", "C", "D", "E", "end")
RESULTS = ("Theorem 1", "Proposition 1", "Proposition 2", "Theorem 2", "Proposition 3")
SOURCES_V53 = (
    "paper/manuscript-v5.3.typ",
    "paper/v53-data.typ",
    "paper/v53-evidence.csv",
    "paper/v52-related.bib",
    "paper/v53-related.bib",
    "paper/arxiv-abstract-v5.3.txt",
    "paper/requirements-v5.3-win-py313.lock",
    "paper/PUBLIC_README_v5.3.md",
    "scripts/verify_v5_3_paper.py",
    "scripts/verify_v5_3_stage0_public.py",
    "scripts/verify_v5_3_cpu_pool_public.py",
)
CELLS = ("00", "10", "01", "11")
DELTAS = {"univ_6r2s": 0.005, "liars_dice_1x6": 0.002}


def digest(data: bytes) -> str:
    return sha256(data).hexdigest()


def load_typst():
    """Import typst directly from the active environment without external cache fallback."""
    import typst

    if typst.__version__ != "0.15.2":
        raise RuntimeError(f"Expected typst==0.15.2, found {typst.__version__}")
    return typst


def independent_recompute_stage1(data: dict) -> None:
    """Pure-NumPy receipt-level verification of Stage 1 R/V, monotonicity, CIs, and speedup."""
    if data.get("status") != "DEVELOPMENT_ONLY" or data.get("sealed_opponents_touched") is not False:
        raise ValueError("Invalid Stage 1 provenance")
    red = data.get("public_redaction", {})
    if red.get("derived_from_role") != "p2_stage1_formal_revealed_matrix" or red.get("scientific_payload_modified") is not False:
        raise ValueError("Invalid Stage 1 public_redaction metadata")
    if data.get("mode") != "a40_formal_no_signal" or data.get("stage1_formal_passed") is not False:
        raise ValueError("Unexpected Stage 1 formal outcome")
    if not data.get("formal_gate_eligible") or data.get("config", {}).get("masked"):
        raise ValueError("Stage 1 receipt is not the formal revealed primary matrix")

    # 1. Recompute unrounded benchmark medians and aggregate speedup
    gg = data["gpu_gate"]
    if not gg.get("all_parity_passed") or not gg.get("passes_3x_gate"):
        raise ValueError("Stage 1 engineering gates did not pass")
    cpu_sum = 0.0
    gpu_sum = 0.0
    for key in ("univ_6r2s:S", "univ_6r2s:M", "liars_dice_1x6:S", "liars_dice_1x6:M"):
        par = gg["parity"][key]
        if not par["passed_1e5_gate"] or float(par["max_abs_prob_diff"]) > 1e-5:
            raise ValueError(f"Parity gate failed for {key}")
        bm = gg["benchmarks"][key]
        c_raw = np.asarray(bm["cpu"]["raw_times_ms"], dtype=np.float64)
        g_raw = np.asarray(bm["gpu"]["raw_times_ms"], dtype=np.float64)
        if len(c_raw) != 20 or len(g_raw) != 20 or not (np.all(c_raw > 0) and np.all(g_raw > 0)):
            raise ValueError(f"Invalid raw timing counts for {key}")
        cm = float(np.median(c_raw))
        gm = float(np.median(g_raw))
        if abs(cm - float(bm["cpu"]["median_ms"])) > 1e-12 or abs(gm - float(bm["gpu"]["median_ms"])) > 1e-12:
            raise ValueError(f"Median timing mismatch for {key}")
        cpu_sum += cm
        gpu_sum += gm
    if abs(cpu_sum / gpu_sum - float(gg["aggregate_speedup"])) > 1e-12 or cpu_sum / gpu_sum < 3.0:
        raise ValueError("Aggregate speedup recomputation mismatch")

    # 2. Verify all 1,536 archived (R, V) pairs, three-budget mean monotonicity, and bootstrap CIs
    cfg = data["config"]
    if (
        cfg["pilot_seeds"] != [31001, 31002]
        or cfg["budgets"] != [64, 256, 1024]
        or cfg["batches_per_seed"] != 16
        or cfg["bootstrap_reps"] != 10000
        or cfg["bootstrap_seed"] != 31099
    ):
        raise ValueError("Unexpected Stage 1 formal matrix configuration")

    expected_keys = {"univ_6r2s:S", "univ_6r2s:M", "liars_dice_1x6:S", "liars_dice_1x6:M"}
    if set(data["results"].keys()) != expected_keys:
        raise ValueError("Missing Stage 1 configuration keys")

    rv_pairs = 0
    for key in sorted(expected_keys):
        entry = data["results"][key]
        gk = entry["game"]
        per_seed = entry["per_seed"]
        if sorted(per_seed.keys()) != ["31001", "31002"]:
            raise ValueError(f"{key}: unexpected seeds")

        h_arrs, i_arrs, dv_arrs = [], [], []
        cell_r = {c: {"64": [], "256": [], "1024": []} for c in CELLS}
        cell_v = {c: {"64": [], "256": [], "1024": []} for c in CELLS}
        for sd in ("31001", "31002"):
            batches = per_seed[sd]
            if len(batches) != 16 or [int(b["rep"]) for b in batches] != list(range(16)):
                raise ValueError(f"{key} seed {sd}: incomplete batch sequence")
            hs, is_, dvs = [], [], []
            for b in batches:
                D = {}
                dV = {}
                for c in CELLS:
                    for bk in ("64", "256", "1024"):
                        r_val = float(b["R"][c][bk])
                        v_val = float(b["V"][c][bk])
                        if not (np.isfinite(r_val) and np.isfinite(v_val)):
                            raise ValueError(f"{key} {sd} rep {b['rep']}: non-finite R/V")
                        cell_r[c][bk].append(r_val)
                        cell_v[c][bk].append(v_val)
                        rv_pairs += 1
                    D[c] = float(b["R"][c]["1024"]) - float(b["R"][c]["64"])
                    dV[c] = float(b["V"][c]["1024"]) - float(b["V"][c]["64"])
                    if abs(D[c] - float(b["D"][c])) > 1e-12 or abs(dV[c] - float(b["dV"][c])) > 1e-12:
                        raise ValueError(f"{key} {sd} rep {b['rep']} cell {c}: D/dV mismatch")
                h = D["11"] - D["00"]
                inter = D["11"] - D["10"] - D["01"] + D["00"]
                if abs(h - float(b["H"])) > 1e-12 or abs(inter - float(b["I"])) > 1e-12:
                    raise ValueError(f"{key} {sd} rep {b['rep']}: H or I mismatch")
                if abs(dV["11"] - float(b["dV11"])) > 1e-12:
                    raise ValueError(f"{key} {sd} rep {b['rep']}: dV11 mismatch")
                hs.append(h)
                is_.append(inter)
                dvs.append(dV["11"])
            h_arrs.append(np.asarray(hs, dtype=np.float64))
            i_arrs.append(np.asarray(is_, dtype=np.float64))
            dv_arrs.append(np.asarray(dvs, dtype=np.float64))

        # Assert strict three-budget monotonicity across all 4 cells of this configuration
        for c in CELLS:
            r64, r256, r1024 = (float(np.mean(cell_r[c][bk])) for bk in ("64", "256", "1024"))
            v64, v256, v1024 = (float(np.mean(cell_v[c][bk])) for bk in ("64", "256", "1024"))
            if not (r64 > r256 > r1024):
                raise ValueError(f"{key} cell {c}: R mean path not monotone decreasing ({r64}, {r256}, {r1024})")
            if not (v64 < v256 < v1024):
                raise ValueError(f"{key} cell {c}: V mean path not monotone increasing ({v64}, {v256}, {v1024})")

        rng = np.random.default_rng(31099)
        boot_h = np.zeros(10000, dtype=np.float64)
        boot_i = np.zeros(10000, dtype=np.float64)
        boot_dv = np.zeros(10000, dtype=np.float64)
        for s_idx in range(2):
            draw = rng.integers(0, 16, size=(10000, 16))
            boot_h += h_arrs[s_idx][draw].mean(axis=1) * 0.5
            boot_i += i_arrs[s_idx][draw].mean(axis=1) * 0.5
            boot_dv += dv_arrs[s_idx][draw].mean(axis=1) * 0.5

        stored = entry["gate"]
        delta = DELTAS[gk]
        for name, arrs, boot in (("H", h_arrs, boot_h), ("I", i_arrs, boot_i), ("dV11", dv_arrs, boot_dv)):
            mean_val = float(np.mean([a.mean() for a in arrs]))
            lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
            if abs(mean_val - float(stored[name]["mean"])) > 1e-12:
                raise ValueError(f"{key} {name} mean mismatch")
            if abs(lo - float(stored[name]["ci95"][0])) > 1e-12 or abs(hi - float(stored[name]["ci95"][1])) > 1e-12:
                raise ValueError(f"{key} {name} CI mismatch")

        pass_h = (stored["H"]["ci95"][0] > 0.0) and (stored["H"]["mean"] >= delta)
        pass_i = ((stored["I"]["ci95"][0] > 0.0) or (stored["I"]["ci95"][1] < 0.0)) and (abs(stored["I"]["mean"]) >= delta)
        if pass_h or pass_i or stored["passes_effect_gate"]:
            raise ValueError(f"{key}: unexpected effect gate pass")

    if rv_pairs != 1536:
        raise ValueError(f"Expected 1536 R/V pairs, saw {rv_pairs}")


def verify_inputs():
    sources = {s: digest((ROOT / s).read_bytes().replace(b"\r\n", b"\n")) for s in SOURCES_V53}

    # Verify arXiv ASCII abstract companion
    abs_text = ARXIV_ABS.read_text(encoding="utf8").strip()
    if not abs_text.isascii():
        raise ValueError("paper/arxiv-abstract-v5.3.txt must be pure ASCII")
    if len(abs_text) > 1920:
        raise ValueError(f"paper/arxiv-abstract-v5.3.txt exceeds 1,920 chars ({len(abs_text)})")
    if "H/I" in abs_text:
        raise ValueError("paper/arxiv-abstract-v5.3.txt must spell out the disjunction instead of H/I")

    # Verify archived v5.1 manifest and v51-evidence.csv remain untouched
    arch51_raw = ARCHIVE51.read_bytes()
    arch51 = json.loads(arch51_raw)
    if arch51["status"] != "DEVELOPMENT_ONLY" or arch51.get("sealed_opponents_touched") is not False:
        raise ValueError("Archived v5.1 manifest provenance invalid")
    with INDEX51.open(encoding="utf8", newline="") as f:
        v51_pairs = dict(csv.reader(f))
    if len(v51_pairs) != 4:
        raise ValueError("Expected 4 receipts in paper/v51-evidence.csv")
    for name, expected in v51_pairs.items():
        if digest((ROOT / "results" / name).read_bytes()) != expected:
            raise ValueError(f"v5.1 receipt digest mismatch: results/{name}")

    with INDEX53.open(encoding="utf8", newline="") as f:
        pairs = list(csv.reader(f))
    hashes = dict(pairs)
    if len(hashes) != len(pairs) or len(hashes) != 2:
        raise ValueError("Expected exactly 2 public P2 receipts in paper/v53-evidence.csv")

    p2_cpu = 0.0
    p2_gpu_seconds = 0.0
    for name, expected in hashes.items():
        raw = (ROOT / "results" / name).read_bytes()
        if digest(raw) != expected:
            raise ValueError(f"Digest mismatch for results/{name}")
        data = json.loads(raw)
        if data["status"] != "DEVELOPMENT_ONLY" or data.get("sealed_opponents_touched") is not False:
            raise ValueError(f"Invalid provenance in results/{name}")
        if name == "p2_stage0_preflight_2026-12-15_public.json":
            if data.get("gpu_used") is not False:
                raise ValueError("Stage 0 receipt must have gpu_used=False")
            if data.get("public_redaction", {}).get("scientific_payload_modified") is not False:
                raise ValueError("Stage 0 public_redaction invalid")
            p2_cpu += float(data["cpu_seconds"])
        elif name == "p2_stage1_formal_724dd77_public.json":
            independent_recompute_stage1(data)
            p2_cpu += float(data["timings"]["cpu_seconds"])
            p2_gpu_seconds += float(data["budget"]["lock_elapsed_seconds"])
        else:
            raise ValueError(f"Unexpected entry in paper/v53-evidence.csv: {name}")

    return (
        sources,
        {"results/" + k: v for k, v in hashes.items()},
        digest(arch51_raw),
        float(arch51["recorded_experiment_cpu_seconds"]),
        p2_cpu,
        p2_gpu_seconds,
        len(abs_text),
    )


def build():
    sources, evidence53, arch51_sha, v51_cpu, p2_cpu, p2_gpu_s, abs_chars = verify_inputs()
    typst = load_typst()
    options = dict(root=str(ROOT), ignore_system_fonts=True)
    pdf, warnings = typst.compile_with_warnings(str(SOURCE), timestamp=STAMP_V53, **options)
    if warnings:
        raise ValueError([w.diagnostic for w in warnings])
    entries = json.loads(typst.query(str(SOURCE), "metadata", field="value", **options))
    if tuple(entry["name"] for entry in entries) != SECTIONS:
        raise ValueError(f"Unexpected section or appendix order: {[e['name'] for e in entries]}")
    pages = {entry["name"]: entry["page"] for entry in entries}
    count = pages.pop("end")
    if (
        list(pages.values()) != sorted(set(pages.values()))
        or pages["1"] != 1
        or count < pages["E"]
        or pages["6"] <= pages["5"]
    ):
        raise ValueError(f"Unexpected pagination {pages}")

    body = SOURCE.read_text(encoding="utf8")
    results = re.findall(r"\*(Theorem|Proposition) (\d+) \(", body)
    if [" ".join(pair) for pair in results] != list(RESULTS):
        raise ValueError(f"Unexpected theorem and proposition hierarchy: {results}")
    if "#pagebreak" in body or "pagebreak(" in body:
        raise ValueError("Manual page break survived the publication layout")
    if len(re.findall(r"^= ", body, re.M)) != 11 or re.findall(r"\*Lemma B\.(\d+) \(", body) != list("12"):
        raise ValueError("Expected six sections, five appendices and two supporting lemmas")
    forbidden_tokens = (
        "PREREG" + ".md",
        "unittest " + "discover",
        "leduc_sealed_" + "confirmatory",
        "blind-author-" + "kit",
        "$H/" + "I$",
    )
    for forbidden in forbidden_tokens:
        if forbidden in body:
            raise ValueError(f"Forbidden token survived in v5.3 source: {forbidden}")
    if re.search(r"Prop\. \d+ on p\.", body):
        raise ValueError("Page-bound citation survived")

    record = dict(
        status="DEVELOPMENT_ONLY",
        sealed_opponents_touched=False,
        typst_python_binding=typst.__version__,
        typst_pdf_creator_note="Python typst 0.15.2 embeds Typst compiler 0.15.1; verify by PDF byte SHA-256",
        timestamp=STAMP_V53,
        ignore_system_fonts=True,
        warnings=[],
        arxiv_abstract_ascii_chars=abs_chars,
        inputs_sha256_lf=sources,
        p2_public_evidence_sha256=evidence53,
        archived_v5_1_manifest_sha256=arch51_sha,
        v5_1_recorded_experiment_cpu_seconds=v51_cpu,
        p2_recorded_cpu_seconds=p2_cpu,
        p2_recorded_a40_gpu_seconds=p2_gpu_s,
        section_pages=pages,
        pages=count,
        pdf=PDF.name,
        pdf_sha256=digest(pdf),
    )
    return pdf, (json.dumps(record, indent=2, sort_keys=True) + "\n").encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Write v5.3 PDF and build receipt")
    args = parser.parse_args()
    pdf, receipt = build()
    if args.write:
        PDF.write_bytes(pdf)
        RECEIPT.write_bytes(receipt)
    if not PDF.exists() or not RECEIPT.exists():
        raise FileNotFoundError("Run with --write first to generate v5.3 PDF and build receipt")
    if PDF.read_bytes() != pdf or RECEIPT.read_bytes() != receipt:
        raise ValueError("The v5.3 PDF or build receipt differs from the reproducible build")
    r = json.loads(receipt)
    print(
        r["status"],
        r["pages"],
        "pages,",
        len(r["p2_public_evidence_sha256"]),
        "public P2 receipts,",
        len(r["inputs_sha256_lf"]),
        "v5.3 sources, abstract",
        r["arxiv_abstract_ascii_chars"],
        "ASCII chars, no warnings",
    )
    print("P2 GPU seconds", r["p2_recorded_a40_gpu_seconds"], "| P2 CPU seconds", r["p2_recorded_cpu_seconds"])
    print("PDF", digest(pdf))
    print("Receipt", digest(receipt))


if __name__ == "__main__":
    main()
