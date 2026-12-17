"""Verify the v5.2 evidence index (v5.1 archived + P2 Stage 0/1 receipts), compile PDF and receipt."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.dispatch_p2_pilot import verify_result  # noqa: E402
from scripts.verify_v4_paper import binding  # noqa: E402
from src.p2_stage1_eval import verify_stage1_receipt_math  # noqa: E402

SOURCE = ROOT / "paper/manuscript-v5.2.typ"
INDEX52 = ROOT / "paper/v52-evidence.csv"
ARCHIVE51 = ROOT / "results/paper_v5_1_2026-12-14.json"
PDF = ROOT / "paper/manuscript-v5.2-2026-12-17.pdf"
RECEIPT = ROOT / "results/paper_v5_2_2026-12-17.json"
STAMP_V52 = 1797465600  # 2026-12-17T00:00:00Z
SECTIONS = ("1", "2", "3", "4", "5", "6", "References", "A", "B", "C", "D", "E", "end")
RESULTS = ("Theorem 1", "Proposition 1", "Proposition 2", "Theorem 2", "Proposition 3")
SOURCES_V52 = (
    "paper/manuscript-v5.2.typ",
    "paper/v52-data.typ",
    "paper/v52-evidence.csv",
    "paper/v52-related.bib",
    "docs/p2-gatekeeper-ruling.md",
    "docs/p2-stage1-results-2026-12-17.md",
    "references/2026-12-16-novelty-and-next-directions.md",
    "scripts/verify_v5_2_paper.py",
)


def digest(data: bytes) -> str:
    return sha256(data).hexdigest()


def verify_inputs():
    sources = {s: digest((ROOT / s).read_bytes().replace(b"\r\n", b"\n")) for s in SOURCES_V52}

    # Verify frozen v5.1 manifest remains untouched
    arch51_raw = ARCHIVE51.read_bytes()
    arch51 = json.loads(arch51_raw)
    if arch51["status"] != "DEVELOPMENT_ONLY" or arch51.get("sealed_opponents_touched") is not False:
        raise ValueError("Archived v5.1 manifest provenance invalid")

    with INDEX52.open(encoding="utf8", newline="") as f:
        pairs = list(csv.reader(f))
    hashes = dict(pairs)
    if len(hashes) != len(pairs) or len(hashes) != 2:
        raise ValueError("Expected exactly 2 P2 receipts in paper/v52-evidence.csv")

    p2_cpu = 0.0
    p2_gpu_seconds = 0.0
    for name, expected in hashes.items():
        raw = (ROOT / "results" / name).read_bytes()
        if digest(raw) != expected:
            raise ValueError(f"Digest mismatch for results/{name}")
        data = json.loads(raw)
        if data["status"] != "DEVELOPMENT_ONLY" or data.get("sealed_opponents_touched") is not False:
            raise ValueError(f"Invalid provenance in results/{name}")
        if name == "p2_stage0_preflight_2026-12-15.json":
            if data.get("gpu_used") is not False:
                raise ValueError("Stage 0 receipt must have gpu_used=False")
            p2_cpu += float(data["cpu_seconds"])
        elif name == "p2_stage1_formal_724dd77.json":
            verify_stage1_receipt_math(data)
            verify_result(data)
            if data.get("mode") != "a40_formal_no_signal" or data.get("stage1_formal_passed") is not False:
                raise ValueError("Stage 1 formal receipt status mismatch")
            p2_cpu += float(data["timings"]["cpu_seconds"])
            p2_gpu_seconds += float(data["budget"]["lock_elapsed_seconds"])

    return (
        sources,
        {"results/" + k: v for k, v in hashes.items()},
        digest(arch51_raw),
        float(arch51["recorded_experiment_cpu_seconds"]),
        p2_cpu,
        p2_gpu_seconds,
    )


def build():
    sources, evidence52, arch51_sha, v51_cpu, p2_cpu, p2_gpu_s = verify_inputs()
    typst = binding()
    options = dict(root=str(ROOT), ignore_system_fonts=True)
    pdf, warnings = typst.compile_with_warnings(str(SOURCE), timestamp=STAMP_V52, **options)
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
    if "PREREG.md" in body or re.search(r"Prop\. \d+ on p\.", body):
        raise ValueError("Draft protocol or page-bound citation survived")

    record = dict(
        status="DEVELOPMENT_ONLY",
        sealed_opponents_touched=False,
        typst=typst.__version__,
        timestamp=STAMP_V52,
        ignore_system_fonts=True,
        warnings=[],
        inputs_sha256_lf=sources,
        p2_evidence_sha256=evidence52,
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
    parser.add_argument("--write", action="store_true", help="Write or overwrite v5.2 PDF and build receipt")
    args = parser.parse_args()
    pdf, receipt = build()
    if args.write:
        PDF.write_bytes(pdf)
        RECEIPT.write_bytes(receipt)
    if not PDF.exists() or not RECEIPT.exists():
        raise FileNotFoundError("Run with --write first to generate v5.2 PDF and build receipt")
    if PDF.read_bytes() != pdf or RECEIPT.read_bytes() != receipt:
        raise ValueError("The v5.2 PDF or build receipt differs from the reproducible build")
    r = json.loads(receipt)
    print(
        r["status"],
        r["pages"],
        "pages,",
        len(r["p2_evidence_sha256"]),
        "new P2 evidence files,",
        len(r["inputs_sha256_lf"]),
        "v5.2 source files, no warnings",
    )
    print("P2 GPU seconds", r["p2_recorded_a40_gpu_seconds"], "| P2 CPU seconds", r["p2_recorded_cpu_seconds"])
    print("PDF", digest(pdf))
    print("Receipt", digest(receipt))


if __name__ == "__main__":
    main()
