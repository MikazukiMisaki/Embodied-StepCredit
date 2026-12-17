"""Build and verify the standalone v5.3 public reproducibility ZIP archive.

Allowlist-only packaging per docs/v52-review-and-closure-plan.md:
- Includes Typst/Bib sources, recursive evidence CSVs, public JSON receipts,
  standalone read-only verifiers, P2 read-only verifier dependencies, environment
  lock, README, PDF, build receipt, arXiv ASCII abstract, and SHA256SUMS.
- Excludes sealed-panel scripts, blind-author materials, nested prior ZIPs,
  third-party PDFs, server logs, and private caches.
- Extracts the generated ZIP into a fresh temporary directory with no parent
  repository and runs SHA256SUMS + all standalone read-only verifiers.
"""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.verify_v5_3_paper import ARCHIVE51, INDEX51, INDEX53, PDF, RECEIPT, SOURCES_V53, digest  # noqa: E402

ZIP_PATH = ROOT / "paper/leduc-development-2026-12-18-v5.3.zip"
ZIP_SHA_PATH = ROOT / "paper/leduc-development-2026-12-18-v5.3.zip.sha256"
ZIP_DATE_TIME = (2026, 12, 18, 0, 0, 0)

FORBIDDEN_SUBSTRINGS = (
    "leduc_sealed_confirmatory",
    "blind-author-kit",
    "blind-policy-brief",
    "test_leduc_study",
    "test_leduc_manifest",
    "references/papers/",
    ".zip",
    ".log",
    ".lock",  # checked separately so requirements-win-py313.lock is explicitly allowed
)


def collect_allowlist() -> list[str]:
    names: set[str] = set(SOURCES_V53)
    names.update([
        PDF.relative_to(ROOT).as_posix(),
        RECEIPT.relative_to(ROOT).as_posix(),
        ARCHIVE51.relative_to(ROOT).as_posix(),
        "paper/README.md",
        "paper/requirements-win-py313.lock",
        "paper/v51-data.typ",
        "paper/v5-data.typ",
        "paper/v51-evidence.csv",
        "paper/v5-evidence.csv",
        "paper/v5-methods.bib",
        "references/references.bib",
        "references/v5_references.bib",
        "scripts/verify_v4_paper.py",
        "scripts/verify_p2_stage0.py",
        "scripts/verify_p2_cpu_pool.py",
        "scripts/package_v5_3_paper.py",
        "src/p2_stage0_preflight.py",
        "src/p2_stage1_engine.py",
        "src/p2_opponents.py",
        "results/p2_dev_cpu_opponents_2026-12-15.json",
    ])
    if (ROOT / "requirements-paper.txt").is_file():
        names.add("requirements-paper.txt")
    if (ROOT / "src/__init__.py").is_file():
        names.add("src/__init__.py")

    for idx_path in (ROOT / "paper/v5-evidence.csv", INDEX51, INDEX53):
        with idx_path.open(encoding="utf8", newline="") as f:
            for row in csv.reader(f):
                if row:
                    names.add("results/" + row[0])

    ordered = sorted(names)
    for rel in ordered:
        full = ROOT / rel
        if not full.is_file():
            raise FileNotFoundError(f"Allowlisted file missing: {rel}")
        for bad in FORBIDDEN_SUBSTRINGS:
            if bad == ".lock" and rel == "paper/requirements-win-py313.lock":
                continue
            if bad in rel:
                raise ValueError(f"Forbidden file matched allowlist: {rel} ({bad})")
    return ordered


def build_zip(ordered: list[str]) -> tuple[bytes, str]:
    sums_lines: list[str] = []
    entries: list[tuple[str, bytes]] = []
    for rel in ordered:
        raw = (ROOT / rel).read_bytes()
        sums_lines.append(f"{digest(raw)}  {rel}")
        entries.append((rel, raw))
    sums_bytes = ("\n".join(sums_lines) + "\n").encode("utf-8")
    entries.append(("SHA256SUMS", sums_bytes))

    with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tf:
        tmp_zip = Path(tf.name)
    try:
        with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            for rel, raw in entries:
                zi = zipfile.ZipInfo(filename=rel, date_time=ZIP_DATE_TIME)
                zi.compress_type = zipfile.ZIP_DEFLATED
                zi.external_attr = 0o644 << 16
                zf.writestr(zi, raw)
        zip_bytes = tmp_zip.read_bytes()
    finally:
        if tmp_zip.exists():
            tmp_zip.unlink()
    return zip_bytes, digest(zip_bytes)


def verify_extracted_standalone(zip_path: Path) -> None:
    """Extract into an empty temp directory with no parent repo and run all standalone checks."""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    with tempfile.TemporaryDirectory(prefix="esc_v53_standalone_") as td:
        root = Path(td)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(root)

        # 1. Verify SHA256SUMS byte-for-byte
        sums_lines = (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
        listed = set()
        for line in sums_lines:
            expected, rel = line.split("  ", 1)
            listed.add(rel)
            actual = digest((root / rel).read_bytes())
            if actual != expected:
                raise ValueError(f"Extracted SHA256SUMS mismatch for {rel}")
        actual_files = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and p.name != "SHA256SUMS"}
        if actual_files != listed:
            raise ValueError(f"Extracted file set mismatch: {actual_files ^ listed}")

        # 2. Run standalone read-only verifiers from the extracted root
        for script in (
            "scripts/verify_v5_3_paper.py",
            "scripts/verify_p2_stage0.py",
            "scripts/verify_p2_cpu_pool.py",
        ):
            proc = subprocess.run(
                [sys.executable, str(root / script)],
                cwd=str(root),
                env=env,
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Standalone check failed for {script} (rc={proc.returncode}):\n"
                    f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Write ZIP and .sha256 sidecar")
    args = parser.parse_args()

    ordered = collect_allowlist()
    zip_bytes, zip_sha = build_zip(ordered)
    if args.write:
        ZIP_PATH.write_bytes(zip_bytes)
        ZIP_SHA_PATH.write_bytes(f"{zip_sha}  {ZIP_PATH.name}\n".encode("utf-8"))
    if not ZIP_PATH.exists() or not ZIP_SHA_PATH.exists():
        raise FileNotFoundError("Run with --write first to create the v5.3 ZIP and sidecar")
    if ZIP_PATH.read_bytes() != zip_bytes:
        raise ValueError("Existing v5.3 ZIP differs from deterministic rebuild")
    sidecar_sha = ZIP_SHA_PATH.read_text(encoding="utf-8").strip().split()[0]
    if sidecar_sha != zip_sha:
        raise ValueError("ZIP .sha256 sidecar mismatch")

    verify_extracted_standalone(ZIP_PATH)
    print(f"V5.3 STANDALONE ZIP OK | files={len(ordered)} + SHA256SUMS | bytes={len(zip_bytes)} | sha256={zip_sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
