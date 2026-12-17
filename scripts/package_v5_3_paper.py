"""Build and verify the standalone v5.3 public reproducibility ZIP archive.

Allowlist-only packaging:
- Ships release-only README.md (copied from paper/PUBLIC_README_v5.3.md),
  paper/requirements-v5.3-win-py313.lock (with typst==0.15.2), Typst/Bib sources,
  evidence CSV indexes, public JSON receipts (including the three metadata-redacted
  *_public.json P2 receipts), the three standalone public read-only verifiers,
  the compiled PDF, build receipt, arXiv ASCII abstract, and SHA256SUMS.
- Excludes all internal operational records, host/account/GPU-UUID identifiers,
  sealed-panel scripts, blind-author materials, nested prior ZIPs, third-party
  PDFs, server logs, and private caches.
- Extracts the generated ZIP into a fresh temporary directory with no parent
  repository, user site packages, PYTHONPATH, or local fallback cache and runs
  SHA256SUMS, privacy scans, and all three standalone read-only verifiers.
"""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import re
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

FORBIDDEN_NAME_TOKENS = (
    "leduc_sealed_confirmatory",
    "blind-author-kit",
    "blind-policy-brief",
    "test_leduc_study",
    "test_leduc_manifest",
    "references/papers/",
    "docs/",
    "src/",
    ".zip",
    ".log",
    "requirements-win-py313.lock",
    "verify_v4_paper.py",
    "verify_p2_stage0.py",
    "verify_p2_cpu_pool.py",
    "paper/README.md",
)

FORBIDDEN_CONTENT_RE = re.compile(
    "|".join((
        r"lize" + r"ning",
        r"sdxs" + r"rv03",
        r"acc28b43" + r"e0d2",
        r"GPU-[0-9a-f]{8}-",
        r"/ho" + r"me/",
        r"/tm" + r"p/p2-",
        r"C:\\\\Users\\\\",
        r"D:\\\\Backups",
        r"alf" + r"world",
        r"unittest\s+dis" + r"cover",
        r"gatekeeper-ru" + r"ling",
    )),
    re.IGNORECASE,
)


def collect_allowlist() -> list[tuple[str, str]]:
    """Return sorted (archive_member_path, repo_relative_source_path) pairs."""
    repo_files: set[str] = set(SOURCES_V53)
    repo_files.update([
        PDF.relative_to(ROOT).as_posix(),
        RECEIPT.relative_to(ROOT).as_posix(),
        ARCHIVE51.relative_to(ROOT).as_posix(),
        "paper/v51-data.typ",
        "paper/v5-data.typ",
        "paper/v51-evidence.csv",
        "paper/v5-evidence.csv",
        "paper/v5-methods.bib",
        "references/references.bib",
        "references/v5_references.bib",
        "results/p2_dev_cpu_opponents_2026-12-15_public.json",
    ])

    for idx_path in (ROOT / "paper/v5-evidence.csv", INDEX51, INDEX53):
        with idx_path.open(encoding="utf8", newline="") as f:
            for row in csv.reader(f):
                if row:
                    repo_files.add("results/" + row[0])

    pairs: list[tuple[str, str]] = [("README.md", "paper/PUBLIC_README_v5.3.md")]
    for rel in sorted(repo_files):
        pairs.append((rel, rel))

    for member, src_rel in pairs:
        full = ROOT / src_rel
        if not full.is_file():
            raise FileNotFoundError(f"Allowlisted file missing: {src_rel}")
        for bad in FORBIDDEN_NAME_TOKENS:
            if bad in member or bad in src_rel:
                raise ValueError(f"Forbidden file matched allowlist: {member} ({bad})")
    return sorted(pairs, key=lambda item: item[0])


def build_zip(pairs: list[tuple[str, str]]) -> tuple[bytes, str]:
    sums_lines: list[str] = []
    entries: list[tuple[str, bytes]] = []
    for member, src_rel in pairs:
        raw = (ROOT / src_rel).read_bytes()
        if not member.endswith(".pdf"):
            hits = sorted(set(FORBIDDEN_CONTENT_RE.findall(raw.decode("utf-8", errors="ignore"))))
            if hits:
                raise ValueError(f"Operational or identifying content detected in {member}: {hits}")
        sums_lines.append(f"{digest(raw)}  {member}")
        entries.append((member, raw))
    sums_bytes = ("\n".join(sums_lines) + "\n").encode("utf-8")
    entries.append(("SHA256SUMS", sums_bytes))

    with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tf:
        tmp_zip = Path(tf.name)
    try:
        with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            for member, raw in entries:
                zi = zipfile.ZipInfo(filename=member, date_time=ZIP_DATE_TIME)
                zi.compress_type = zipfile.ZIP_DEFLATED
                zi.external_attr = 0o644 << 16
                zf.writestr(zi, raw)
        zip_bytes = tmp_zip.read_bytes()
    finally:
        if tmp_zip.exists():
            tmp_zip.unlink()
    return zip_bytes, digest(zip_bytes)


def verify_extracted_standalone(zip_path: Path, python_exe: str | None = None) -> None:
    """Extract into an empty temp directory with isolated env and run all three public checks."""
    exe = python_exe or sys.executable
    with tempfile.TemporaryDirectory(prefix="esc_v53_standalone_") as td, tempfile.TemporaryDirectory(prefix="esc_v53_empty_appdata_") as empty_appdata:
        root = Path(td)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(root)

        # 1. Verify SHA256SUMS byte-for-byte and re-scan every non-PDF text member
        sums_lines = (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
        listed = set()
        for line in sums_lines:
            expected, member = line.split("  ", 1)
            listed.add(member)
            raw = (root / member).read_bytes()
            if digest(raw) != expected:
                raise ValueError(f"Extracted SHA256SUMS mismatch for {member}")
            if not member.endswith(".pdf"):
                hits = sorted(set(FORBIDDEN_CONTENT_RE.findall(raw.decode("utf-8", errors="ignore"))))
                if hits:
                    raise ValueError(f"Extracted privacy scan failed for {member}: {hits}")
        actual_files = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and p.name != "SHA256SUMS"}
        if actual_files != listed:
            raise ValueError(f"Extracted file set mismatch: {actual_files ^ listed}")

        # 2. Run all three standalone read-only verifiers with user-site/PYTHONPATH/cache disabled
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONNOUSERSITE"] = "1"
        env.pop("PYTHONPATH", None)
        env["LOCALAPPDATA"] = empty_appdata

        for script in (
            "scripts/verify_v5_3_paper.py",
            "scripts/verify_v5_3_stage0_public.py",
            "scripts/verify_v5_3_cpu_pool_public.py",
        ):
            proc = subprocess.run(
                [exe, str(root / script)],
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
    parser.add_argument("--write", action="store_true", help="Write ZIP and SHA-256 checksum sidecar")
    parser.add_argument("--python", default=None, help="Optional isolated Python interpreter for extraction check")
    args = parser.parse_args()

    pairs = collect_allowlist()
    zip_bytes, zip_sha = build_zip(pairs)
    if args.write:
        ZIP_PATH.write_bytes(zip_bytes)
        ZIP_SHA_PATH.write_bytes(f"{zip_sha}  {ZIP_PATH.name}\n".encode("utf-8"))
    if not ZIP_PATH.exists() or not ZIP_SHA_PATH.exists():
        raise FileNotFoundError("Run with --write first to create the v5.3 ZIP and checksum sidecar")
    if ZIP_PATH.read_bytes() != zip_bytes:
        raise ValueError("Existing v5.3 ZIP differs from deterministic rebuild")
    sidecar_sha = ZIP_SHA_PATH.read_text(encoding="utf-8").strip().split()[0]
    if sidecar_sha != zip_sha:
        raise ValueError("ZIP .sha256 checksum sidecar mismatch")

    verify_extracted_standalone(ZIP_PATH, python_exe=args.python)
    print(f"V5.3 STANDALONE ZIP OK | files={len(pairs)} + SHA256SUMS | bytes={len(zip_bytes)} | sha256={zip_sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
