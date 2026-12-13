"""Build and verify a development paper archive from an explicit list of public inputs."""

import argparse
import hashlib
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from verify_mechanism import DIGESTS, ROOT


def files():
    yield from ("PREREG.md", "requirements-paper.txt", "paper/README.md", "paper/manuscript.pdf",
                "paper/manuscript.typ", "paper/related-work.md", "paper/requirements-win-py313.lock",
                "paper/blind-author-kit.zip", "docs/paper-roadmap.md", "docs/blind-policy-brief.md",
                "docs/leduc_legal_actions.json", "docs/rollout-study.md", "docs/research-assessment-2026-12-13.md",
                "docs/search-extension-design.md", "docs/round-allocation-design.md", "src/leduc_search.cpp",
                "docs/continuation-transfer-design.md", "docs/continuation-cells-design.md", "docs/dice-continuation-design.md")
    for name in ("leduc_cpu_gate", "leduc_calibration_pilot", "leduc_flat_mc_audit", "leduc_leaf_check",
                 "leduc_history_precision", "leduc_study", "leduc_sealed_confirmatory", "leduc_closed_loop",
                 "leduc_local_effects", "leduc_ucb_sensitivity", "leduc_likelihood_audit", "leduc_budget_audit",
                 "leduc_mixture_audit", "leduc_value_selector", "leduc_switch_pilot", "leduc_budget_selector",
                 "leduc_budget_comparison", "leduc_tree_pilot", "dice_transfer_pilot", "leduc_search_extension",
                 "leduc_round_budgets", "leduc_round_allocation", "leduc_replanning", "leduc_continuation_transfer",
                 "leduc_continuation_cells", "dice_continuation", "leduc_continuation_seeds"):
        yield f"src/{name}.py"
    for name in ("prepare_leduc_manifest", "verify_leduc_study", "verify_mechanism", "package_leduc_paper",
                 "verify_search_tables", "verify_replanning"):
        yield f"scripts/{name}.py"
    for name in ("test_leduc_audit", "test_leduc_budget", "test_leduc_manifest", "test_leduc_study",
                 "test_ucb_sensitivity", "test_replanning", "rehearse_panel_fixture"):
        yield f"tests/{name}.py"
    for name in (*DIGESTS, "cpu_gate", "history_precision", "ucb_sensitivity", "local_effects",
                 "calibration_pilot", "flat_mc_audit", "n96_audit"):
        yield f"results/{name}_2026-12-13.json"
    for name in ("started", "receipt", "completed"):
        yield f"results/rehearsal_v1_2026-12-13/{name}.json"


def package(target, temp_dir):
    checksums = []
    with tempfile.TemporaryDirectory(dir=temp_dir) as work:
        staging = Path(work) / "paper.zip"
        with zipfile.ZipFile(staging, "x") as archive:
            for name in sorted(files()):
                raw = (ROOT / name).read_bytes()
                if Path(name).suffix not in (".pdf", ".zip"):
                    raw = raw.replace(b"\r\n", b"\n")
                checksums.append(f"{hashlib.sha256(raw).hexdigest()}  {name}\n")
                archive.writestr(zipfile.ZipInfo(name), raw, compress_type=zipfile.ZIP_DEFLATED)
            archive.writestr(zipfile.ZipInfo("SHA256SUMS"), "".join(checksums))
        extracted = Path(work) / "replay"
        with zipfile.ZipFile(staging) as archive:
            archive.extractall(extracted)
        for line in (extracted / "SHA256SUMS").read_text().splitlines():
            digest, name = line.split("  ")
            if hashlib.sha256((extracted / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Archive mismatch for {name}")
        for args in (("scripts/verify_leduc_study.py", "--check-sources"), ("scripts/verify_mechanism.py",),
                     ("scripts/verify_search_tables.py",), ("scripts/verify_replanning.py",),
                     ("-m", "unittest", "discover", "-s", "tests")):
            subprocess.run([sys.executable, *args], cwd=extracted, check=True)
        raw = staging.read_bytes()
        with target.open("xb") as out:
            out.write(raw)
        print(f"{len(checksums)} files, SHA-256 {hashlib.sha256(raw).hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("--temp-dir", type=Path)
    options = parser.parse_args()
    package(options.target, options.temp_dir)
