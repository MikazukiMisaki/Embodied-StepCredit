"""Opt-in full-size integration check with synthetic tables and temporary output.

Run with `python tests/rehearse_panel_fixture.py`. All held-out solver calls are
replaced with deterministic synthetic distributions before the manifest is built.
Only a pass/fail message survives the temporary directory.
"""

import hashlib
import io
import json
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prepare_leduc_manifest as custodian
import verify_leduc_study as verifier


runner = custodian.runner


class FixtureSolver:
    def __init__(self, fixture_id, legal):
        self.fixture_id = fixture_id
        self.legal = legal

    def run_iteration(self):
        pass

    def average_policy(self):
        return self

    def action_probabilities(self, info):
        actions = self.legal[info]
        p = (self.fixture_id + 2) / 10
        return {a: p if a == actions[0] else (1 - p) / (len(actions) - 1) for a in actions}


def exercise(root):
    protocol = root / "PREREG.md"
    protocol.write_text("SYNTHETIC TEST ONLY\n**Registration status FROZEN**\n", encoding="utf-8")
    _, legal = runner.structure()
    declarations = {}
    for idx, name in enumerate(("blind_a", "blind_b")):
        table = {k: [float(i == idx) for i in range(len(actions))] for k, actions in legal.items()}
        path = root / f"{name}.json"
        runner.write_json(path, table)
        declarations[name] = {
            "author_id": f"test-only-{idx}", "license": "fixture", "independent": True,
            "submitted_utc": "2026-12-13T00:00:00Z", "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    runner.write_json(root / "declarations.json", declarations)
    public_solver = runner.pyspiel.ExternalSamplingMCCFRSolver
    fixture_names = runner.FAMILIES["mccfr"]
    calls = []

    def only_public_or_fixture(game, seed):
        if seed in (1, 101, 102, 103, 104, 105):
            return public_solver(game, seed)
        fixture_id = fixture_names.index(f"mccfr_{seed}")
        calls.append(fixture_id)
        return FixtureSolver(fixture_id, legal)

    attempt = root / "test-output"
    with (patch.object(runner, "PROTOCOL", protocol), patch.object(runner, "ATTEMPT", attempt),
          patch.object(runner.pyspiel, "ExternalSamplingMCCFRSolver", only_public_or_fixture)):
        manifest = root / "manifest.json"
        runner.write_json(manifest, custodian.prepare(root))
        sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
        with patch.object(sys, "argv", ["fixture", "independent", str(manifest), "--sha256", sha]):
            runner.main()
        if calls != list(range(5)) * 2:
            raise RuntimeError("Missing synthetic solver substitution")
        with redirect_stdout(io.StringIO()):
            result = verifier.verify(attempt)
        if result["manifest_sha256"] != sha:
            raise RuntimeError("Manifest commitment mismatch")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        exercise(Path(folder))
    print("Synthetic panel integration passed. Temporary study artifacts removed.")
