import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prepare_leduc_manifest as custodian


class CommitmentTests(unittest.TestCase):
    def test_fixture_roundtrip_and_changed_bytes(self):
        legal = {"key": (0, 1)}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            declarations = {}
            for i, name in enumerate(("blind_a", "blind_b")):
                data = json.dumps({"key": [i, 1-i]}).encode()
                (root / f"{name}.json").write_bytes(data)
                declarations[name] = {
                    "author_id": f"Fixture {i}", "independent": True, "license": "test",
                    "submitted_utc": "2026-12-13T00:00:00Z", "sha256": hashlib.sha256(data).hexdigest(),
                }
            manifest = custodian.commitments(root, declarations, legal)
            with patch.dict(custodian.runner.FAMILIES, {"mccfr": []}):
                policies = custodian.runner.load_panel(None, legal, root, manifest, set())
                self.assertNotEqual(policies["blind_a"].sha256(), policies["blind_b"].sha256())
                with self.assertRaisesRegex(ValueError, "Development policy"):
                    custodian.runner.load_panel(None, legal, root, manifest, {policies["blind_b"].sha256()})
            (root / "blind_b.json").write_bytes(data + b"\n")
            with self.assertRaisesRegex(ValueError, "Digest mismatch"):
                custodian.commitments(root, declarations, legal)
            declarations["blind_b"]["author_id"] = " fixture 0 "
            with self.assertRaisesRegex(ValueError, "Distinct author"):
                custodian.commitments(root, declarations, legal)

    def test_draft_does_not_read_submissions(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "draft.md"
            path.write_text("**Registration status DRAFT**", encoding="utf-8")
            with patch.object(custodian.runner, "PROTOCOL", path), self.assertRaisesRegex(ValueError, "frozen"):
                custodian.prepare(path.parent / "absent")
