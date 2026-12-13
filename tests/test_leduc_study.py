import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import leduc_closed_loop as loop
import leduc_cpu_gate as gate
import leduc_leaf_check as leaf
import leduc_sealed_confirmatory as runner
import leduc_study as study


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.game, cls.legal = runner.structure()
        cls.ref = gate.make_biased_policy("call", gate.ACTION_CALL, cls.legal)
        cls.other = gate.make_handcrafted_policy(cls.legal)

    def test_visible_and_hidden_distributions_by_terminal_projection(self):
        result = leaf.verify(self.game, self.ref, self.other)
        self.assertEqual(result["visible_records"], 1584)
        self.assertLess(max(result["max_abs_error"].values()), 1e-11)

    def test_paired_seats_and_order_invariance(self):
        tables = {24: self.ref.table, 96: self.other.table, 384: self.ref.table}
        def play(order):
            return loop.paired_batch(self.game, self.ref, self.other, order, ("dev", 11), 24)
        batch = play(tables)
        self.assertEqual(batch, play(dict(reversed(tables.items()))))
        for row in batch.values():
            self.assertEqual((row["attempted"], row["completed"]), (48, 48))
        self.assertEqual(batch[0]["chips"], batch[24]["chips"])
        self.assertEqual(batch[24]["chips"], batch[384]["chips"])
        self.assertAlmostEqual(loop.exact_closed_loop(self.game, self.ref.table, self.ref), 0.0)

    def test_cap_falls_back_to_reference_without_spending(self):
        args = ((0, 1, 1), 0, [0.8] * 4, [0.4] * 4)
        baseline = loop.play_hand(self.game, self.ref, self.other, self.ref.table, 0, *args, cap=0)
        chips, used, count = loop.play_hand(self.game, self.ref, self.other, {}, 96, *args, cap=95)
        self.assertEqual((chips, used), baseline[:2])
        self.assertGreater(count, 0)

    def test_family_weights_and_leave_one_out(self):
        def row(h):
            return {"scores": {"H": h}, "map_by_batch": ["x"] * 8,
                    "cells_by_model": {"x": {"H": h}, "y": {"H": h + 1}}}
        result = study.aggregate({"a": row(1), "b": row(3), "c": row(-2)},
                                 {"first": ["a", "b"], "second": ["c"]})
        self.assertEqual(result["estimate"]["H"], 0)
        self.assertEqual(result["leave_one_family_out"]["first"]["H"], -2)
        self.assertGreater(result["H_hoeffding_95"][1], 0)

    def test_blind_table_validity_and_smoothing(self):
        legal = {"example": (1, 2)}
        policy = runner.blind_policy("fixture", {"example": [1, 0]}, legal)
        self.assertAlmostEqual(policy.table["example"][2], 0.025)
        for invalid in ({}, {"example": [1]}, {"example": [True, False]},
                        {"example": [float("nan"), 0]}, {"example": [-0.1, 1.1]}):
            with self.assertRaises(ValueError):
                runner.blind_policy("fixture", invalid, legal)

    def test_frozen_input_digest_and_duplicate_keys(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fixture.json"
            path.write_bytes(b'{"a":1,"a":2}')
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                runner.read_bound(path, hashlib.sha256(path.read_bytes()).hexdigest())
            with self.assertRaisesRegex(ValueError, "Digest mismatch"):
                runner.read_bound(path, "0" * 64)
            with patch.object(runner, "PROTOCOL", path), self.assertRaises(ValueError):
                runner.require_frozen()

    def test_failed_and_completed_attempts_cannot_be_replaced(self):
        with tempfile.TemporaryDirectory() as folder:
            failed = Path(folder) / "failed"
            with self.assertRaises(ZeroDivisionError):
                runner.run_attempt(failed, "fixture", None, lambda _: 1 / 0)
            self.assertTrue((failed / "failed.json").is_file())
            done = Path(folder) / "done"
            runner.run_attempt(done, "fixture", None, lambda _: {"result": 42})
            committed = json.loads((done / "completed.json").read_bytes())
            self.assertEqual(committed["receipt_sha256_lf"], runner.flat.sha256_lf(done / "receipt.json"))
            for path in (failed, done):
                with self.assertRaises(FileExistsError):
                    runner.run_attempt(path, "fixture", None, lambda _: self.fail("Re-entered run"))
