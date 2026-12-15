"""Unit tests covering every P0/P1 acceptance criterion in docs/p2-stage1-prelaunch-audit.md.

Tests run at 0 GPU without touching CUDA or any real lock/GPU device.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import run_p2_stage1 as s1  # noqa: E402
from src.p2_nfsp import nfsp_train_seed  # noqa: E402
from src.p2_stage1_engine import apply_legal_smoothing, compile_tree  # noqa: E402
from src.p2_stage1_eval import (  # noqa: E402
    build_fast_tree_dp,
    exact_binary_flat_mc_row,
    flat_mc_policy_from_pmfs,
    paired_seed_bootstrap_gate,
    verify_stage1_receipt_math,
)
from src.p2_stage1_train import (  # noqa: E402
    VisibleHandRecord,
    build_history_index,
    exact_table_marginal_nll,
    hash_visible_hands,
    sample_visible_hands,
)


class _FakeClock:
    def __init__(self, start: float = 1000.0):
        self.t = float(start)

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += float(dt)


class _FakeWorker:
    def __init__(
        self,
        *,
        clock: _FakeClock,
        polls_before_exit: int = 1,
        returncode: int = 0,
        step_dt: float = 1.0,
        on_finish=None,
        hang_forever: bool = False,
        ignore_sigterm: bool = False,
    ):
        self.pid = -1  # negative forces proc.terminate()/proc.kill() path in unit tests
        self.clock = clock
        self.polls = 0
        self.polls_before_exit = polls_before_exit
        self._rc = returncode
        self.returncode: int | None = None
        self.step_dt = step_dt
        self.on_finish = on_finish
        self.hang_forever = hang_forever
        self.ignore_sigterm = ignore_sigterm
        self.terminated = False
        self.killed = False

    def poll(self):
        if self.returncode is not None:
            return self.returncode
        self.polls += 1
        self.clock.advance(self.step_dt)
        if not self.hang_forever and self.polls >= self.polls_before_exit:
            self.returncode = self._rc
            if self.on_finish is not None:
                self.on_finish()
        return self.returncode

    def terminate(self):
        self.terminated = True
        if not self.ignore_sigterm:
            self.returncode = -15

    def kill(self):
        self.killed = True
        self.returncode = -9

    def wait(self, timeout=None):
        if self.returncode is None:
            raise subprocess.TimeoutExpired(cmd="fake", timeout=timeout or 1.0)
        return self.returncode


def _a40_gpu(uuid: str = "GPU-a40-1111", free_mib: int = 24576, name: str = "NVIDIA A40") -> dict:
    return {
        "index": 0,
        "uuid": uuid,
        "name": name,
        "memory_used_mib": 46068 - free_mib,
        "memory_free_mib": free_mib,
        "memory_total_mib": 46068,
        "utilization_gpu": 0,
    }


class P2Stage1SupervisorTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.td = Path(self._tmp.name)
        self.lock_path = self.td / "a40.lock"
        self.ledger_path = self.td / "ledger.json"
        self.prov = {"git_head": "test", "source_sha256": {}, "env": {"python": "test"}}

    def tearDown(self):
        self._tmp.cleanup()

    def _run(self, out_name: str, query_fn, *, flock_fn=None, popen_fn=None, clock=None, target_uuid=None):
        clk = clock or _FakeClock()
        flock_ops: list[int] = []

        def _rec_flock(fd: int, op: int):
            flock_ops.append(op)
            if flock_fn is not None:
                flock_fn(fd, op)

        launched: list[dict] = []

        def _rec_popen(cmd, **kwargs):
            launched.append({"cmd": cmd, "env": kwargs.get("env", {})})
            if popen_fn is not None:
                return popen_fn(cmd, **kwargs)
            return _FakeWorker(clock=clk, returncode=0)

        rec = s1.run_supervised_gpu_stage1(
            out_path=self.td / out_name,
            worker_cmd_builder=lambda u, wo, po: ["fake_worker", u, str(wo), str(po)],
            lock_path=self.lock_path,
            ledger_path=self.ledger_path,
            target_uuid=target_uuid,
            cleanup_margin_s=10.0,
            kill_grace_s=1.0,
            query_fn=query_fn,
            clock_fn=clk,
            sleep_fn=lambda dt: clk.advance(dt),
            flock_fn=_rec_flock,
            lock_flags=(1, 2),
            popen_fn=_rec_popen,
            provenance=self.prov,
        )
        return rec, flock_ops, launched

    def test_below_vram_threshold_pre_and_in_lock(self):
        # 24,575 MiB pre-lock -> HOLD without lock or worker
        rec, ops, launched = self._run("r_pre.json", lambda _t: [_a40_gpu(free_mib=24575)])
        self.assertEqual(rec["mode"], "hold_pre_lock")
        self.assertEqual(ops, [])
        self.assertEqual(launched, [])
        self.assertTrue((self.td / "r_pre.json").exists())

        # 24,576 pre-lock, drops to 24,575 inside lock -> HOLD inside lock, lock released, no worker
        calls = iter([[_a40_gpu(free_mib=24576)], [_a40_gpu(free_mib=24575)]])
        rec2, ops2, launched2 = self._run("r_in.json", lambda _t: next(calls))
        self.assertEqual(rec2["mode"], "hold_in_lock")
        self.assertEqual(ops2, [1, 2])
        self.assertEqual(launched2, [])

    def test_exact_24576_mib_binds_uuid_and_records_budget(self):
        clk = _FakeClock()

        def _launch(cmd, **kwargs):
            self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], "GPU-a40-1111")
            wo = Path(cmd[2])
            return _FakeWorker(
                clock=clk,
                polls_before_exit=2,
                step_dt=5.0,
                returncode=0,
                on_finish=lambda: wo.write_text(
                    json.dumps({"status": "DEVELOPMENT_ONLY", "stage": "P2_STAGE1_PILOT", "mode": "a40_formal_passed", "gpu_used": True, "stage1_formal_passed": True, "effect_gate_status": "evaluated"}),
                    encoding="utf-8",
                ),
            )

        rec, ops, launched = self._run("r_ok.json", lambda _t: [_a40_gpu(free_mib=24576)], popen_fn=_launch, clock=clk)
        self.assertEqual(rec["mode"], "a40_formal_passed")
        self.assertEqual(ops, [1, 2])
        self.assertEqual(len(launched), 1)
        self.assertGreater(rec["budget"]["lock_elapsed_seconds"], 0.0)
        self.assertTrue((self.td / "r_ok.json.sha256").exists())

    def test_lock_busy_uuid_swap_wrong_model_and_query_hang(self):
        # Lock busy
        def _busy(_fd, op):
            if op == 1:
                raise BlockingIOError("busy")

        rec, _ops, launched = self._run("r_busy.json", lambda _t: [_a40_gpu()], flock_fn=_busy)
        self.assertEqual(rec["mode"], "hold_lock_busy")
        self.assertEqual(launched, [])

        # Wrong GPU model (RTX 4090 with 40 GiB free)
        rec_m, ops_m, launched_m = self._run("r_model.json", lambda _t: [_a40_gpu(free_mib=40000, name="NVIDIA GeForce RTX 4090")])
        self.assertEqual(rec_m["mode"], "hold_pre_lock")
        self.assertIn("wrong_gpu_model", rec_m["hold_or_failure_reason"])
        self.assertEqual(ops_m, [])
        self.assertEqual(launched_m, [])

        # Ambiguous 2 A40s without target_uuid
        rec_a, _, _ = self._run("r_amb.json", lambda _t: [_a40_gpu("GPU-a40-1"), _a40_gpu("GPU-a40-2")])
        self.assertEqual(rec_a["mode"], "hold_pre_lock")
        self.assertIn("ambiguous_multiple_a40", rec_a["hold_or_failure_reason"])

        # UUID changed inside lock
        calls = iter([[_a40_gpu("GPU-a40-1111")], [_a40_gpu("GPU-a40-9999")]])
        rec_sw, ops_sw, launched_sw = self._run("r_swap.json", lambda _t: next(calls))
        self.assertEqual(rec_sw["mode"], "hold_in_lock")
        self.assertEqual(ops_sw, [1, 2])
        self.assertEqual(launched_sw, [])

        # In-lock nvidia-smi hangs/times out
        seq = [0]

        def _hang_second(_t):
            seq[0] += 1
            if seq[0] == 1:
                return [_a40_gpu()]
            raise subprocess.TimeoutExpired(cmd="nvidia-smi", timeout=_t)

        rec_h, ops_h, launched_h = self._run("r_hang.json", _hang_second)
        self.assertEqual(rec_h["mode"], "hold_in_lock")
        self.assertIn("TimeoutExpired", rec_h["hold_or_failure_reason"])
        self.assertEqual(ops_h, [1, 2])
        self.assertEqual(launched_h, [])

    def test_timeout_kill_reap_exception_exit_and_second_launch_budget_cap(self):
        # Pre-seed ledger with only 25 s remaining in Stage 1 (margin=10 s -> 15 s worker budget)
        self.ledger_path.write_text(
            json.dumps({"stage1_used_seconds": s1.STAGE1_BUDGET_CAP_S - 25.0, "stage2_used_seconds": 0.0, "attempts": []}),
            encoding="utf-8",
        )
        clk = _FakeClock()
        created_workers: list[_FakeWorker] = []

        def _hanging_worker(cmd, **kwargs):
            Path(cmd[3]).write_text(json.dumps({"completed": ["b0"], "pending": ["b1"]}), encoding="utf-8")
            w = _FakeWorker(clock=clk, step_dt=6.0, hang_forever=True, ignore_sigterm=True)
            created_workers.append(w)
            return w

        rec_to, ops_to, _ = self._run("r_timeout.json", lambda _t: [_a40_gpu()], popen_fn=_hanging_worker, clock=clk)
        self.assertEqual(rec_to["mode"], "stopped_budget_timeout")
        self.assertEqual(ops_to, [1, 2])
        self.assertTrue(created_workers[0].terminated and created_workers[0].killed)
        self.assertEqual(rec_to["progress"]["pending"], ["b1"])

        # Second launch now has <= 10 s remaining -> immediately budget_exhausted without locking or CUDA
        rec_2nd, ops_2nd, launched_2nd = self._run("r_second.json", lambda _t: [_a40_gpu()])
        self.assertEqual(rec_2nd["mode"], "budget_exhausted")
        self.assertEqual(ops_2nd, [])
        self.assertEqual(launched_2nd, [])

        # Worker non-zero exception exit on fresh ledger
        self.ledger_path.unlink()
        clk2 = _FakeClock()
        rec_err, ops_err, _ = self._run(
            "r_crash.json",
            lambda _t: [_a40_gpu()],
            popen_fn=lambda cmd, **kw: _FakeWorker(clock=clk2, returncode=1, step_dt=2.0),
            clock=clk2,
        )
        self.assertEqual(rec_err["mode"], "failed_worker_exit")
        self.assertEqual(ops_err, [1, 2])
        self.assertFalse(rec_err["stage1_formal_passed"])


class P2Stage1AuditContractTests(unittest.TestCase):
    def test_formal_config_lock_rejects_diagnostic_overrides(self):
        parser = s1.build_arg_parser()
        good = parser.parse_args(["--out", "dummy.json"])
        s1.validate_formal_stage1_args(good)

        bad_cases = [
            ["--out", "dummy.json", "--capacities", "S", "M", "L"],
            ["--out", "dummy.json", "--capacities", "S", "S"],
            ["--out", "dummy.json", "--batches", "2"],
            ["--out", "dummy.json", "--train-hands", "64"],
            ["--out", "dummy.json", "--nfsp-episodes", "256"],
            ["--out", "dummy.json", "--bench-batch-size", "256"],
            ["--out", "dummy.json", "--bootstrap-reps", "200"],
        ]
        for argv in bad_cases:
            with self.assertRaises(ValueError, msg=f"Failed to reject {argv}"):
                s1.validate_formal_stage1_args(parser.parse_args(argv))

    def test_visible_record_has_no_hidden_truth_and_paired_visibility(self):
        self.assertNotIn("true_opp_priv", VisibleHandRecord.__dataclass_fields__)
        ctree = compile_tree("liars_dice_1x6")
        hindex = build_history_index(ctree)
        unif = apply_legal_smoothing(ctree, ctree.legal_masks.astype(np.float64), smooth=0.0)
        rng = np.random.default_rng(7)
        opp = apply_legal_smoothing(ctree, rng.random((len(ctree.info_keys), ctree.num_actions)), smooth=0.05)

        rev = sample_visible_hands(ctree, hindex, unif, opp, num_hands=16, seed=55, masked=False)
        msk = sample_visible_hands(ctree, hindex, unif, opp, num_hands=16, seed=55, masked=True)
        for r_rev, r_msk in zip(rev, msk):
            self.assertFalse(hasattr(r_rev, "true_opp_priv"))
            self.assertFalse(hasattr(r_msk, "true_opp_priv"))
            self.assertEqual((r_rev.obs_seat, r_rev.own_priv, r_rev.board_card), (r_msk.obs_seat, r_msk.own_priv, r_msk.board_card))
            self.assertEqual(len(r_rev.compat_types), 1)
            self.assertEqual(len(r_msk.compat_types), 6)
            # Revealed branch must appear verbatim among masked compatible branches
            idx = r_msk.compat_types.index(r_rev.compat_types[0])
            self.assertEqual(r_rev.compat_steps[0], r_msk.compat_steps[idx])

        nll_tbl = exact_table_marginal_nll(ctree, opp, rev)
        self.assertTrue(np.isfinite(nll_tbl) and nll_tbl > 0.0)
        self.assertNotEqual(hash_visible_hands(rev), hash_visible_hands(msk))

    def test_nfsp_domain_seed_differs_across_games(self):
        self.assertNotEqual(
            nfsp_train_seed("dev", "univ_6r2s", 31001),
            nfsp_train_seed("dev", "liars_dice_1x6", 31001),
        )

    def test_large_n_lgamma_flat_mc_and_pmf_nan_rejection(self):
        # Verify lgamma handles n=128 and n=512 without TypeError
        for n in (128, 512):
            probs = exact_binary_flat_mc_row(np.array([0.45, 0.50, 0.55]), n_per_action=n)
            self.assertAlmostEqual(float(probs.sum()), 1.0, places=12)
            self.assertGreater(probs[2], probs[1])
            self.assertGreater(probs[1], probs[0])

        # Verify silent NaN / unnormalized PMFs are rejected immediately
        ctree = compile_tree("liars_dice_1x6")
        dp = build_fast_tree_dp(ctree)
        bad_pmf = np.zeros((len(ctree.info_keys), ctree.num_actions, 2), dtype=np.float64)
        bad_pmf[ctree.legal_masks, 0] = 0.5
        bad_pmf[ctree.legal_masks, 1] = 0.5
        bad_pmf[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            flat_mc_policy_from_pmfs(dp, bad_pmf, total_budget=64, seed=1, repeats=4)

        # Verify unrounded bootstrap boundary: H = delta - 1e-10 must be rejected and NOT rounded to delta
        delta = 0.005
        synth = {
            "31001": [{"H": delta - 1e-10, "I": 0.0, "dV11": 0.0} for _ in range(16)],
            "31002": [{"H": delta - 1e-10, "I": 0.0, "dV11": 0.0} for _ in range(16)],
        }
        gate = paired_seed_bootstrap_gate(synth, delta_threshold=delta, replicates=1000, bootstrap_seed=31099)
        self.assertFalse(gate["H"]["passes"])
        self.assertFalse(gate["passes_effect_gate"])
        self.assertLess(gate["H"]["mean"], delta)

        # Verify receipt math checker rejects missing middle budget (256)
        bad_rec = {
            "config": {"budgets": [64, 256, 1024], "pilot_seeds": [31001], "batches_per_seed": 1, "bootstrap_reps": 100, "bootstrap_seed": 31099},
            "results": {
                "univ_6r2s:S": {
                    "game": "univ_6r2s",
                    "per_seed": {
                        "31001": [{
                            "rep": 0,
                            "R": {c: {"64": 0.1, "1024": 0.05} for c in ("00", "10", "01", "11")},
                            "V": {c: {"64": 0.0, "1024": 0.0} for c in ("00", "10", "01", "11")},
                            "H": 0.0, "I": 0.0, "dV11": 0.0,
                        }]
                    },
                    "gate": gate,
                }
            },
        }
        with self.assertRaises(ValueError):
            verify_stage1_receipt_math(bad_rec)


if __name__ == "__main__":
    unittest.main()
