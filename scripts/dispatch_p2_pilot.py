"""One-shot sdxsrv03 dispatch of the reviewed 724dd77 Stage 1 matrix.

Start the CPU dispatcher with CUDA_VISIBLE_DEVICES="". Only a supervised
worker can see the approved UUID. A HOLD can be retried before worker start.
Every other outcome, including an unsuccessful gate, ends the dispatch.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import run_p2_stage1 as pilot

REVISION = "724dd7742c91155749587b6b920466cc6ff1005c"
MANIFEST = "8b73139d195b87c9a8e293c0eaa7262c02a7730975099f90e7e10df3fce19a71"
POOL = "results/p2_dev_cpu_opponents_2026-12-15.json"
OUT = ROOT / "results/p2_stage1_formal_724dd77.json"
STATE = OUT.with_suffix(".dispatch.json")
LEDGER = pilot.DEFAULT_LEDGER_PATH
ARTIFACTS = Path("/tmp/p2-stage1-724dd77")


def check_files() -> None:
    files = (*pilot.TRACKED_SOURCES, "src/p2_opponents.py", "src/p2_stage0_preflight.py", POOL)
    hashes = {name: pilot.sha256_lf(ROOT / name) for name in files}
    if sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest() != MANIFEST:
        raise RuntimeError("Stage 1 inputs have drifted from the reviewed revision")
    if shutil.disk_usage(ROOT).free < 10 * 2**30:
        raise RuntimeError("Less than 10 GiB of home space available")
    for game in json.loads((ROOT / POOL).read_bytes())["games"].values():
        if sha256((ROOT / "cache" / game["cache"]).read_bytes()).hexdigest() != game["cache_sha256"]:
            raise RuntimeError("Changed CFR+ cache")


def check_attempts() -> None:
    ledger = pilot.load_budget_ledger(LEDGER)
    if any(a["stage"] == "stage1" and a["outcome"] != "hold_in_lock" for a in ledger["attempts"]):
        raise RuntimeError("Prior Stage 1 attempt found, refusing duplicate dispatch")
    if pilot.remaining_stage1_budget(ledger) <= pilot.CLEANUP_MARGIN_S:
        raise RuntimeError("No remaining Stage 1 budget")


def status(mode: str, **fields) -> None:
    pilot.atomic_write_json(STATE, dict(mode=mode, utc=pilot.utc_now(), pid=os.getpid(),
                                      revision=REVISION, manifest=MANIFEST, **fields), write_sidecar=False)


def worker_command(uuid: str, worker_out: Path, progress: Path) -> list[str]:
    args = ["--out", str(worker_out), "--progress-out", str(progress), "--gpu-uuid", uuid,
            "--artifact-dir", str(ARTIFACTS), "--internal-worker"]
    parsed = pilot.build_arg_parser().parse_args(args)
    pilot.validate_formal_stage1_args(parsed)
    if parsed.masked or parsed.cpu_smoke or parsed.allow_synthetic_ref:
        raise ValueError("Expected the primary revealed matrix")
    return [sys.executable, "-Bu", str(Path(pilot.__file__).resolve()), *args]


def supervised_attempt(uuid: str) -> dict:
    """Keep the same flock through ledger publication, including an exec failure."""
    import fcntl

    held = None
    proc = None
    started = None
    prior_attempts = 0

    def flock(fd, operation):
        nonlocal held, started, prior_attempts
        if operation == fcntl.LOCK_UN:
            # The supervisor closes its descriptor before writing the ledger.
            # The duplicate retains the same open file description until finally.
            return
        fcntl.flock(fd, operation)
        started = time.monotonic()
        held = os.dup(fd)
        prior_attempts = len(pilot.load_budget_ledger(LEDGER)["attempts"])
        check_attempts()

    def launch(command, **kwargs):
        nonlocal proc
        status("starting", uuid=uuid, receipt=str(OUT))
        proc = subprocess.Popen(command, start_new_session=True, **kwargs)
        status("running", uuid=uuid, worker_pid=proc.pid, receipt=str(OUT))
        return proc

    try:
        rec = pilot.run_supervised_gpu_stage1(
            out_path=OUT, worker_cmd_builder=worker_command, ledger_path=LEDGER,
            target_uuid=uuid, flock_fn=flock, popen_fn=launch,
        )
        if held is not None:
            # Charge through publication of the supervisor's ledger and receipt.
            ledger = pilot.load_budget_ledger(LEDGER)
            budget = rec["budget"]
            elapsed = time.monotonic() - started
            ledger["attempts"][-1]["lock_elapsed_seconds"] = elapsed
            ledger["stage1_used_seconds"] = budget["stage1_used_before_s"] + elapsed
            ledger["total_used_seconds"] = ledger["stage1_used_seconds"] + ledger["stage2_used_seconds"]
            pilot.atomic_write_json(LEDGER, ledger, write_sidecar=False)
            budget.update(lock_elapsed_seconds=elapsed, stage1_used_after_s=ledger["stage1_used_seconds"],
                          total_used_after_s=ledger["total_used_seconds"],
                          remaining_after_s=pilot.remaining_stage1_budget(ledger))
    except BaseException as exc:
        if proc is not None and proc.poll() is None:
            pilot._terminate_process_group(proc)
        if held is not None:
            ledger = pilot.load_budget_ledger(LEDGER)
            if len(ledger["attempts"]) == prior_attempts:
                pilot.record_budget_attempt(LEDGER, ledger, time.monotonic() - started,
                                            "failed_supervisor", OUT, uuid)
            pilot.atomic_write_json(OUT, dict(stage="P2_STAGE1_PILOT", status="DEVELOPMENT_ONLY",
                                             mode="failed_supervisor", stage1_formal_passed=False,
                                             gpu_used=proc is not None, budget=ledger, git_head=REVISION,
                                             hold_or_failure_reason=repr(exc)))
        raise
    finally:
        if held is not None:
            os.close(held)
    rec["dispatch_revision"] = REVISION
    rec["dispatch_manifest_sha256"] = MANIFEST
    rec["dispatcher_sha256"] = pilot.sha256_lf(Path(__file__))
    pilot.atomic_write_json(OUT, rec)
    return rec


def verify_result(rec: dict) -> None:
    """Check configuration coverage and all cell differences beyond the built-in verifier."""
    if rec.get("effect_gate_status") != "evaluated":
        return
    results = rec["results"]
    keys = {f"{g}:{c}" for g in pilot.GAMES for c in pilot.FORMAL_CAPACITIES}
    if set(results) != keys or rec["config"]["masked"] or not rec["formal_gate_eligible"]:
        raise ValueError("Incomplete or diagnostic result")
    cfg = rec["config"]
    if (cfg["pilot_seeds"] != list(pilot.PILOT_SEEDS) or cfg["budgets"] != list(pilot.STAGE1_BUDGETS)
            or cfg["batches_per_seed"] != 16 or cfg["bootstrap_reps"] != 10000 or cfg["bootstrap_seed"] != 31099):
        raise ValueError("Unexpected configuration in formal receipt")
    pilot.verify_stage1_receipt_math(rec)
    for cfg in results.values():
        for batches in cfg["per_seed"].values():
            for batch in batches:
                for metric, delta in (("R", "D"), ("V", "dV")):
                    for cell, values in batch[metric].items():
                        if values["1024"] - values["64"] != batch[delta][cell]:
                            raise ValueError("Stored endpoint difference mismatch")


def dispatch(uuid: str) -> None:
    import torch

    if (ROOT != Path.home() / "p2-dev" or Path(sys.prefix) != Path.home() / ".venvs/esc-a40"
            or os.environ.get("CUDA_VISIBLE_DEVICES") != "" or torch.cuda.is_initialized()):
        raise RuntimeError("Expected the isolated CPU dispatcher in ~/p2-dev")
    check_files()
    check_attempts()
    for path in (OUT, OUT.with_suffix(".worker.json"), OUT.with_suffix(".progress.json")):
        if path.exists() and not json.loads(path.read_bytes()).get("mode", "").startswith("hold_"):
            raise FileExistsError(path)
    pilot.verify_writable_output(OUT)
    pilot.verify_writable_output(ARTIFACTS / "weights.pt")
    pilot.verify_writable_output(LEDGER)
    status("checking_references", uuid=uuid)
    for game in pilot.GAMES:
        pilot.load_verified_cfr_plus_reference(game, pilot.compile_tree(game))
    while True:
        check_attempts()
        try:
            dev, reason = pilot.select_a40_device(pilot.query_all_gpus(), target_uuid=uuid)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            status("waiting", uuid=uuid, reason=repr(exc), interval_s=60)
            time.sleep(60)
            continue
        if dev is None:
            raise RuntimeError(reason)
        if reason is None:
            check_files()
            rec = supervised_attempt(uuid)
            if not rec["mode"].startswith("hold_"):
                verify_result(rec)
                status(rec["mode"], uuid=uuid, receipt=str(OUT), receipt_sha256=sha256(OUT.read_bytes()).hexdigest())
                return
            reason = rec["hold_or_failure_reason"]
        status("waiting", gpu=dev, reason=reason, interval_s=60)
        time.sleep(60)


def main() -> None:
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-uuid", required=True)
    args = parser.parse_args()
    # This private dispatch lock serializes queue entries and never reserves a GPU.
    with STATE.with_suffix(".lock").open("a") as queue:
        fcntl.flock(queue, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        try:
            dispatch(args.gpu_uuid)
        except BaseException as exc:
            status("dispatch_stopped", reason=repr(exc))
            raise


if __name__ == "__main__":
    main()
