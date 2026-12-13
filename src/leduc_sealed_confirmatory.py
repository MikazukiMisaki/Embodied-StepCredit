"""Run the Leduc development rehearsal or evaluate an externally frozen panel."""

import argparse
import hashlib
import json
import math
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyspiel

import leduc_closed_loop as loop
import leduc_cpu_gate as gate
import leduc_flat_mc_audit as flat
import leduc_leaf_check as leaf
import leduc_study as study


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "PREREG.md"
ATTEMPT = ROOT / "results" / "independent-panel-v1"
DEV_FAMILIES = {"cfr": ["cfr_temp_0.5", "cfr_temp_2.0"], "mccfr": ["dev_mccfr_1"],
                "handwritten": ["dev_handcrafted_v1"]}
FAMILIES = {"mccfr": [f"mccfr_{i}" for i in range(201, 206)], "handwritten": ["blind_a", "blind_b"]}


def provenance():
    sources = [Path(__file__), PROTOCOL, ROOT / "requirements-paper.txt"]
    sources.extend(Path(module.__file__) for module in (study, study.history, leaf, loop, flat, flat.pilot, gate))
    return {
        "python": platform.python_version(), "numpy": np.__version__, "open_spiel": pyspiel.__version__,
        "sha256_lf": {p.name: flat.sha256_lf(p) for p in sources},
    }


def require_frozen():
    if "**Registration status FROZEN**" not in PROTOCOL.read_text(encoding="utf-8").splitlines():
        raise ValueError("The protocol has no frozen registration. No panel files were opened.")


def unique_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate keys in frozen input")
    return obj


def read_bound(path, digest):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f"Digest mismatch for {path.name}")
    return json.loads(content, object_pairs_hook=unique_keys)


def blind_policy(name, data, legal):
    if data.keys() != legal.keys():
        raise ValueError("Blind table must cover every information set exactly once")
    rows = {}
    for info, actions in legal.items():
        values = data[info]
        if (not isinstance(values, list) or len(values) != len(actions)
                or any(type(x) not in (float, int) or not math.isfinite(x) or x < 0 for x in values)
                or abs(sum(values) - 1.0) > 1e-12):
            raise ValueError("Invalid action probability vector")
        rows[info] = gate.mix_with_uniform(dict(zip(sorted(actions), values)), actions, eps=0.05)
    return gate.TabularPolicyDict(name, rows)


def load_panel(game, legal, folder, manifest, excluded):
    authors = manifest["authors"]
    if set(authors) != set(FAMILIES["handwritten"]) or len(set(authors.values())) != 2:
        raise ValueError("Two independent author identifiers are required")
    if any(not isinstance(a, str) or not a.strip() for a in authors.values()):
        raise ValueError("Missing author identifier")
    policies = {}
    for name in FAMILIES["handwritten"]:
        table = read_bound(folder / f"{name}.json", manifest["raw_sha256"][name])
        policies[name] = blind_policy(name, table, legal)
    for name in FAMILIES["mccfr"]:
        solver = pyspiel.ExternalSamplingMCCFRSolver(game, int(name.split("_")[1]))
        for _ in range(10000):
            solver.run_iteration()
        policies[name] = gate.extract_policy_table(name, legal, solver.average_policy(), mix_eps=0.05)
    hashes = {n: p.sha256() for n, p in policies.items()}
    if hashes != manifest["policy_sha256"] or len(set(hashes.values())) != len(hashes):
        raise ValueError("Missing, duplicated or changed panel policy")
    if excluded.intersection(hashes.values()):
        raise ValueError("Development policy detected in the frozen panel")
    return policies


def write_json(path, data):
    payload = json.dumps(data, indent=2, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(payload)


def run_attempt(directory, phase, digest, compute):
    # Exclusive creation precedes access to opponent files. An interrupted run
    # leaves the start record and cannot silently replace a previous result.
    directory.mkdir(parents=True, exist_ok=False)
    start, cpu = time.perf_counter(), time.process_time()
    metadata = {"phase": phase, "manifest_sha256": digest, "provenance": provenance(),
                "start_utc": datetime.now(timezone.utc).isoformat()}
    write_json(directory / "started.json", metadata)
    try:
        result = compute(metadata["provenance"])
        output = directory / "receipt.json"
        write_json(output, {**metadata, **result, "wall_seconds": time.perf_counter() - start,
                            "cpu_seconds": time.process_time() - cpu})
        write_json(directory / "completed.json", {"receipt_sha256_lf": flat.sha256_lf(output)})
    except BaseException as error:
        write_json(directory / "failed.json", {"exception": type(error).__name__, "message": str(error),
                                               "cpu_seconds": time.process_time() - cpu})
        raise


def structure():
    game = pyspiel.load_game("leduc_poker", {"players": 2, "suit_isomorphism": True})
    _, legal, violations = gate.enumerate_game_structure(game)
    if len(legal) != 288 or violations:
        raise ValueError("Unexpected Leduc game structure")
    return game, legal


def run(phase, provenance_data, manifest_path=None, digest=None):
    game, legal = structure()
    library, dev = flat.pilot_policies(game, legal)
    if phase == "development":
        opponents, families = dev, DEV_FAMILIES
    elif phase == "independent":
        require_frozen()
        manifest = read_bound(manifest_path, digest)
        if (manifest["study"] != "independent-panel-v1" or manifest["provenance"] != provenance_data
                or manifest["library_sha256"] != {m: p.sha256() for m, p in library.items()}
                or manifest["state"] != "frozen"):
            raise ValueError("Study, environment, protocol or library is not frozen as declared")
        excluded = {p.sha256() for p in (dev | library).values()}
        for seed in range(101, 106):
            solver = pyspiel.ExternalSamplingMCCFRSolver(game, seed)
            for _ in range(10000):
                solver.run_iteration()
            excluded.add(gate.extract_policy_table("old", legal, solver.average_policy(), mix_eps=0.05).sha256())
        opponents = load_panel(game, legal, manifest_path.parent, manifest, excluded)
        families = FAMILIES
    else:
        raise ValueError("Unknown phase")
    return {"status": "DEVELOPMENT_ONLY" if phase == "development" else "INDEPENDENT_PANEL",
            "sealed_opponents_touched": phase == "independent",
            **study.evaluate(game, library, opponents, families, phase)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="phase", required=True)
    commands.add_parser("template").add_argument("output", type=Path)
    commands.add_parser("development").add_argument("directory", type=Path)
    commands.add_parser("provenance")
    frozen = commands.add_parser("independent")
    frozen.add_argument("manifest", type=Path)
    frozen.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if args.phase == "template":
        write_json(args.output, {k: sorted(v) for k, v in structure()[1].items()})
    elif args.phase == "provenance":
        print(json.dumps(provenance(), indent=2))
    elif args.phase == "development":
        run_attempt(args.directory, args.phase, None, lambda prov: run(args.phase, prov))
    else:
        try:
            require_frozen()
        except ValueError as exc:
            parser.error(str(exc))
        run_attempt(ATTEMPT, args.phase, args.sha256, lambda prov: run(args.phase, prov, args.manifest, args.sha256))


if __name__ == "__main__":
    main()
