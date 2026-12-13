"""Custodian utility for binding independently submitted policy tables without scoring."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import leduc_sealed_confirmatory as runner


def commitments(folder, declarations, legal):
    names = runner.FAMILIES["handwritten"]
    if set(declarations) != set(names):
        raise ValueError("A declaration is needed for each blind submission")
    authors, raw, policies = {}, {}, {}
    for name in names:
        declaration = declarations[name]
        author = declaration["author_id"].strip().casefold()
        if not author or author in authors.values() or declaration["independent"] is not True:
            raise ValueError("Distinct author IDs and independence declarations are required")
        if not declaration["license"].strip() or not declaration["submitted_utc"].strip():
            raise ValueError("Missing license or submission time")
        authors[name] = author
        raw[name] = declaration["sha256"]
        table = runner.read_bound(folder / f"{name}.json", raw[name])
        policies[name] = runner.blind_policy(name, table, legal).sha256()
    if len(set(policies.values())) != len(policies):
        raise ValueError("Two submissions produced the same policy")
    return {"authors": authors, "raw_sha256": raw, "policy_sha256": policies}


def prepare(folder):
    runner.require_frozen()
    records = (folder / "declarations.json").read_bytes()
    declarations = json.loads(records, object_pairs_hook=runner.unique_keys)
    game, legal = runner.structure()
    manifest = commitments(folder, declarations, legal)
    library, dev = runner.flat.pilot_policies(game, legal)
    excluded = {policy.sha256() for policy in (library | dev).values()}

    def mccfr_digest(seed):
        solver = runner.pyspiel.ExternalSamplingMCCFRSolver(game, seed)
        for _ in range(10000):
            solver.run_iteration()
        return runner.gate.extract_policy_table("mccfr", legal, solver.average_policy(), mix_eps=0.05).sha256()

    excluded.update(mccfr_digest(i) for i in range(101, 106))
    hashes = manifest["policy_sha256"]
    for name in runner.FAMILIES["mccfr"]:
        hashes[name] = mccfr_digest(int(name.split("_")[1]))
    if len(set(hashes.values())) != len(hashes) or excluded.intersection(hashes.values()):
        raise ValueError("Policy duplicate or development overlap")
    return {
        "study": "independent-panel-v1", "state": "frozen",
        "provenance": runner.provenance(),
        "library_sha256": {n: p.sha256() for n, p in library.items()},
        "declarations_sha256": hashlib.sha256(records).hexdigest(),
        "custodian_script_sha256_lf": runner.flat.sha256_lf(__file__),
        **manifest,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Custodian's private submission directory")
    folder = parser.parse_args().folder
    target = folder / "manifest.json"
    runner.write_json(target, prepare(folder))
    print("Manifest SHA-256", hashlib.sha256(target.read_bytes()).hexdigest())
