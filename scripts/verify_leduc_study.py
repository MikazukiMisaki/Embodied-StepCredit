"""Independently reconstruct the registered contrasts using only a saved receipt."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import fmean


ROOT = Path(__file__).resolve().parents[1]
REHEARSAL = ROOT / "results/rehearsal_v1_2026-12-13"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b, message, tol=1e-12):
    require(math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tol, message)


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def verify(directory, check_sources=False):
    read = lambda name: json.loads((directory / name).read_bytes())
    require(not (directory / "failed.json").exists(), "Failed attempt")
    committed = read("completed.json")["receipt_sha256_lf"]
    require(digest(directory / "receipt.json") == committed, "Receipt digest mismatch")
    r = read("receipt.json")
    for k, value in read("started.json").items():
        require(value == r[k], f"Attempt metadata differs for {k}")
    if check_sources:
        for name, sha in r["provenance"]["sha256_lf"].items():
            folder = ROOT / "src" if name.endswith(".py") else ROOT
            require(Path(name).name == name and digest(folder / name) == sha, f"Source drift in {name}")
    require((r["batches"], r["hands_per_batch"], r["deal_pairs_per_batch"]) == (128, 256, 64), "Design drift")
    panel = r["primary_panel"]
    if r["phase"] == "development":
        require(r["status"] == "DEVELOPMENT_ONLY" and r["sealed_opponents_touched"] is False, "Bad status")
        groups = {"cfr": ["cfr_temp_0.5", "cfr_temp_2.0"], "mccfr": ["dev_mccfr_1"],
                  "handwritten": ["dev_handcrafted_v1"]}
        controls = {"dev_fold_biased", "call_biased", "raise_biased"}
    else:
        require(r["phase"] == "independent" and r["status"] == "INDEPENDENT_PANEL"
                and r["sealed_opponents_touched"] is True and r["manifest_sha256"], "Bad independent status")
        groups = {"mccfr": [f"mccfr_{i}" for i in range(201, 206)], "handwritten": ["blind_a", "blind_b"]}
        controls = set()
    require(groups == panel["family_members"], "Family definitions changed")
    weights = {n: 1 / len(groups) / len(group) for group in groups.values() for n in group}
    require(set(r["opponents"]) == weights.keys() | controls, "Panel mismatch")
    require(set(r["leaf_checks"]) == r["opponents"].keys() | r["library_sha256"].keys(), "Missing leaf checks")
    for check in r["leaf_checks"].values():
        require(check["visible_records"] == 1584 and max(check["max_abs_error"].values()) < 1e-11, "Tree error")
    primary, paired, variance = 0, 0, 0
    for name, row in r["opponents"].items():
        fits = row["map_by_batch"]
        require(len(fits) == 128 and Counter(fits) == row["map_counts"], f"MAP count mismatch for {name}")
        cells = row["cells_by_model"]
        require(set(cells) == {"uniform", "call_biased", "raise_biased", "self_ref"}, "Invalid library")
        for cell in cells.values():
            require(cell["no_response_controls"] == 90, "Response control failed")
            for c in ("00", "01", "10", "11"):
                curve = cell["R"][c]
                close(curve["384"] - curve["24"], cell["D"][c], "D mismatch", 1.1e-9)
            close(cell["D"]["11"] - cell["D"]["00"], cell["H"], "H mismatch", 1.1e-9)
            close(cell["belief"] + cell["response"] + cell["interaction"], cell["H"], "Decomposition drift", 2.1e-9)
        contrast = fmean(cells[m]["H"] for m in fits)
        close(contrast, row["scores"]["H"], f"Fitted contrast differs for {name}")
        if name in ("call_biased", "raise_biased"):
            close(cells[name]["H"], 0, "Matched control")
        w = weights.get(name, 0)
        primary += w * contrast
        hs = [x["H"] for x in cells.values()]
        variance += w**2 * (max(hs) - min(hs))**2 / 128
        batches = row["batch_chips_ref_24_96_384"]
        require(len(batches) == 128 and all(len(b) == 4 for b in batches), "Missing pairs")
        for i, n in enumerate((0, 24, 96, 384)):
            total = row["closed_loop_totals"][str(n)]
            require(total["completed"] == total["attempted"] == 16384 and not total["fallbacks"], "Game accounting")
            require(0 <= total["equivalent_rollouts"] <= 4 * n * 16384, "Budget exceeded")
            close(sum(b[i] for b in batches), total["chips"], "Chip ledger mismatch")
            close(total["chips"] / 16384, row["scores"][f"chips_{n}"], "Denominator mismatch")
        paired += w * sum(b[3] - b[1] for b in batches) / 16384
    radius = math.sqrt(math.log(40) * variance / 2)
    close(primary, panel["estimate"]["H"], "Primary mismatch")
    close(paired, panel["estimate"]["chips_change"], "Secondary mismatch")
    for bound, stored in zip([primary - radius, primary + radius], panel["H_hoeffding_95"], strict=True):
        close(bound, stored, "Interval mismatch")
    print(f"{r['status']} | H {primary:+.6f} [{primary-radius:+.6f}, {primary+radius:+.6f}] | paired {paired:+.6f}")
    print(f"{len(r['opponents']) * 128 * 256:,} fitting hands | {len(r['opponents']) * 16384:,} games per method")
    return r


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=REHEARSAL)
    parser.add_argument("--check-sources", action="store_true")
    args = parser.parse_args()
    verify(args.directory, args.check_sources)
