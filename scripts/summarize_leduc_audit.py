"""Rebuild the 2026-12-13 development comparisons from three CPU receipts."""

import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def load_receipt(name, digest):
    raw = (ROOT / "results" / name).read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected receipt digest for {name}")
    return json.loads(raw)


def main():
    flat = load_receipt(
        "flat_mc_audit_2026-12-13.json", "86f070a73e9cf00834414a6c94a0fd5f711f18d6fa21736d496e21204c434877"
    )
    audit = load_receipt(
        "n96_audit_2026-12-13.json", "6b9e0148576f77d162a08b0157453bdc58c77bbd6b9004807c74b99db4de72d3"
    )
    history = load_receipt(
        "history_precision_2026-12-13.json", "9abde4801383aaee54db8ed0e089dbd86241b4b8c0bd85c7f6a55f2d60cadc1f"
    )
    rows = flat["opponents"]
    for name, row in rows.items():
        replay = audit["opponents"][name]["arms"]["MAP_baseline"]["R96_batches"]
        if replay != [row["R"]["11"]["96"]] * 8:
            raise ValueError(f"MAP replay disagrees for {name}")
    for panel, names in audit["panels"].items():
        d00, d11 = [np.mean([rows[n]["D"][c] for n in names]) for c in ("00", "11")]
        print(f"{panel}  D00={d00:+.6f}  D11={d11:+.6f}  H={d11-d00:+.6f}")

    history_rows = history["opponents"].values()
    floor = sum(r["weight"] * min(r["H_by_model"].values()) for r in history_rows)
    lo, hi = history["hoeffding_95_fixed_panel"]
    print(f"Fresh family-balanced H={history['family_balanced_H']:+.6f}  95% [{lo:+.6f}, {hi:+.6f}]")
    print(f"Minimum family-balanced H across single-model choices={floor:+.6f}")

    # Resample whole histories independently by opponent. All methods share
    # indices. The two CFR temperatures share a family in the sensitivity check.
    names = audit["panels"]["NAT_OOL_4"]
    idx = np.random.default_rng(20261213).integers(0, 8, size=(len(names), 10000, 8))
    weights = np.array([0.5 if n.startswith("cfr_temp_") else 1.0 for n in names])

    def batches(arm):
        return np.array([audit["opponents"][n]["arms"][arm]["R96_batches"] for n in names])

    def means(values):
        return values[np.arange(len(names))[:, None, None], idx].mean(axis=(0, 2))

    base = batches("MAP_baseline")
    panels = audit["panel_R96"]
    print("Arm                   OOL5%   NAT4%    95% interval   family%   MCCFR delta   old screen")
    for arm, row in panels.items():
        if arm.startswith("fixed_") or arm == "MAP_baseline":
            continue
        sample = batches(arm)
        lo, hi = np.percentile(100 * (1 - means(sample) / means(base)), [2.5, 97.5])
        family = 100 * (1 - weights @ sample.mean(axis=1) / (weights @ base.mean(axis=1)))
        mc = row["dev_mccfr_1_minus_MAP"]
        reductions = []
        passes = mc["ci95_lo"] <= 0
        for key in ("OOL_5", "NAT_OOL_4"):
            ref = panels["MAP_baseline"][key]
            reductions.append(100 * (1 - row[key] / ref))
            passes &= ref - row[key] >= max(0.01, 0.1 * ref)
        print(f"{arm:21} {reductions[0]:6.2f}  {reductions[1]:6.2f}  [{lo:5.2f}, {hi:5.2f}]  "
              f"{family:7.2f}   {mc['mean']:+.6f}       {passes}")


if __name__ == "__main__":
    main()
