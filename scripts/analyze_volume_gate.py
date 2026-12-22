"""
Selection at matched volume (G22).

The rate-matched control of G18 admits at the informative gate's rate but
retains more distinct targets, because the informative gate keeps
re-admitting the same strong returns into a duplicate-free buffer. G22 runs
two blind gates instead: one whose buffer coverage matches the informative
gate and one whose buffer occupancy matches it. The paired difference between
informative gating and each blind gate is the cost of selection with the
volume of retained data held fixed; the difference between a blind gate and
Fed-Full is the cost of the lost data.

Run:  python scripts/analyze_volume_gate.py
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.argv = sys.argv[:1]

import make_comparison_outputs as m                                    # noqa: E402

CAL = os.path.join(ROOT, "results", "grid", "volume_gate_calibration.json")
OUT = os.path.join(ROOT, "results", "grid", "volume_gate_results.json")


def fmt(r):
    tag = " conclusive" if abs(r[0]) > r[1] else ""
    return f"{r[0]:+.2f} +/- {r[1]:.2f} (n={r[2]}){tag}"


def main():
    c = json.load(open(CAL))
    rates = [("rate-matched", 0.1532), ("coverage-matched",
                                        c["volume_matched_p"]),
             ("occupancy-matched", c["occupancy_matched_p"])]
    e = 1 / 3
    res = {}
    for lab, p in rates:
        blind = dict(e=e, mcar_p=p)
        row = {}
        for f in ("f1", "balacc", "cyc", "min_recall", "ped", "car"):
            row[f"CEinf_minus_CEblind_{f}"] = m.paired(
                "fed_detected", "fed_detected", f, kwa=dict(e=e), kwb=blind)
        row["CEblind_minus_Full_f1"] = m.paired(
            "fed_detected", "fed_full", "f1", kwa=blind, kwb=dict(e=1.0))
        row["CAinf_minus_CAblind_f1"] = m.paired(
            "fed_classbal", "fed_classbal", "f1", kwa=dict(e=e), kwb=blind)
        row["LAinf_minus_LAblind_f1"] = m.paired(
            "fed_la", "fed_la", "f1", kwa=dict(e=e), kwb=blind)
        row["CA_minus_CE_blind_f1"] = m.paired(
            "fed_classbal", "fed_detected", "f1", kwa=blind, kwb=blind)
        row["LA_minus_CA_blind_f1"] = m.paired(
            "fed_la", "fed_classbal", "f1", kwa=blind, kwb=blind)
        res[lab] = dict(p=p, **{k: list(v) for k, v in row.items()})
        print(f"== {lab} blind gate, p = {p}")
        for k, v in row.items():
            print(f"   {k:28s} {fmt(v)}")
    res["informative_minus_full_f1"] = list(m.paired(
        "fed_detected", "fed_full", "f1", kwa=dict(e=e), kwb=dict(e=1.0)))
    print("informative CE - Full:", fmt(res["informative_minus_full_f1"]))
    json.dump(res, open(OUT, "w"), indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
