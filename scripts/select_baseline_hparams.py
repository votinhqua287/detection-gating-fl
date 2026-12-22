"""
Choose each external baseline's hyperparameter on the validation split.

The baselines get the same chance to be tuned as the other methods, and the
tuning never sees the test split. This script reads the G15A sweep, picks the
value with the best mean validation macro-F1 at the reference operating point,
and writes the choice to results/grid/baseline_hparams.json, which the G15 grid
then reads.

Test numbers are printed alongside for the record but play no part in the
selection.

Run:  python scripts/select_baseline_hparams.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
RAW = os.path.join(ROOT, "results", "grid", "raw")
OUT = os.path.join(ROOT, "results", "grid", "baseline_hparams.json")

S5 = list(range(101, 106))
HP = {"fed_cb": "cb_beta", "fed_ldam": "ldam_max_margin", "fed_la": "la_tau",
      "fed_gdro": "gdro_lr", "fed_focal": "focal_gamma",
      "ipw_trimmed": "trim_q"}
HP_DEFAULT = {"cb_beta": 0.999, "ldam_max_margin": 0.5, "la_tau": 1.0,
              "gdro_lr": 0.01, "focal_gamma": 2.0, "trim_q": 0.95}
HP_GRID = {"fed_cb": [0.99, 0.999, 0.9999],
           "fed_ldam": [0.3, 0.5, 0.7],
           "fed_la": [0.5, 1.0, 1.5],
           "fed_gdro": [0.003, 0.01, 0.03],
           "fed_focal": [1.0, 2.0, 3.0],
           "ipw_trimmed": [0.9, 0.95, 0.99]}


def key(method, seed, hp_value=None, e=1.0):
    hp = HP.get(method)
    suf = ""
    if hp is not None and hp_value is not None \
            and hp_value != HP_DEFAULT[hp]:
        suf = f"_h{hp_value:g}"
    return (f"{method}_s{seed}_stcontrast_e{e:.4g}_a0.5_b256_w10"
            f"_d0_c0_0_0_pdir_f0_r80{suf}")


def load(k):
    p = os.path.join(RAW, k + ".json")
    if not os.path.exists(p):
        return None
    try:
        d = json.load(open(p))
        return d if "final" in d else None
    except Exception:
        return None


def main():
    chosen, report = {}, []
    for method, values in HP_GRID.items():
        rows = []
        for v in values:
            got = [load(key(method, s, v)) for s in S5]
            got = [g for g in got if g and "val_f1" in g["final"]]
            if not got:
                continue
            rows.append(dict(
                value=v, n=len(got),
                val_f1=float(np.mean([g["final"]["val_f1"] for g in got]) * 100),
                test_f1=float(np.mean([g["final"]["f1"] for g in got]) * 100)))
        if not rows:
            print(f"{method}: no G15A results yet, keeping the default "
                  f"{HP_DEFAULT[HP[method]]:g}")
            continue
        best = max(rows, key=lambda r: r["val_f1"])
        chosen[method] = best["value"]
        report.append((method, rows, best))

    for method, rows, best in report:
        print(f"\n{method}  ({HP[method]})")
        for r in rows:
            mark = "  <- selected on val" if r["value"] == best["value"] else ""
            print(f"   {r['value']:<8g} n={r['n']}  val F1 {r['val_f1']:5.2f}"
                  f"   test F1 {r['test_f1']:5.2f}{mark}")

    if chosen:
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        with open(OUT, "w") as fh:
            json.dump(chosen, fh, indent=1)
        print("\nwrote", OUT)
        print(json.dumps(chosen, indent=1))


if __name__ == "__main__":
    main()
