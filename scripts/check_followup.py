"""Compare the supplementary runs with the stored runs of the paper and check their invariants.
Usage: python scripts/check_followup.py RAW_DIR [--csv FILE]"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
GRID = "results/grid/raw/fed_detected_s{s}_st{st}_e0.3333_a0.5_b256_w10_d0_c0_0_0_pdir_f0_r80{x}.json"


def stored(arm, fold, s):
    if arm in ("B_inf", "B_inf_rho0"):
        return GRID.format(s=s, st="cfar", x="_S1") if fold is None else None
    if arm != "A_blind":
        return None
    return GRID.format(s=s, st="contrast", x="") if fold is None else f"persistence/out/cv{fold}_ce_s{s}.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("raw", type=Path); ap.add_argument("--csv", type=Path)
    a = ap.parse_args(); rows = []; runs = {p.stem: json.loads(p.read_text()) for p in sorted(a.raw.glob("*.json"))}
    for name, r in runs.items():
        q = r["run"]; arm, fold, s = q["arm"], q["fold"], q["seed"]; R = r["rounds"]
        assert r["status"] == "complete" and len(r["f1"]) == len(R) == 80 and r["n_params"] == 25699, name
        assert [sum(x["n"]) for x in R] == r["n_trained"], name
        assert all(len(set(x["sent"])) == len(x["sent"]) <= 8 and set(x["sent"]) <= set(x["eligible"]) and all(32 <= n <= 256 for n in x["n"]) for x in R), name
        ready = arm == "A_ready"
        want = [min(8, len(x["eligible"])) if ready else len(set(x["invited"]) & set(x["eligible"])) for x in R]
        assert [len(x["sent"]) for x in R] == want, name
        if not ready:
            assert r["skipped_clients"] == 640 - sum(want), name
        assert np.isclose(np.mean(r["f1"][-5:]), r["final"]["f1"], atol=1e-9), name
        base = runs.get(name.replace("A_ready", "A_blind").replace("C_trace", "A_blind"))
        if base and arm in ("A_ready", "C_trace"):
            assert base["buf_occ"] == r["buf_occ"] and base["admit_ratio"] == r["admit_ratio"], name
            assert [x["eligible"] for x in base["rounds"]] == [x["eligible"] for x in R], name
            if arm == "C_trace":
                assert base["rounds"] == R, name
        f = stored(arm, fold, s)
        if f:
            o = json.loads((ROOT / f).read_text())
            rows.append(dict(run=name, stored=f, max_abs_f1=float(np.abs(np.array(o["f1"]) - r["f1"]).max()),
                             max_abs_recall=float(np.abs(np.array(o["final"]["recall"]) - r["final"]["recall"]).max()),
                             same_n_trained=o["n_trained"] == r["n_trained"], same_skips=o["skipped_clients"] == r["skipped_clients"]))
    print(f"{len(runs)} runs pass the invariants, {len(rows)} compared with stored runs")
    bad = [x for x in rows if x["max_abs_f1"] > 0 or not x["same_n_trained"] or not x["same_skips"]]
    print("identical to the stored run:", len(rows) - len(bad)); [print(x) for x in bad[:8]]
    if a.csv and rows:
        with a.csv.open("w", newline="") as h:
            w = csv.DictWriter(h, rows[0]); w.writeheader(); w.writerows(rows)
    sys.exit(any(not x["same_n_trained"] or not x["same_skips"] for x in rows))


if __name__ == "__main__":
    main()
