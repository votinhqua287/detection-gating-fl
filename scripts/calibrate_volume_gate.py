"""
Calibrate a blind gate to the informative gate's buffer volume.

A gate that admits at the informative gate's mean rate but independently of
class and return fills the buffer with more distinct targets, because the
informative gate keeps re-admitting the same strong returns and the buffer is
duplicate-free. The rate-matched control therefore changes two things at once:
which targets are admitted and how many distinct ones reach the loss. This
script finds the constant blind admission probability whose buffer coverage
matches the informative gate at the same operating condition, by replaying
the admission process exactly (training nothing), so that a volume-matched
control can separate the two.

Run:  python scripts/calibrate_volume_gate.py [--eta 0.3333] [--seeds 20]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from src.paths import crops

from src.data.carrada_dataset import CarradaSampleStore      # noqa: E402
from src.fl.sim import SimConfig                              # noqa: E402
from buffer_selection import replay                           # noqa: E402

OUT = os.path.join(ROOT, "results", "grid", "volume_gate_calibration.json")


def measure(store, dec_edges, seeds, **kw):
    cov, occ, ever = [], [], []
    for s in seeds:
        rows = replay(store, SimConfig(**kw), s, dec_edges)
        cov.append(np.mean([r["coverage"] for r in rows]))
        occ.append(np.mean([r["occupancy"] for r in rows]))
        ever.append(np.mean([r["ever_admitted"] for r in rows]))
    return float(np.mean(cov)), float(np.mean(occ)), float(np.mean(ever))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eta", type=float, default=1 / 3)
    ap.add_argument("--seeds", type=int, default=20)
    args = ap.parse_args()
    seeds = list(range(101, 101 + args.seeds))
    store = CarradaSampleStore(crops())
    tr = store.ids_by_split("train")
    g_tr = np.array([store.gain_db(int(s)) for s in tr])
    dec_edges = np.quantile(g_tr, np.linspace(0.1, 0.9, 9))

    target = measure(store, dec_edges, seeds, eta0=args.eta)
    print(f"informative eta={args.eta:.4g}: coverage={target[0]:.4f} "
          f"occupancy={target[1]:.1f} ever={target[2]:.4f}", flush=True)

    # coverage rises monotonically with the blind rate, so bisect on it
    lo, hi = 0.01, 0.30
    trace = []
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        c = measure(store, dec_edges, seeds, eta0=args.eta, mcar_p=mid)
        trace.append(dict(p=mid, coverage=c[0], occupancy=c[1], ever=c[2]))
        print(f"  p={mid:.4f} coverage={c[0]:.4f} occupancy={c[1]:.1f}",
              flush=True)
        if c[0] < target[0]:
            lo = mid
        else:
            hi = mid
    p_star = round(0.5 * (lo + hi), 4)
    final = measure(store, dec_edges, seeds, eta0=args.eta, mcar_p=p_star)
    out = dict(eta=args.eta, seeds=len(seeds),
               informative=dict(coverage=target[0], occupancy=target[1],
                                ever=target[2]),
               volume_matched_p=p_star,
               volume_matched=dict(coverage=final[0], occupancy=final[1],
                                   ever=final[2]),
               trace=trace)
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"volume-matched blind rate p*={p_star}: coverage={final[0]:.4f} "
          f"occupancy={final[1]:.1f}")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
