"""Count objects in the UWCR labels. Usage: python uwcr/uwcr_labels.py DATA_DIR. Writes DATA_DIR/labels.npz"""

import sys
from pathlib import Path

import numpy as np

D = Path(sys.argv[1])
N = {0: "ped", 2: "car", 3: "motorbike", 5: "bus", 7: "truck", 80: "cyclist"}
A = []
runs = sorted(p.name for p in D.iterdir() if (p / "text_labels").is_dir())
for i, r in enumerate(runs):
    for f in sorted((D / r / "text_labels").glob("*.csv")):
        for l in f.read_text().split("\n"):
            if l.strip():
                A.append([i, int(f.stem)] + [float(x) for x in l.split(",")])
A = np.array(A)
np.savez_compressed(D / "labels.npz", a=A, runs=runs)
run, fr, uid, c, x, y, w, l = A.T
print(
    "boxes",
    len(A),
    "frames with a box",
    len(np.unique(run * 1e6 + fr)),
    "outside x20 y1-24:",
    int(((abs(x) > 20) | (y < 1) | (y > 24)).sum()),
)
key = run * 1e5 + uid
dup = len(A) - len(np.unique(np.c_[key, fr], axis=0))
mixed = sum(len(np.unique(c[key == k])) > 1 for k in np.unique(key))
print("same uid twice in a frame", dup, "| uids with more than one class", mixed, "of", len(np.unique(key)))
for k, n in N.items():
    m = c == k
    if not m.any():
        continue
    u, q = np.unique(key[m], return_counts=True)
    rg = np.hypot(x, y)[m]
    print(
        f"{n:9s} boxes {m.sum():6d} uids {len(u):4d} (>=30 frames {(q >= 30).sum():4d}) runs {len(np.unique(run[m])):2d} (runs with a uid >=30 frames {len(np.unique(u[q >= 30] // 1e5)):2d}) | range m p5/50/95 {np.percentile(rg, [5, 50, 95]).round(1)}"
    )
for i, r in enumerate(runs):
    print(
        r,
        {
            N[k]: (int((c[run == i] == k).sum()), len(np.unique(uid[(run == i) & (c == k)])))
            for k in N
            if ((run == i) & (c == k)).any()
        },
    )
