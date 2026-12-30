"""Miss rate per class from the stored table. Usage: python uwcr/uwcr_report.py uwcr/out/screen.npz"""

import sys

import numpy as np

z = np.load(sys.argv[1])
M, fa = z["M"], z["fa"].sum(0)
print(f"{len(z['runs'])} runs, {len(M)} boxes. Columns: CA-CFAR along range (paper), OS-CFAR, CA-CFAR along Doppler")
miss, chance = [], []
for c, name in ((0, "pedestrian"), (80, "cyclist"), (2, "car")):
    m = M[:, 3] == c
    miss.append(100 * (1 - M[m, 6:9]).mean(0))
    chance.append(100 * np.nanmean(M[m, 9:12], 0))
    print(
        f"{name:10s} boxes {m.sum():6d} | without a detection (%) {miss[-1].round(1)} | empty window with a detection (%) {chance[-1].round(1)}"
    )
print("false alarms per cell, |speed| > 5 m/s and over 2 m from every label:", (fa[:, 0] / fa[:, 1]).round(5))
a = [x[0] for x in chance]
print(
    f"Paper: at most {max(x[0] for x in miss):.1f}% of the boxes of any class, empty windows {min(a):.0f} to {max(a):.0f}%"
)
