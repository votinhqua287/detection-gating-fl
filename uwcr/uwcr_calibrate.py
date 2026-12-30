"""Check two conventions that the dataset does not state, on runs with moving objects.
Usage: python uwcr/uwcr_calibrate.py DATA_DIR RUN [RUN ...]
1. Sign of the Doppler phase of the second transmitter: coherence of its excess phase with s*pi*k/255 for s = -1, 0, 1.
2. Frame offset between label and radar files: spread of radar range minus label range, and the delay left after the offset."""

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from uwcr_radar import DR, ND, K, cube, load


def frame(path):
    X = cube(load(path), 0)
    P = (np.abs(X) ** 2).sum(2)
    Q = P / np.median(P, axis=1, keepdims=True)
    fast = Q.copy()
    fast[:, np.abs(K) <= 15] = 0
    fast[:8] = fast[115:] = 0
    phase = []
    for k, j in zip(*np.unravel_index(np.argsort(fast.ravel())[-4:], fast.shape)):
        if fast[k, j] >= 20:
            x = X[k, j]
            step = np.angle((x[1:4] * x[:3].conj()).sum() + (x[5:] * x[4:7].conj()).sum())
            phase.append((K[j], np.angle((x[4:] * x[:4].conj()).sum() * np.exp(-4j * step))))
    Q[:, np.abs(K) <= 3] = 0
    return phase, Q.astype(np.float32)


def range_errors(files, maps, label, offset):
    """Radial speed from the labels, and radar range minus label range, for objects faster than 1 m/s."""
    out = []
    for f, (_, Q) in zip(files, maps):
        n = int(f.stem) + offset
        for (m, uid, c), (x, y) in label.items():
            a, b = label.get((n - 5, uid, c)), label.get((n + 5, uid, c))
            if m != n or not a or not b:
                continue
            R = np.hypot(x, y)
            v, k = (np.hypot(*b) - np.hypot(*a)) * 3, round(R / DR)
            if abs(v) >= 1 and 14 < k < 110:
                w = Q[k - 6 : k + 7]
                if w.max() > 30:
                    out.append((v, (k - 6 + np.unravel_index(w.argmax(), w.shape)[0]) * DR - R))
    return np.array(out)


if __name__ == "__main__":
    D = Path(sys.argv[1])
    z = np.load(D / "labels.npz")
    for r in sys.argv[2:]:
        rows = z["a"][z["a"][:, 0] == list(z["runs"]).index(r)]
        label = {(int(q[1]), int(q[2]), int(q[3])): (q[4], q[5]) for q in rows}
        files = sorted((D / r / "radar_raw_frame").glob("*.mat"))[::4]
        with Pool(8) as po:
            maps = po.map(frame, files)
        ph = np.array([p for m in maps for p in m[0]]).reshape(-1, 2)
        coh = {s: round(float(abs(np.exp(1j * (ph[:, 1] - s * np.pi * ph[:, 0] / ND)).mean())), 2) for s in (-1, 0, 1)}
        print(r, "cells", len(ph), "phase coherence by sign", coh)
        for offset in range(-6, 7):
            e = range_errors(files, maps, label, offset)
            if len(e) > 20:
                spread, delay = np.median(abs(e[:, 1] - np.median(e[:, 1]))), np.polyfit(e[:, 0], e[:, 1], 1)[0] * 30
                print(f"  offset {offset:+d}: spread {spread:.3f} m, remaining delay {delay:+.1f} frames, n {len(e)}")
