"""Count labeled boxes without a CFAR detection. Usage: python uwcr/uwcr_screen.py DATA_DIR OUT.npz [RUN ...]
Main detector: CA-CFAR along range (4 guard and 8 training cells per side, P_FA 1e-4) on power summed over the 8 virtual elements.
Two others are stored for comparison: ordered-statistic CFAR along range and CA-CFAR along Doppler.
A box is detected if a detection lies within half the box diagonal + 0.5 m in range and 0.125 + half diagonal / range in sin(azimuth).
Empty window: the same window at the same range and other azimuths, where it meets no label. Boxes from 2 to 24 m, |sin| <= 0.9.
Columns: run, frame, uid, class (0 pedestrian, 80 cyclist, 2 car), range, sin(azimuth), detected by the three detectors,
share of empty windows with a detection for the three detectors, and power over the empty windows in dB."""

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from uwcr_cfar import G, T, ca, os_factor, osc
from uwcr_derive import SIN
from uwcr_radar import DR, DV, ND, NR, K

D, PFA = Path(sys.argv[1]), 1e-4
z = np.load(D / "labels.npz", allow_pickle=True)
A, RUNS = z["a"], list(z["runs"])
OSF = os_factor(PFA)
GRID = np.linspace(-0.9, 0.9, 37)
RNG = np.arange(NR) * DR
ok = (RNG >= 2) & (RNG <= 24)


def naive_ca(P, k, j):  # second implementation of the main detector, one cell
    ref = [P[i, j] for i in list(range(k - G - T, k - G)) + list(range(k + G + 1, k + G + T + 1)) if 0 <= i < NR]
    from scipy.stats import f

    return P[k, j] / np.mean(ref) > f.isf(PFA, 16, 16 * len(ref))


def window(R, s, hd):
    dr, ds = hd + 0.5, 0.125 + hd / R
    a, b = np.searchsorted(RNG, [R - dr, R + dr])
    c, d = np.searchsorted(SIN, [s - ds, s + ds])
    return a, b, c, d


def run(r):
    i = RUNS.index(r)
    d = np.load(D / "derived" / f"{r}.npz")
    rd, an, ra, fr = d["rd"], d["ang"], d["ra"], d["frame"]
    L = A[A[:, 0] == i]
    rows, fa, rng = [], np.zeros((3, 4)), np.random.default_rng(i)
    for n, f in enumerate(fr):
        P = 10 ** (rd[n] / 1000.0)
        det = [ca(P, PFA), osc(P, OSF), ca(P, PFA, axis=1)]
        if n % 100 == 0:
            for k, j in zip(rng.integers(0, NR, 40), rng.integers(0, ND, 40)):
                assert naive_ca(P, k, j) == det[0][k, j]
        S = []
        for m in det:
            h = np.zeros((NR + 1, 65), int)
            k, j = np.nonzero(m)
            np.add.at(h, (k + 1, an[n][k, j] + 1), 1)
            S.append(h.cumsum(0).cumsum(1))
        box = lambda s, w: s[w[1], w[3]] - s[w[0], w[3]] - s[w[1], w[2]] + s[w[0], w[2]]
        lab = L[L[:, 1] == f]
        R = np.hypot(lab[:, 4], lab[:, 5])
        s = lab[:, 4] / np.maximum(R, 0.1)
        hd = np.hypot(lab[:, 6], lab[:, 7]) / 2
        far = ok & (np.abs(RNG[:, None] - R[None]) > 2).all(1) if len(lab) else ok
        for q, m in enumerate(det):
            fast = np.abs(K * DV) > 5
            fa[q] += m[far][:, fast].sum(), far.sum() * fast.sum(), m[far].sum(), far.sum() * ND
        for q in range(len(lab)):
            if not (2 <= R[q] <= 24 and abs(s[q]) <= 0.9) or lab[q, 3] not in (0, 2, 80):
                continue
            w = window(R[q], s[q], hd[q])
            hit = [box(x, w) > 0 for x in S]
            dr, ds = hd + 0.5, 0.125 + hd / np.maximum(R, 0.1)
            free = [g for g in GRID if not ((np.abs(R - R[q]) < dr + dr[q]) & (np.abs(s - g) < ds + ds[q])).any()]
            c = [window(R[q], g, hd[q]) for g in free]
            e = lambda v: ra[n][v[0] : v[1], v[2] : v[3]].max() / 100
            rows.append(
                [
                    i,
                    f,
                    lab[q, 2],
                    lab[q, 3],
                    R[q],
                    s[q],
                    *hit,
                    *([np.mean([box(x, v) > 0 for v in c]) for x in S] if c else [np.nan] * 3),
                    e(w) - np.mean([e(v) for v in c]) if c else np.nan,
                ]
            )
    return np.array(rows).reshape(-1, 13), fa


if __name__ == "__main__":
    runs = sys.argv[3:] or [r for r in RUNS if (D / "derived" / f"{r}.npz").exists()]
    with Pool(8) as po:
        o = po.map(run, runs, chunksize=1)
    M = np.concatenate([x[0] for x in o])
    np.savez_compressed(
        sys.argv[2],
        M=M,
        fa=np.stack([x[1] for x in o]),
        runs=runs,
        cols=["run", "frame", "uid", "cls", "R", "sin", "ca", "os", "cad", "ctl_ca", "ctl_os", "ctl_cad", "dE"],
    )
    print(len(runs), "runs", len(M), "boxes")
