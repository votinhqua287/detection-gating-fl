"""Reduce the raw ADC of each run to what CFAR and training crops need. Usage: python uwcr/uwcr_derive.py DATA_DIR [--check] [RUN ...], default all runs.
--check compares five stored frames per run with the raw data instead of writing.
rd: range-Doppler power summed over 8 elements, dB x 100 (uint16). ang: strongest of 64 beams per cell (sin azimuth index).
ra: range-azimuth power summed over Doppler, dB x 100. Frame numbers are label numbers:
radar file minus 2 on 2019-04-09, equal on the other days (see uwcr_calibrate.py)."""

import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from uwcr_radar import ND, NR, cube, load, steer

SIN = (np.arange(64) - 31.5) / 32
W = steer(SIN).astype(np.complex64)
q = lambda p: np.clip(np.rint(1000 * np.log10(np.maximum(p, 1))), 0, 65535).astype(np.uint16)
offset = lambda run: -2 if run.startswith("2019_04_09") else 0


def frame(path):
    X = cube(load(path)).astype(np.complex64)
    B = np.abs(X.reshape(-1, 8) @ W) ** 2
    return q((np.abs(X) ** 2).sum(2)), B.argmax(1).astype(np.uint8).reshape(NR, ND), q(B.reshape(NR, ND, 64).sum(1))


if __name__ == "__main__":
    D = Path(sys.argv[1])
    chk = "--check" in sys.argv
    runs = [a for a in sys.argv[2:] if a[0] != "-"] or sorted(p.parent.name for p in D.glob("*/radar_raw_frame"))
    (D / "derived").mkdir(exist_ok=True)
    with Pool(8) as po:
        for r in runs:
            F = sorted((D / r / "radar_raw_frame").glob("*.mat"))
            out = D / "derived" / f"{r}.npz"
            t = time.time()
            if chk:
                z = np.load(out)
                assert len(z["frame"]) == len(F) and (z["frame"] == [int(f.stem) + offset(r) for f in F]).all()
                rd, an, ra = z["rd"], z["ang"], z["ra"]
                for i in np.random.default_rng(0).choice(len(F), 5, replace=False):
                    a, b, c = frame(F[i])
                    assert (
                        (abs(a.astype(int) - rd[i]) <= 1).all()
                        and (b == an[i]).mean() > 0.999
                        and (abs(c.astype(int) - ra[i]) <= 1).all()
                    ), (r, i)
                print(r, "matches the raw data", flush=True)
                continue
            R = po.map(frame, F, chunksize=8)
            rd, an, ra = (np.stack(v) for v in zip(*R))
            np.savez_compressed(out, frame=np.array([int(f.stem) + offset(r) for f in F]), rd=rd, ang=an, ra=ra)
            print(r, len(F), f"{out.stat().st_size / 1e6:.0f} MB {time.time() - t:.0f} s", flush=True)
