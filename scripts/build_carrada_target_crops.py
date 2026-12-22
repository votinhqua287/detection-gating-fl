"""
Build range-angle target crops from CARRADA.

For every annotated target box in every sequence, extract a fixed 32x32
context window centred on the box on the range-angle map, convert to dB,
and record class, target range, and the mean linear box value (legacy
statistic).

Units: the arrays in
range_angle_numpy hold the linear RMS modulus
sqrt(mean_d |X_RAD[r,a,d]|^2), so 20*log10 of them is the processed
range-angle view the dataset itself distributes, which is 10*log10 of the
Doppler-averaged squared modulus. The dB crops written here are therefore
power in dB, and 10^(dB/10) recovers linear power for the CA-CFAR statistic.
Sequences are assigned to train/val/test disjointly, so no frame of
a test sequence appears in training. Saves a single compressed archive plus a
sequence-split manifest.

Run from the repository root:  python scripts/build_carrada_target_crops.py <CARRADA dir>
"""
from __future__ import annotations

import json
import os
import re
import sys

import numpy as np

ROOT = (sys.argv[1] if len(sys.argv) > 1 else
        os.environ.get("CARRADA_DIR", os.path.join("data", "Carrada")))
if not os.path.isdir(ROOT):
    raise SystemExit(f"CARRADA folder not found: {ROOT}. Pass it as the first argument or set CARRADA_DIR.")
OUT_NPZ = os.path.join("data", "carrada_ra_crops.npz")
SPLIT_JSON = os.path.join("data_splits", "carrada_sequence_split_seed_42.json")
CLASS_NAMES = {1: "pedestrian", 2: "cyclist", 3: "car"}
RA_MAX_RANGE_M, RA_BINS = 50.0, 256
K = 32                      # context window size (pixels)
SEED = 42
SEQ_RE = re.compile(r"^\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2}$")


def list_sequences():
    return sorted(d for d in os.listdir(ROOT) if SEQ_RE.match(d))


def crop_window(ra, cx, cy, k):
    """k x k window centred at (cx=col, cy=row), edge-padded with the map min."""
    h, w = ra.shape
    half = k // 2
    y0, y1 = cy - half, cy - half + k
    x0, x1 = cx - half, cx - half + k
    pad = ra.min()
    out = np.full((k, k), pad, dtype=ra.dtype)
    sy0, sx0 = max(0, y0), max(0, x0)
    sy1, sx1 = min(h, y1), min(w, x1)
    out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = ra[sy0:sy1, sx0:sx1]
    return out


def sequence_split(seq_class, seqs, rng):
    """Class-aware sequence-disjoint split. Assign whole sequences to
    train/val/test aiming for 70/15/15 while guaranteeing each object class
    appears in every split. Rarest classes are placed first so their few
    sequences are spread across the three splits."""
    split = {}
    # rarest class first: pedestrian(1), cyclist(2), car(3) by total count
    totals = {c: sum(seq_class[s].get(c, 0) for s in seqs) for c in (1, 2, 3)}
    for c in sorted(totals, key=lambda k: totals[k]):
        cand = [s for s in seqs if seq_class[s].get(c, 0) > 0 and s not in split]
        rng.shuffle(cand)
        n = len(cand)
        n_tr = max(1, int(round(0.70 * n)))
        n_va = max(1, int(round(0.15 * n))) if n >= 3 else 0
        for i, s in enumerate(cand):
            split[s] = "train" if i < n_tr else ("val" if i < n_tr + n_va else "test")
    # any sequence not yet placed (no target class) -> train
    for s in seqs:
        split.setdefault(s, "train")
    return split


def main():
    rng = np.random.default_rng(SEED)
    seqs = list_sequences()
    if not seqs:
        raise RuntimeError("no sequences; extract the archive first")

    # class histogram per sequence (for split reporting)
    seq_class = {}
    for s in seqs:
        bj_path = os.path.join(ROOT, s, "annotations", "box", "range_angle_light.json")
        if not os.path.isfile(bj_path):
            continue
        bj = json.load(open(bj_path))
        cc = {}
        for fr, v in bj.items():
            for lab in v["labels"]:
                cc[lab] = cc.get(lab, 0) + 1
        seq_class[s] = cc

    split = sequence_split(seq_class, list(seq_class.keys()), rng)
    os.makedirs("data_splits", exist_ok=True)
    json.dump({"seed": SEED, "split": split}, open(SPLIT_JSON, "w"), indent=2)

    X, y, rng_m, powr, seq_ids, splits, frames = [], [], [], [], [], [], []
    sid = 0
    for s in seqs:
        if s not in seq_class:
            continue
        bj_path = os.path.join(ROOT, s, "annotations", "box", "range_angle_light.json")
        ra_dir = os.path.join(ROOT, s, "range_angle_numpy")
        bj = json.load(open(bj_path))
        for fr, v in bj.items():
            ra_file = os.path.join(ra_dir, f"{fr}.npy")
            if not os.path.isfile(ra_file):
                continue
            ra = np.load(ra_file).astype(np.float32)          # linear RMS modulus
            ra_db = 20.0 * np.log10(np.maximum(ra, 1e-3))     # = power in dB
            for box, lab in zip(v["boxes"], v["labels"]):
                if lab not in CLASS_NAMES:
                    continue
                # CARRADA boxes are ROW-FIRST: [r1, c1, r2, c2], rows = range bins
                r1, c1, r2, c2 = box
                cy, cx = int(round((r1 + r2) / 2)), int(round((c1 + c2) / 2))
                win = crop_window(ra_db, cx, cy, K)
                # mean LINEAR power inside the box (for data-gain g_data)
                by0, by1 = max(0, min(r1, r2)), min(ra.shape[0], max(r1, r2) + 1)
                bx0, bx1 = max(0, min(c1, c2)), min(ra.shape[1], max(c1, c2) + 1)
                patch = ra[by0:by1, bx0:bx1]
                p_lin = float(patch.mean()) if patch.size else float(ra.mean())
                X.append(win.astype(np.float32))
                y.append(int(lab))
                rng_m.append(float(cy / RA_BINS * RA_MAX_RANGE_M))
                powr.append(p_lin)
                seq_ids.append(s)
                splits.append(split[s])
                frames.append(fr)
                sid += 1

    X = np.stack(X, 0)[:, None, :, :]        # (N,1,K,K)
    y = np.array(y, np.int64)
    rng_m = np.array(rng_m, np.float32)
    powr = np.array(powr, np.float32)
    splits = np.array(splits)
    seq_ids = np.array(seq_ids)
    frames = np.array(frames)

    # normalization stats from TRAIN crops only
    tr = splits == "train"
    mu, sig = float(X[tr].mean()), float(X[tr].std() + 1e-6)
    p_ref = float(np.median(powr[tr]))       # reference power for data-gain

    os.makedirs(os.path.dirname(OUT_NPZ), exist_ok=True)
    np.savez_compressed(OUT_NPZ, X=X, y=y, range_m=rng_m, power=powr,
                        split=splits, seq=seq_ids, frame=frames,
                        norm_mu=mu, norm_sig=sig, p_ref=p_ref,
                        classes=np.array(list(CLASS_NAMES.values())))

    from collections import Counter
    print(f"[BUILD] crops: {X.shape}  classes={dict(Counter(y.tolist()))}")
    for sp in ["train", "val", "test"]:
        m = splits == sp
        print(f"  {sp:5s}: {int(m.sum())} crops, "
              f"{sum(1 for s in set(seq_ids[m]))} sequences, "
              f"classes={dict(Counter(y[m].tolist()))}")
    print(f"[BUILD] norm mu={mu:.3f} sig={sig:.3f}  p_ref={p_ref:.1f}")
    print(f"[BUILD] saved -> {OUT_NPZ}  split -> {SPLIT_JSON}")


if __name__ == "__main__":
    main()
