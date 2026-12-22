"""
CarradaSampleStore: real automotive-radar crops behind the SampleStore interface.

Loads the archive produced by scripts/build_carrada_target_crops.py:
  X        (N,1,32,32) range-angle crops in dB (power in dB)
  y        class id in {1,2,3} -> remapped to {0,1,2}
  range_m  target range from the RA row
  power    mean linear box value, an RMS modulus
  seq      recording-sequence name per crop
  split    'train'/'val'/'test' (sequence-disjoint)
  norm_mu, norm_sig  train-crop normalization
  p_ref    train-median of the box value

The detector return statistic is selectable:
  'contrast' (default) g = mean dB of the central 12x12 cells minus mean dB
             of the surrounding ring of the 32x32 window, centered on the
             train median;
  'peak'     g = max dB cell of the window, centered on the train median;
  'meanbox'  10*log10(box value / p_ref); not used by any reported result.
All statistics are expressed in dB relative to their own train-split median,
so gamma_ref keeps the same meaning across statistics.
"""
from __future__ import annotations

import os
import numpy as np
import torch

from src.data.sample_store import SampleStore


class CarradaSampleStore(SampleStore):
    def __init__(self, npz_path: str = os.path.join("data", "carrada_ra_crops.npz"),
                 stat: str = "contrast", db_scale: float = 1.0):
        d = np.load(npz_path, allow_pickle=True)
        self._X = d["X"].astype(np.float32)
        self._y = d["y"].astype(np.int64) - 1            # 1..3 -> 0..2
        self._range = d["range_m"].astype(np.float32)
        self._power = d["power"].astype(np.float32)
        self._seq = d["seq"].astype(str)
        self._split = d["split"].astype(str)
        self._mu = float(d["norm_mu"]); self._sig = float(d["norm_sig"])
        self._p_ref = float(d["p_ref"])
        self.num_classes = 3
        self.crop_shape = tuple(self._X.shape[1:])       # (1,32,32)
        self._splits = {sp: np.where(self._split == sp)[0]
                        for sp in ("train", "val", "test")}
        self.stat = stat
        # Units: the stored
        # CARRADA arrays hold the linear RMS modulus, so the 20*log10 applied
        # when the crops were built is the dataset's own processed range-angle
        # view, 10*log10 of the Doppler-averaged squared modulus. The crops are
        # therefore power in dB and db_scale stays 1.0; the knob is kept only
        # to rerun the detector statistic on a halved decibel axis as a
        # sensitivity check. The network input is unaffected either way,
        # because its train-set standardization is invariant to the scale.
        self.db_scale = float(db_scale)
        self._g = self._compute_stat(stat)

    def _compute_stat(self, stat: str) -> np.ndarray:
        C = self._X[:, 0, :, :]
        if self.db_scale != 1.0:
            C = C * np.float32(self.db_scale)
        tr = self._split == "train"
        if stat == "contrast":
            ctr = C[:, 10:22, 10:22].mean(axis=(1, 2))
            ring = (C.sum(axis=(1, 2)) - C[:, 10:22, 10:22].sum(axis=(1, 2))) \
                / (32 * 32 - 12 * 12)
            s = ctr - ring
        elif stat == "cfar":
            # Physically corrected contrast. Two defects of the 'contrast'
            # statistic are fixed. First, cell averaging is done in LINEAR
            # power and only the ratio is expressed in dB, so the background
            # estimate is an arithmetic mean of powers as a cell-averaging
            # CFAR uses, not the geometric mean that averaging dB values
            # implies. Second, a guard band separates the target cells from
            # the reference cells, so range and angle sidelobes of the target
            # no longer contaminate its own background estimate, which
            # otherwise compresses the statistic by an amount that grows with
            # target extent and therefore differs across classes.
            P = np.power(10.0, C / 10.0)
            ctr = P[:, 10:22, 10:22].mean(axis=(1, 2))          # 12x12 = 144
            inner = P[:, 6:26, 6:26].sum(axis=(1, 2))           # 20x20 = 400
            ref = (P.sum(axis=(1, 2)) - inner) / (32 * 32 - 20 * 20)
            s = 10.0 * np.log10(np.maximum(ctr, 1e-12)
                                / np.maximum(ref, 1e-12))
        elif stat == "peak":
            s = C.max(axis=(1, 2))
        elif stat == "meanbox":
            s = 10.0 * np.log10((self._power + 1e-6) / self._p_ref)
            return s.astype(np.float32)                  # already median-relative
        else:
            raise ValueError(stat)
        return (s - np.median(s[tr])).astype(np.float32)

    def label(self, sid: int) -> int:
        return int(self._y[sid])

    def range_m(self, sid: int) -> float:
        return float(self._range[sid])

    def seq_name(self, sid: int) -> str:
        return str(self._seq[sid])

    def gain_db(self, sid: int) -> float:
        # selected detector return statistic, dB relative to the train median
        return float(self._g[sid])

    def tensor(self, sid: int) -> torch.Tensor:
        x = (self._X[sid] - self._mu) / self._sig
        return torch.from_numpy(x)

    def ids_by_split(self, split: str) -> np.ndarray:
        return self._splits[split]
