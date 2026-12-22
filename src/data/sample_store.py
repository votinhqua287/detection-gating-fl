"""
Sample-store abstraction so the FL engine is dataset-agnostic.

A SampleStore maps integer sample ids -> (radar-crop tensor, class label,
target range [m], data-gain [dB]). The real CarradaSampleStore (built after the
dataset is preprocessed) and the SyntheticSampleStore used for pipeline tests
share this interface, so swapping in CARRADA is a data-layer change only.

The synthetic store is a TEST FIXTURE. Its tensors are random and MUST NOT be
used for any reported result.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np
import torch


class SampleStore(ABC):
    num_classes: int
    crop_shape: tuple  # (C, H, W)

    @abstractmethod
    def label(self, sid: int) -> int: ...

    @abstractmethod
    def range_m(self, sid: int) -> float: ...

    @abstractmethod
    def gain_db(self, sid: int) -> float: ...

    @abstractmethod
    def tensor(self, sid: int) -> torch.Tensor: ...

    def batch(self, sids: list[int]):
        if not sids:
            c, h, w = self.crop_shape
            return torch.empty(0, c, h, w), torch.empty(0, dtype=torch.long)
        x = torch.stack([self.tensor(s) for s in sids], 0)
        y = torch.tensor([self.label(s) for s in sids], dtype=torch.long)
        return x, y

    @abstractmethod
    def ids_by_split(self, split: str) -> np.ndarray: ...


class SyntheticSampleStore(SampleStore):
    """Random-tensor fixture with a learnable class signal (per-class mean shift)."""

    def __init__(self, n: int = 6000, num_classes: int = 3,
                 crop_shape: tuple = (1, 32, 32), seed: int = 0):
        self.num_classes = num_classes
        self.crop_shape = crop_shape
        rng = np.random.default_rng(seed)
        self._y = rng.integers(0, num_classes, size=n)
        # per-class template with a class-dependent DC offset so the signal
        # survives the CNN global-average-pooling head (fixture learnability)
        c, h, w = crop_shape
        tmpl = rng.standard_normal((num_classes, c, h, w)).astype(np.float32)
        dc = (np.arange(num_classes) - (num_classes - 1) / 2.0) * 1.5
        tmpl += dc.reshape(num_classes, 1, 1, 1).astype(np.float32)
        self._templates = tmpl
        self._noise_seed = seed
        self._range = rng.uniform(25.0, 90.0, size=n).astype(np.float32)
        self._gain = (3.0 * rng.standard_normal(n)).astype(np.float32)
        # sequence-disjoint splits (mimic CARRADA sequence split): blocks of ids
        idx = np.arange(n)
        n_tr, n_va = int(0.7 * n), int(0.15 * n)
        self._splits = {
            "train": idx[:n_tr],
            "val": idx[n_tr:n_tr + n_va],
            "test": idx[n_tr + n_va:],
        }

    def label(self, sid: int) -> int:
        return int(self._y[sid])

    def range_m(self, sid: int) -> float:
        return float(self._range[sid])

    def gain_db(self, sid: int) -> float:
        return float(self._gain[sid])

    def tensor(self, sid: int) -> torch.Tensor:
        r = np.random.default_rng(self._noise_seed * 1_000_003 + int(sid))
        c, h, w = self.crop_shape
        x = self._templates[self._y[sid]] + 0.6 * r.standard_normal((c, h, w)).astype(np.float32)
        return torch.from_numpy(x)

    def ids_by_split(self, split: str) -> np.ndarray:
        return self._splits[split]
