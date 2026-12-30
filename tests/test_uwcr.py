"""False alarm rate of the CFAR detectors on noise, a planted target, and the numbers quoted in the paper."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "uwcr"))
from uwcr_cfar import ca, os_factor, osc  # noqa: E402
from uwcr_radar import DR, DV, F0, NCH, ND, NR, SLOPE, TC, C, K, cube  # noqa: E402


def test_noise():
    rng, f = np.random.default_rng(0), os_factor(1e-3)
    P = rng.exponential(size=(40, 8, NR, ND)).sum(1)
    for rate in (np.mean([ca(p, 1e-3).mean() for p in P]), np.mean([osc(p, f)[12:-12].mean() for p in P])):
        assert 0.85e-3 < rate < 1.15e-3, rate


def test_planted_target():
    """A simulated echo must appear at its range and speed, with one phase step over all 8 virtual elements."""
    R, v, s = 60 * DR, 40 * DV, 0.4
    t, m, tx = np.arange(NR) / 4e6, np.arange(ND), np.arange(2)
    lam, x = C / F0, np.zeros((NR, ND, 4, 2), complex)
    for rx in range(4):
        slow = 2 * v * (2 * m[:, None] + tx) * TC / lam
        x[:, :, rx] = np.exp(2j * np.pi * (2 * R * SLOPE / C * t[:, None, None] + slow + (rx + 4 * tx) * s / 2))
    X = cube(x)
    k, j = np.unravel_index((np.abs(X) ** 2).sum(2).argmax(), (NR, ND))
    step = np.angle(X[k, j, 1:] * X[k, j, :-1].conj())
    assert (k, K[j]) == (60, 40) and len(step) == NCH - 1 and np.allclose(step, np.pi * s, atol=1e-6)


def test_paper_numbers():
    M = np.load(ROOT / "uwcr" / "out" / "screen.npz")["M"]
    miss = [100 * (1 - M[M[:, 3] == c, 6].mean()) for c in (0, 80, 2)]
    empty = [100 * np.nanmean(M[M[:, 3] == c, 9]) for c in (0, 80, 2)]
    assert round(max(miss), 1) == 1.4 and (round(min(empty)), round(max(empty))) == (24, 69)


if __name__ == "__main__":
    for t in (test_noise, test_planted_target, test_paper_numbers):
        t()
        print(t.__name__, "ok")
