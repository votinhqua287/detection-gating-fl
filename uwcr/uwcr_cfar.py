"""CFAR on range-Doppler power summed over 8 elements, exact threshold from the F distribution. Run directly for the noise check."""

import numpy as np
from scipy.ndimage import convolve1d
from scipy.stats import f as Fd

G, T = 4, 8  # guard and training cells on each side


def kernel():
    k = np.ones(2 * (G + T) + 1)
    k[T : T + 2 * G + 1] = 0
    return k


def ca(P, pfa=1e-4, axis=0, nch=8):
    """Cell averaging. At the edges only the training cells that exist are used."""
    k = kernel()
    s = convolve1d(P, k, axis=axis, mode="constant")
    n = convolve1d(np.ones_like(P), k, axis=axis, mode="constant")
    a = np.zeros(round(n.max()) + 1)
    a[1:] = [Fd.isf(pfa, 2 * nch, 2 * nch * m) for m in range(1, len(a))]
    return P > a[np.rint(n).astype(int)] * s / n


def os_factor(pfa, nch=8, rank=12, n=2 * T):
    """Threshold factor of ordered-statistic CFAR by numerical integration over the ranked reference cell."""
    from scipy.optimize import brentq
    from scipy.stats import beta, gamma

    u = (np.arange(20000) + 0.5) / 20000
    z = gamma.ppf(beta.ppf(u, rank, n - rank + 1), nch)
    return brentq(lambda a: np.log(gamma.sf(a * z, nch).mean() / pfa), 1, 60)


def osc(P, factor, rank=12):
    """Ordered statistic along range. Only cells with a full window are tested."""
    out = np.zeros(P.shape, bool)
    w = G + T
    n = P.shape[0]
    off = [d for d in range(-w, w + 1) if abs(d) > G]
    R = np.stack([P[w + d : n - w + d] for d in off])
    out[w : n - w] = P[w : n - w] > factor * np.partition(R, rank - 1, axis=0)[rank - 1]
    return out


if __name__ == "__main__":
    from uwcr_radar import ND, NR, cube

    rng = np.random.default_rng(1)
    f = os_factor(1e-3)
    c = np.zeros(4)
    N = 60
    for _ in range(N):
        g = (rng.exponential(size=(8, NR, ND))).sum(0)  # ideal independent cells
        x = (rng.normal(size=(NR, ND, 4, 2)) + 1j * rng.normal(size=(NR, ND, 4, 2))).astype(np.complex64)
        P = (np.abs(cube(x)) ** 2).sum(2)
        c += [ca(g, 1e-3).mean(), ca(P, 1e-3).mean(), osc(P, f)[12:-12].mean(), ca(P, 1e-3, axis=1).mean()]
    print(
        "target 1e-3: independent cells CA {:.2e} | full chain CA range {:.2e}, OS {:.2e}, CA Doppler {:.2e}".format(
            *tuple(c / N)
        )
    )
    assert abs(c[0] / N / 1e-3 - 1) < 0.1
