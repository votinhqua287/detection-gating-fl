"""
Inclusion-probability machinery.

The sensing control is the dimensionless detector operating factor eta > 0
(eta = 1 is the reference condition). gamma1 is the per-pulse SNR; Gamma =
Np * gamma1 is the coherently integrated SNR entering the Marcum-Q detection
probability
    p = Q1(sqrt(2*Gamma), sqrt(-2 ln P_FA)),
i.e. coherent integration of Np pulses followed by envelope detection under an
equivalent Gaussian-noise model. The weight is omega = min(omega_max, 1/p_hat).

Three objects stay separated: true simulator probability p, learner estimate
p_hat (noisy statistic + calibration bias), and the clipped weight omega.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import ncx2


class DetectorParams:
    """Semi-empirical detector constants: per-pulse reference SNR at eta=1 for
    a median-contrast target, Np coherently integrated pulses, false-alarm
    probability P_FA, and the target fluctuation model.

    `swerling` selects the amplitude model over which the detection
    probability is taken. 0 is the non-fluctuating (Swerling 0/5) case, in
    which the integrated SNR is deterministic and the detection probability is
    the Marcum-Q expression. 1 is the slowly fluctuating Rayleigh case
    (Swerling 1), in which the target amplitude is constant over the coherent
    processing interval and exponentially distributed between intervals, so
    the integrated SNR is exponential with the same mean. Automotive targets
    of the kind studied here fluctuate, and the two models give very different
    admission spreads, so the choice is a parameter rather than an assumption.
    """

    def __init__(self, gamma_ref: float = 0.5, Np: int = 16, Pfa: float = 1e-4,
                 swerling: int = 0):
        self.gamma_ref = float(gamma_ref)
        self.Np = int(Np)
        self.Pfa = float(Pfa)
        self.swerling = int(swerling)

    @property
    def b_fa(self) -> float:
        return float(np.sqrt(-2.0 * np.log(self.Pfa)))

    def with_(self, **kw) -> "DetectorParams":
        d = dict(gamma_ref=self.gamma_ref, Np=self.Np, Pfa=self.Pfa,
                 swerling=self.swerling)
        d.update(kw)
        return DetectorParams(**d)


DP = DetectorParams()


def per_pulse_snr(eta, g_db, dp: DetectorParams = DP) -> np.ndarray:
    """gamma1 = gamma_ref * eta * 10^(g/10)."""
    return dp.gamma_ref * np.asarray(eta, float) \
        * np.power(10.0, np.asarray(g_db, float) / 10.0)


def detection_probability_eta(eta, g_db, dp: DetectorParams = DP) -> np.ndarray:
    """Detection probability of the integrated sample.

    Swerling 0: p = Q1(sqrt(2*Gamma), sqrt(-2 ln P_FA)), the Marcum-Q form for
    a deterministic integrated SNR Gamma = Np * gamma1.

    Swerling 1: the coherently integrated SNR is exponential with mean Gamma,
    and averaging the square-law detection probability over that density gives
    the closed form p = P_FA^(1/(1+Gamma)). It reduces to P_FA at Gamma = 0 and
    approaches 1 as Gamma grows, and it is markedly flatter in Gamma than the
    non-fluctuating case, which is why the fluctuation model matters here.
    """
    Gamma = dp.Np * per_pulse_snr(eta, g_db, dp)
    Gamma = np.maximum(Gamma, 0.0)
    if dp.swerling == 1:
        out = np.power(dp.Pfa, 1.0 / (1.0 + Gamma))
    elif dp.swerling == 0:
        a = np.sqrt(2.0 * Gamma)
        out = ncx2.sf(dp.b_fa ** 2, df=2, nc=np.square(a))
    else:
        raise ValueError(f"unsupported swerling model: {dp.swerling}")
    return np.clip(out, 0.0, 1.0)


def estimated_probability_eta(eta, g_db, eps_g_db, bias_db=0.0,
                              dp: DetectorParams = DP) -> np.ndarray:
    """Learner estimate: same detector family driven by the noisy measured
    statistic g + eps + bias (bias scalar or per-sample)."""
    g_noisy = np.asarray(g_db, float) + np.asarray(eps_g_db, float) \
        + np.asarray(bias_db, float)
    return detection_probability_eta(eta, g_noisy, dp)


def clipped_weight(p_hat, w_max: float = 10.0) -> np.ndarray:
    """omega = min(w_max, 1/p_hat) — single variance-control parameter."""
    w = 1.0 / np.maximum(np.asarray(p_hat, float), 1e-9)
    if np.isfinite(w_max):
        w = np.minimum(w, w_max)
    return w


def effective_sample_size(w) -> float:
    w = np.asarray(w, float)
    s = w.sum()
    return float(s * s / np.square(w).sum()) if s > 0 else 0.0
