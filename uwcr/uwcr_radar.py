"""Range, Doppler and angle processing for UWCR raw ADC (TI AWR1843, 2 TX in TDM, 4 RX)."""

import numpy as np
import scipy.io as sio

C, FS, SLOPE, F0, TC = 299792458.0, 4.0e6, 21.0e12, 77.0e9, 60e-6  # config.py of the dataset
NR, ND, NCH = 128, 255, 8
DR = C * FS / (2 * SLOPE * NR)  # range bin in m
DV = C / F0 / (2 * ND * 2 * TC)  # speed bin in m/s, one loop is two chirps
K = np.arange(ND) - ND // 2  # signed Doppler bin after fftshift
WR, WD = np.hanning(NR + 2)[1:-1], np.hanning(ND + 2)[1:-1]


def load(path):
    return sio.loadmat(path)["adcData"].astype(np.complex64)  # samples, chirps, rx, tx


def cube(x, tdm=-1):
    """Range-Doppler cube, 128 x 255 x 8 virtual elements. tdm is the sign of the TX2 Doppler phase correction."""
    x = np.fft.fft(x * WR[:, None, None, None], axis=0)
    x = np.fft.fftshift(np.fft.fft(x * WD[None, :, None, None], axis=1), axes=1)
    x[:, :, :, 1] *= np.exp(1j * tdm * np.pi * K / ND)[None, :, None]
    return np.concatenate([x[..., 0], x[..., 1]], axis=2)


def steer(sinaz):
    """Conjugate steering, 8 half-wavelength elements, Hann-free. Shape 8 x len(sinaz)."""
    return np.exp(-1j * np.pi * np.arange(NCH)[:, None] * np.atleast_1d(sinaz)[None, :])
