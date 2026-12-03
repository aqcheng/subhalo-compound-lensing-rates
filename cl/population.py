"""GWTC-5 default BBH population: 'BrokenPowerLaw + 2 Peaks' mass model (App. B, Eqs. B10-B14 of the
GWTC-5 population paper) and a Madau-Dickinson merger-rate density.

Spins are not modelled (the injection spin distribution is used as the prior).
"""
import numpy as np
import h5py
from scipy.special import erf

from . import cosmo as cc

MASS_KEYS = ('alpha_1', 'alpha_2', 'break_mass', 'mlow_1', 'mmax', 'lam_0', 'lam_1', 'mpp_1', 'sigpp_1',
             'mpp_2', 'sigpp_2', 'delta_m_1', 'beta', 'mlow_2', 'delta_m_2')


def read_hyper(path):
    """(names, samples[n, p]) from a popsummary file."""
    with h5py.File(path, 'r') as f:
        names = [h.decode() if isinstance(h, bytes) else str(h) for h in f.attrs['hyperparameters']]
        S = f['posterior/hyperparameter_samples'][:]
    return names, S


def median_hyper(path, keys=MASS_KEYS + ('lamb', 'rate')):
    names, S = read_hyper(path)
    return {k: float(np.median(S[:, names.index(k)])) for k in keys}


def smoothing(m, mlow, delta):
    """Planck taper S(m | mlow, delta) (B13-B14)."""
    m = np.asarray(m, float)
    out = np.zeros_like(m)
    full = m >= mlow + delta
    out[full] = 1.0
    mid = (m > mlow) & ~full
    if delta > 0 and mid.any():
        mp = m[mid] - mlow
        with np.errstate(over='ignore'):
            out[mid] = 1 / (1 + np.exp(delta / mp + delta / (mp - delta)))
    return out


def _lt_normal(m, mu, sig, low):
    """Left-truncated normal on [low, inf)."""
    m = np.asarray(m, float)
    norm = 0.5 * (1 - erf((low - mu) / (np.sqrt(2) * sig)))
    p = np.exp(-0.5 * ((m - mu) / sig)**2) / (np.sqrt(2 * np.pi) * sig) / norm
    return np.where(m >= low, p, 0.0)


def _broken_pl(m, a1, a2, mb, mlow, mhigh):
    m = np.asarray(m, float)
    N = mb * ((1 - (mlow / mb)**(1 - a1)) / (1 - a1) + ((mhigh / mb)**(1 - a2) - 1) / (1 - a2))
    p = np.where(m < mb, (m / mb)**(-a1), (m / mb)**(-a2)) / N
    return np.where((m >= mlow) & (m < mhigh), p, 0.0)


class MassModel:
    """p(m1) (B12) and p(q | m1) = q^beta S(q m1 | mlow_2, delta_m_2) / norm(m1), source frame."""

    def __init__(self, hp):
        self.hp = hp
        g = np.geomspace(1.0, 1.2 * hp['mmax'], 20000)
        un = self._m1_unnorm(g)
        self._m1_norm = np.trapezoid(un, g)
        # per-m1 normalization of p(q|m1)
        self._lm1 = np.linspace(np.log(hp['mlow_2'] * 1.0001), np.log(1.5 * hp['mmax']), 600)
        qs = np.linspace(0, 1, 4001)[1:]
        m1s = np.exp(self._lm1)
        val = qs[None, :]**hp['beta'] * smoothing(qs[None, :] * m1s[:, None], hp['mlow_2'], hp['delta_m_2'])
        self._qnorm = np.trapezoid(val, qs, axis=1)

    def _m1_unnorm(self, m):
        h = self.hp
        mix = (h['lam_0'] * _broken_pl(m, h['alpha_1'], h['alpha_2'], h['break_mass'], h['mlow_1'], h['mmax'])
               + h['lam_1'] * _lt_normal(m, h['mpp_1'], h['sigpp_1'], h['mlow_1'])
               + (1 - h['lam_0'] - h['lam_1']) * _lt_normal(m, h['mpp_2'], h['sigpp_2'], h['mlow_1']))
        return mix * smoothing(m, h['mlow_1'], h['delta_m_1'])

    def p_m1(self, m1):
        return self._m1_unnorm(m1) / self._m1_norm

    def p_q(self, q, m1):
        h = self.hp
        q, m1 = np.broadcast_arrays(np.asarray(q, float), np.asarray(m1, float))
        norm = np.interp(np.log(np.maximum(m1, 1e-30)), self._lm1, self._qnorm, left=np.inf, right=self._qnorm[-1])
        p = np.where((q > 0) & (q <= 1), q**h['beta'] * smoothing(q * m1, h['mlow_2'], h['delta_m_2']), 0.0)
        return p / norm

    def p_m1m2(self, m1, m2):
        """Joint density in (m1, m2), source frame [Msun^-2]."""
        m1 = np.asarray(m1, float); m2 = np.asarray(m2, float)
        return self.p_m1(m1) * self.p_q(m2 / m1, m1) / m1


class MadauDickinson:
    """R(z) = C R0 (1+z)^g / [1 + ((1+z)/(1+zp))^(g+k)], C = 1 + (1+zp)^(-g-k), so R(0) = R0 [Gpc^-3 yr^-1]."""

    def __init__(self, R0, gamma, kappa, zp):
        self.R0, self.g, self.k, self.zp = R0, gamma, kappa, zp
        self.C = 1 + (1 + zp)**(-gamma - kappa)

    def __call__(self, z):
        z = np.asarray(z, float)
        return self.C * self.R0 * (1 + z)**self.g / (1 + ((1 + z) / (1 + self.zp))**(self.g + self.k))

    def dN_dz(self, z):
        """Detector-frame merger rate per unit z over the full sky [yr^-1]."""
        return 4 * np.pi * cc.dVc_dz_sr(z) * 1e-9 * self(z) / (1 + np.asarray(z, float))


def chirp_time(mc_det, f):
    """Leading-order time to coalescence from frequency f [s], detector-frame chirp mass [Msun]."""
    return 5 / 256 * (np.pi * f)**(-8 / 3) * (cc.T_SUN * np.asarray(mc_det, float))**(-5 / 3)
