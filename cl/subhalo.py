"""Subhalo population (ssec:population): SHMF, concentrations frozen at infall, NFW and gSIS scales."""
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from colossus.cosmology import cosmology as ccosmo
from colossus.halo import concentration

from . import cosmo as cc
from .lensfuncs import beta_k

ccosmo.setCosmology('planck18')


class CBar:
    """Median Diemer & Joyce (2019) c_200c(M, z), tabulated (colossus is slow)."""

    def __init__(self, lm=None, z=None, table=None):
        if table is None:
            lm = np.linspace(3.5, 11.5, 81)
            z = np.linspace(0.0, 14.0, 57)
            table = np.array([np.log10(concentration.concentration(10**lm * cc.H, '200c', zz, model='diemer19'))
                              for zz in z]).T
        self.lm, self.z, self.table = lm, z, table
        self._f = RegularGridInterpolator((lm, z), table)

    def __call__(self, m, z):
        m, z = np.broadcast_arrays(np.asarray(m, float), np.asarray(z, float))
        return 10**self._f(np.stack([np.log10(m).ravel(), z.ravel()], -1)).reshape(m.shape)

    def state(self):
        return dict(lm=self.lm, z=self.z, table=self.table)


def c_nodes(n, sigma_log10c):
    """Gauss-Hermite nodes (in units of c/cbar, multiplicative) and weights summing to 1."""
    t, w = np.polynomial.hermite_e.hermegauss(n)
    return 10**(sigma_log10c * t), w / w.sum()


def shmf(m, cfg, Mh, zl):
    """dN / (d^2 xi dm) [kpc^-2 Msun^-1] (eq:shmf, eq:shmf_scaling), at Sigma_sh = cfg.sigma_sh."""
    return cfg.sigma_sh / cfg.m0 * (m / cfg.m0)**(-cfg.alpha) * G_scaling(Mh, zl, cfg)


def G_scaling(Mh, zl, cfg):
    return 10**(cfg.k1 * np.log10(np.asarray(Mh, float) / 1e13) + cfg.k2 * np.log10(np.asarray(zl, float) + 0.5))


def nfw_props(m, c, zl, zs, cfg):
    """(r_s [kpc], rho_s [Msun/kpc^3], kappa_s), structure frozen at z_infall = z_l + dz_infall."""
    rcr = cc.rho_cr(np.asarray(zl, float) + cfg.dz_infall)
    r200 = (3 * m / (4 * np.pi * 200 * rcr))**(1 / 3)
    r_s = r200 / c
    rho_s = 200 / 3 * c**3 / (np.log(1 + c) - c / (1 + c)) * rcr
    return r_s, rho_s, 2 * r_s * rho_s / cc.sigma_cr(zl, zs)


def gsis_xiE(m, c, zl, zs, cfg):
    """Einstein radius of the collapsed subhalo [kpc] (eq:xi0_gsis, eq:zeta_c)."""
    k = cfg.k_gsis
    r_s, rho_s, _ = nfw_props(m, c, zl, zs, cfg)
    zeta = cfg.f_zeta * rho_s * r_s**(k + 1)
    return (2 * beta_k(k) / (2 - k) * zeta / cc.sigma_cr(zl, zs))**(1 / k)
