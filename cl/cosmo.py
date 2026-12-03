"""Background cosmology (Planck18, flat) with fast tabulated distances.

Units: distances in Mpc unless the name says kpc; densities in Msun/kpc^3; Sigma in Msun/kpc^2.
All functions broadcast over numpy arrays and take redshifts explicitly (no global lens state).
"""
import numpy as np
from astropy.cosmology import Planck18 as cosmo
import astropy.units as apu
import astropy.constants as const

H = cosmo.h
C_KMS = const.c.to(apu.km / apu.s).value
G_KPC = const.G.to(apu.kpc * apu.km**2 / apu.s**2 / apu.Msun).value     # kpc km^2 s^-2 Msun^-1
C2_OVER_4PIG = (const.c**2 / (4 * np.pi * const.G)).to(apu.Msun / apu.kpc).value  # Msun/kpc
MPC_KPC = 1e3
T_SUN = (const.G * apu.Msun / const.c**3).to(apu.s).value               # G Msun / c^3 [s]
C_KPC_S = const.c.to(apu.kpc / apu.s).value

assert abs(cosmo.Ok0) < 1e-10, 'tabulated D_A(z1, z2) assumes a flat universe'

_ZT = np.concatenate([np.linspace(0, 0.1, 2001)[:-1], np.linspace(0.1, 20, 40001)])
_DC = cosmo.comoving_distance(_ZT).to(apu.Mpc).value
_EZ = cosmo.efunc(_ZT)
_RHOCR = cosmo.critical_density(_ZT).to(apu.Msun / apu.kpc**3).value
DH = (const.c / cosmo.H0).to(apu.Mpc).value


def comoving_distance(z):
    return np.interp(z, _ZT, _DC)


def D_A(z):
    return comoving_distance(z) / (1 + np.asarray(z, float))


def D_A12(z1, z2):
    """Angular diameter distance from z1 to z2 (flat): (D_C2 - D_C1)/(1+z2)."""
    return (comoving_distance(z2) - comoving_distance(z1)) / (1 + np.asarray(z2, float))


def d_L(z):
    return comoving_distance(z) * (1 + np.asarray(z, float))


def efunc(z):
    return np.interp(z, _ZT, _EZ)


def H_kms_kpc(z):
    """H(z) in km/s/kpc."""
    return cosmo.H0.value / MPC_KPC * efunc(z)


def dVc_dz_sr(z):
    """Comoving volume element per steradian [Mpc^3 / sr]."""
    return DH * comoving_distance(z)**2 / efunc(z)


def Omega_m(z):
    z = np.asarray(z, float)
    return cosmo.Om0 * (1 + z)**3 / efunc(z)**2


def Delta_vir(z):
    """Bryan & Norman (1998) virial overdensity relative to the critical density (flat LCDM):
    Delta_c = 18 pi^2 + 82 x - 39 x^2, x = Omega_m(z) - 1."""
    x = Omega_m(z) - 1
    return 18 * np.pi**2 + 82 * x - 39 * x**2


def rho_cr(z):
    return np.interp(z, _ZT, _RHOCR)


def D_eff(zl, zs):
    """D_l D_ls / D_s [Mpc]."""
    return D_A(zl) * D_A12(zl, zs) / D_A(zs)


def sigma_cr(zl, zs):
    """Critical surface density c^2 D_s / (4 pi G D_l D_ls) [Msun/kpc^2]."""
    return C2_OVER_4PIG / (D_eff(zl, zs) * MPC_KPC)


def xi_F(f, zl, zs):
    """Fresnel scale [D_eff / (2 pi f (1 + z_l))]^(1/2) with c restored [kpc] (eq:xi_F)."""
    return np.sqrt(C_KPC_S * D_eff(zl, zs) * MPC_KPC / (2 * np.pi * f * (1 + np.asarray(zl, float))))
