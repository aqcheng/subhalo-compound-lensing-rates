"""SIS host lenses drawn from the Bernardi et al. (2010) 'All' velocity dispersion function, as used by
Oguri (2018): phi(sigma) = phi* (sigma/sigma*)^alpha exp[-(sigma/sigma*)^beta] beta/Gamma(alpha/beta)/sigma,
non-evolving in comoving units. sigma_SIS = sigma.
"""
import numpy as np
from scipy.special import gamma as Gamma_fn

from . import cosmo as cc


class VDF:
    def __init__(self, cfg):
        self.phi_star = cfg.vdf_phi_star * (cc.H / 0.7)**3          # Mpc^-3
        self.s_star, self.a, self.b = cfg.vdf_sigma_star, cfg.vdf_alpha, cfg.vdf_beta

    def __call__(self, s):
        """dn/dsigma [Mpc^-3 (km/s)^-1]."""
        x = np.asarray(s, float) / self.s_star
        return self.phi_star * x**self.a * np.exp(-x**self.b) * self.b / Gamma_fn(self.a / self.b) / np.asarray(s, float)

    def moment(self, p):
        """int phi sigma^p dsigma [Mpc^-3 (km/s)^p]."""
        return self.phi_star * self.s_star**p * Gamma_fn((self.a + p) / self.b) / Gamma_fn(self.a / self.b)


def theta_E(s, zl, zs):
    """SIS Einstein angle [rad] (eq:SIS_Einstein)."""
    return 4 * np.pi * (np.asarray(s, float) / cc.C_KMS)**2 * cc.D_A12(zl, zs) / cc.D_A(zs)


def Mvir_of_sigma(s, zl):
    """SIS virial mass [Msun] at z_l (Bryan & Norman 1998): mean density Delta_c(z_l) rho_cr(z_l) inside r_vir,
    M = 4 sigma^3 / (G H(z_l) sqrt(Delta_c)). (Variant; the default host mass is M_200c.)"""
    return 4 * np.asarray(s, float)**3 / (cc.G_KPC * cc.H_kms_kpc(zl) * np.sqrt(cc.Delta_vir(zl)))


def sigma_of_Mvir(M, zl):
    return (cc.G_KPC * cc.H_kms_kpc(zl) * np.sqrt(cc.Delta_vir(zl)) * np.asarray(M, float) / 4)**(1 / 3)




def M200_of_sigma(s, zl):
    """SIS M_200c [Msun] at z_l: M = 2 sqrt2 sigma^3 / (10 G H(z_l))."""
    return 2 * np.sqrt(2) * np.asarray(s, float)**3 / (10 * cc.G_KPC * cc.H_kms_kpc(zl))


def sigma_of_M200(M, zl):
    return (10 * cc.G_KPC * cc.H_kms_kpc(zl) * np.asarray(M, float) / (2 * np.sqrt(2)))**(1 / 3)


# host mass M_h used in G(M_h, z_l): M_200c (eq:Mvir_sigma with Delta_c = 200). Mvir_of_sigma is kept as a variant.
M_host_of_sigma, sigma_of_M_host = M200_of_sigma, sigma_of_M200


def dtau_dzl(vdf, zl, zs):
    """Differential SIS optical depth d tau_SL / d z_l (all sigma)."""
    pref = np.pi * (4 * np.pi / cc.C_KMS**2)**2 * (cc.D_A12(zl, zs) / cc.D_A(zs))**2
    return cc.dVc_dz_sr(zl) * vdf.moment(4) * pref


def dtau_dzl_dsigma(vdf, s, zl, zs):
    """d^2 tau_SL / dz_l dsigma."""
    return cc.dVc_dz_sr(zl) * vdf(s) * np.pi * theta_E(s, zl, zs)**2


def dtau_dzl_dlnM(vdf, M, zl, zs):
    """d^2 tau_SL / dz_l dln M_h at fixed host mass (M_200c) (sigma = sigma(M, z_l); dln sigma/dln M = 1/3)."""
    s = sigma_of_M_host(M, zl)
    return dtau_dzl_dsigma(vdf, s, zl, zs) * s / 3
