"""Compound (quadrupole) lens maps for the compound_caustics figures (scripts/compound_caustics.py).

Lens equation (eq:quadrupole_lens_eq), tangential
axis t = x_1, radial axis r = x_2, SIS host:
    y = diag(a1, 1) x - kbar(|x|) x,    a1 = 1 - 1/u = 1/mu_h (signed),
    minimum: u = |mu_h|/(|mu_h| - 1), a1 = +1/|mu_h|;   saddle: u = |mu_h|/(|mu_h| + 1), a1 = -1/|mu_h|.
Jacobian  A = diag(a1, 1) - kbar I - 2 (kappa - kbar) n n^T,  n = x/|x|.
Image plane: |mu_sh| = |mu/mu_h| = |a1 / det A|. Source plane: sum over images of |mu_i| / |mu_h| (adaptive inverse ray
shooting). A `lens` maps r (subhalo units) -> (kbar, kappa); `ell` is the length unit of the panels (in subhalo units).
"""
import numpy as np
import contourpy
from scipy.optimize import brentq

from . import subhalo, hosts, cosmo as cc
from .lensfuncs import f_nfw, h_nfw, half_axes


def nfw_lens(ks):
    """r in units of r_s -> (kbar, kappa)."""
    return lambda r: (ks * h_nfw(r), ks * f_nfw(r))


def gsis_lens(k):
    """r in units of xi_E -> (kbar, kappa)."""
    return lambda r: (r**(-k), (2 - k) / 2 * r**(-k))


def setup(cfg, mu_h=5.0, m=1e9, ks=None, Mh=1e12, zl=0.5, zs=2.0, k=1.19, cbar=None):
    """Subhalo (mass m, or the mass with NFW kappa_s = ks at the median c), its collapsed gSIS counterpart and the
    length units of the panels: ell_r of the minimum-image induced critical curves, the NFW saddle radial CC ell_r^s,
    the isolated tangential CC x_T, and the outer gSIS saddle-lobe crossing. Also the quadrupole-validity numbers."""
    cbar = cbar or subhalo.CBar()
    mu = abs(mu_h)
    u_min, u_sad = mu / (mu - 1), mu / (mu + 1)
    a1_min, a1_sad = 1 / mu, -1 / mu                               # 1 - 1/u
    z_inf = zl + cfg.dz_infall
    ks_of = lambda m_: float(subhalo.nfw_props(m_, float(cbar(m_, z_inf)), zl, zs, cfg)[2])
    m_sh = m if ks is None else 10**brentq(lambda lm: ks_of(10**lm) - ks, 4.0, 11.4, xtol=1e-6)
    c = float(cbar(m_sh, z_inf))
    r_s, _, ks = (float(v) for v in subhalo.nfw_props(m_sh, c, zl, zs, cfg))
    xiE = float(subhalo.gsis_xiE(m_sh, c, zl, zs, cfg))
    xiE_h = float(hosts.theta_E(hosts.sigma_of_M200(Mh, zl), zl, zs) * cc.D_A(zl)) * 1e3   # D_A in Mpc -> kpc
    ell_nfw = float(half_axes(np.array([a1_min / ks]))[0][0])    # h(ell_r) = delta/kappa_s
    _lx = lambda F_: np.exp(brentq(lambda lx: F_(np.exp(lx)), -600.0, 10.0))
    x_T_nfw = _lx(lambda x: ks * h_nfw(np.array([x]))[0] - 1)                                       # isolated tangential CC
    ell_nfw_sad = _lx(lambda x: 1 - 2 * ks * f_nfw(np.array([x]))[0] + ks * h_nfw(np.array([x]))[0])   # radial CC, r-axis
    ell_gsis = a1_min**(-1 / k)                                   # (1 - 1/u)^(-1/k)
    ell_gsis_sad = max(1.0, ((1 - u_sad) / (u_sad * (k - 1)))**(-1 / k))   # outer saddle-lobe crossing (eq:gSIS_saddle_xt)
    return dict(mu=mu, u_min=u_min, u_sad=u_sad, a1_min=a1_min, a1_sad=a1_sad, m_sh=m_sh, c=c, r_s=r_s, ks=ks, xiE=xiE,
                xiE_h=xiE_h, k=k, ell_nfw=ell_nfw, x_T_nfw=x_T_nfw, ell_nfw_sad=ell_nfw_sad, ell_gsis=ell_gsis,
                ell_gsis_sad=ell_gsis_sad)


def jac(X1, X2, lens, ell, a1):
    """(y1, y2, det A) at image-plane points X (units of ell)."""
    x1, x2 = np.asarray(X1, float) * ell, np.asarray(X2, float) * ell
    r = np.hypot(x1, x2)
    kb, ka = lens(r.ravel())
    kb, ka = kb.reshape(r.shape), ka.reshape(r.shape)
    n1, n2 = x1 / r, x2 / r
    g = 2 * (ka - kb)
    det = (a1 - kb - g * n1**2) * (1 - kb - g * n2**2) - (g * n1 * n2)**2
    return (a1 - kb) * x1 / ell, (1 - kb) * x2 / ell, det


def caustic_lines(lens, ell, a1, c0, L, n=1601):
    """Critical-curve polylines in the image-plane window c0 +- L and their source-plane images (det A = 0)."""
    g1 = c0[0] + np.linspace(-L, L, n) + 0.37 * (2 * L / (n - 1))   # offset avoids r = 0
    g2 = c0[1] + np.linspace(-L, L, n) + 0.37 * (2 * L / (n - 1))
    X1, X2 = np.meshgrid(g1, g2)
    det = jac(X1, X2, lens, ell, a1)[2]
    cc_ = [s for s in contourpy.contour_generator(X1, X2, det).lines(0.0) if len(s) > 4]
    return cc_, [np.stack(jac(s[:, 0], s[:, 1], lens, ell, a1)[:2], -1) for s in cc_]


def ray_box(lens, ell, a1, ylim):
    """Image-plane half-widths holding every image of |y| < ylim. The NFW cusp keeps a1 - kbar small out to many
    ell_r, so find where |y| first exceeds 1.3 ylim along each axis (|y| is monotone there)."""
    xs = np.geomspace(ylim, 1e4 * ylim, 4000)
    z = np.full_like(xs, 1e-9)
    bt = xs[np.argmax(np.abs(jac(xs, z, lens, ell, a1)[0]) > 1.3 * ylim)]
    br = xs[np.argmax(np.abs(jac(z, xs, lens, ell, a1)[1]) > 1.3 * ylim)]
    return max(1.6 * ylim, 1.2 * bt), max(1.6 * ylim, 1.2 * br)


def source_map(lens, ell, a1, c0, half, nsrc=360, target=300, batch=4_000_000, log=print):
    """Sum_i |mu_i| / |mu_h| on the source window c0 +- half (scalar or (h_t, h_r)), by adaptive inverse ray
    shooting: coarse image-plane cells whose (padded) source-plane footprint touches the window are subdivided into
    m x m rays."""
    h1, h2 = (half, half) if np.isscalar(half) else half
    xbox = ray_box(lens, ell, a1, max(abs(c0[0]) + h1, abs(c0[1]) + h2))
    cell = 0.02                                     # coarse cell; only the subdivision m adapts to the window
    nc1, nc2 = int(np.ceil(2 * xbox[0] / cell)), int(np.ceil(2 * xbox[1] / cell))
    e1 = np.linspace(-xbox[0], xbox[0], nc1 + 1) + 1e-7
    e2 = np.linspace(-xbox[1], xbox[1], nc2 + 1) + 1e-7
    d1, d2 = e1[1] - e1[0], e2[1] - e2[0]
    Y1, Y2, _ = jac(*np.meshgrid(e1, e2), lens, ell, a1)
    dy1, dy2 = 2 * h1 / nsrc, 2 * h2 / nsrc

    def footprint(Y):
        q = np.stack([Y[:-1, :-1], Y[1:, :-1], Y[:-1, 1:], Y[1:, 1:]])
        lo, hi = q.min(0), q.max(0)
        pad = 0.5 * (hi - lo)
        return lo - pad, hi + pad
    lo1, hi1 = footprint(Y1)
    lo2, hi2 = footprint(Y2)
    sel = (hi1 > c0[0] - h1 - dy1) & (lo1 < c0[0] + h1 + dy1) & (hi2 > c0[1] - h2 - dy2) & (lo2 < c0[1] + h2 + dy2)
    j_c, i_c = np.nonzero(sel)
    m = int(np.clip(np.ceil(np.sqrt(target * d1 * d2 * abs(a1) / (dy1 * dy2))), 2, 2000))   # ~target rays at |mu| = |mu_h|
    sub = (np.arange(m) + 0.5) / m
    s1, s2 = (a_.ravel() for a_ in np.meshgrid(sub * d1, sub * d2))
    H = np.zeros(nsrc * nsrc)
    per = max(1, batch // (m * m))
    for b in range(0, len(i_c), per):
        X1 = (e1[i_c[b:b + per], None] + s1[None]).ravel()
        X2 = (e2[j_c[b:b + per], None] + s2[None]).ravel()
        y1, y2, _ = jac(X1, X2, lens, ell, a1)
        i = np.floor((y1 - c0[0] + h1) / dy1).astype(np.int64)
        j = np.floor((y2 - c0[1] + h2) / dy2).astype(np.int64)
        ok = (i >= 0) & (i < nsrc) & (j >= 0) & (j < nsrc)
        H += np.bincount(j[ok] * nsrc + i[ok], minlength=nsrc * nsrc)
    log(f'  source window ({c0[0]:.3g}, {c0[1]:.3g}) +- ({h1:.3g}, {h2:.3g}): ray box {xbox[0]:.3g} x {xbox[1]:.3g}, '
          f'{len(i_c)} of {nc1 * nc2} cells x {m}^2 rays = {len(i_c) * m * m:.2g}')
    return H.reshape(nsrc, nsrc) * (d1 * d2 / m**2) / (dy1 * dy2) * abs(a1)


def mu_image(lens, ell, a1, c0, L, n):
    g1 = c0[0] + np.linspace(-L, L, n) + 0.31 * 2 * L / (n - 1)
    g2 = c0[1] + np.linspace(-L, L, n) + 0.31 * 2 * L / (n - 1)
    X1, X2 = np.meshgrid(g1, g2)
    with np.errstate(divide='ignore'):
        return g1, g2, np.abs(a1 / jac(X1, X2, lens, ell, a1)[2])
