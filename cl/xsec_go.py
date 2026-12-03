"""Geometric-optics cross sections: source-plane area inside the outermost induced caustic.

eq:A_caustic, in units of xi_0^2 (r_s^2 for NFW, xi_E^2 for gSIS). Coordinates (t, r) are the host's
tangential/radial axes; phi is measured from the t axis. Host: Gamma_h = diag(1/u, 0) (SIS).
"""
import numpy as np
from scipy.optimize import brentq
from scipy.special import i0
from scipy.interpolate import RegularGridInterpolator

from .lensfuncs import h_nfw, f_nfw, half_axes, kbar_roots, phi_star

NFW_SHAPE = np.pi * i0(1) / 2          # astroid area / (y_t^c y_r^c) for x(phi) = ell e^{-cos^2 phi}


def _phi_grid(n, a=0.0, b=np.pi / 2):
    s = np.linspace(0, 1, n)
    return a + (b - a) * (1 - np.cos(np.pi * s)) / 2          # clustered at both ends (cusps)


def _shoelace_open(yt, yr):
    """int y_r dy_t along an open path (trapezoid)."""
    return np.sum(0.5 * (yr[1:] + yr[:-1]) * np.diff(yt))


# ---------------------------------------------------------------- NFW
def nfw_caustic_extent(delta, ks):
    """(y_t^c, y_r^c): caustic half-widths [r_s] from the exact axis crossings."""
    delta = np.asarray(delta, float); ks = np.asarray(ks, float)
    lr, lt = half_axes(delta / ks)
    ok = lt > 1e-300                             # ell_t underflows for delta/kappa_s >~ 700: area is 0
    lts = np.where(ok, lt, 1.0)
    with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
        yt = np.where(ok, np.abs(delta - ks * h_nfw(lts)) * lts, 0.0)
    yr = (1 - delta) * lr                        # kappabar(ell_r) = delta
    return yt, yr


def area_nfw_approx(delta, ks):
    """(pi I0(1)/2) y_t^c y_r^c  (= eq:sigma_rect_NFW when ell << 1) [r_s^2]."""
    yt, yr = nfw_caustic_extent(delta, ks)
    return NFW_SHAPE * yt * yr


def area_nfw_exact(delta, ks, nphi=301):
    """Exact caustic area by tracing the critical curve [r_s^2]."""
    u = 1 / (1 - delta)
    lr, lt = half_axes(np.array([delta / ks]))
    lo, hi = np.log(lt[0]), np.log(lr[0])

    def cos2(lx):
        x = np.atleast_1d(np.exp(lx))
        kb = ks * h_nfw(x)
        xkbp = 2 * ks * (f_nfw(x) - h_nfw(x))
        return float((u * (1 - kb - 1 / u) * ((1 - kb) / xkbp - 1))[0])

    phis = _phi_grid(nphi)
    lx = np.empty(nphi); lx[0], lx[-1] = lo, hi
    for i in range(1, nphi - 1):
        c2 = np.cos(phis[i])**2
        g = lambda v: cos2(v) - c2
        a, b = lo + 1e-12, hi - 1e-12
        ga, gb = g(a), g(b)
        lx[i] = brentq(g, a, b, xtol=1e-14) if ga * gb < 0 else np.nan
    ok = np.isfinite(lx)
    x = np.exp(lx[ok]); p = phis[ok]
    kb = ks * h_nfw(x)
    yt = (delta - kb) * x * np.cos(p)
    yr = (1 - kb) * x * np.sin(p)
    return 4 * abs(_shoelace_open(yt, yr))


# ---------------------------------------------------------------- NFW saddle: outer critical curve (two lobes on the t axis)
# Critical curve (eq:NFW_detA_smallx with D = 2(kbar - kappa) instead of its small-x value kappa_s), solved for phi:
#     cos^2 phi = g(x) = u (kbar - lambda_t)(1 - ks q)/D,    q = 2f - h,  lambda_t = 1 - 1/u = -1/|mu_h| (saddle).
# g = 1 on the t axis at kbar = 1 (isolated x_E, inner curve) or ks q(x) = lambda_t (the rho crossing). q < 0 only beyond
# X_Q = 1.318 r_s, with minimum Q_MIN = -0.0458 at x = 2.81 r_s, so the outer curve exists iff |mu_h| ks |Q_MIN| > 1, i.e.
# |mu_h| > 21.8/ks (eq:NFW_crit_root_t is its small-x form, which does not apply here: the roots sit at x >~ 1.3 r_s).
# It is two lobes x in [x_1, x_2] (ks q(x_{1,2}) = lambda_t) about +-t, for |cos phi| >= sqrt(g_min). Validated against
# image counting to <= 1% (tests/test_validation.py).
from scipy.optimize import minimize_scalar as _minsc
from .lensfuncs import q_nfw as _q_nfw

_r = _minsc(lambda lx: _q_nfw(np.array([np.exp(lx)]))[0], bounds=(0.0, 3.0), method='bounded', options=dict(xatol=1e-12))
LX_QMIN, Q_MIN = float(_r.x), float(_r.fun)          # ln x = ln 2.809, q = -0.04582


def nfw_sad_s(y, ks):
    """s = ln(|mu_h| ks |Q_MIN|) of a saddle image at y = 1 - u (|mu_h| = (1-y)/y); the outer curve exists iff s > 0."""
    y = np.asarray(y, float)
    with np.errstate(divide='ignore'):
        return np.log((1 - y) / y * np.asarray(ks, float) * -Q_MIN)


def nfw_sad_outer(y, ks, nphi=801, curve=False):
    """(A [r_s^2], x_1, x_2, g_min) of the outer saddle caustics (both lobes); A = 0 (and NaNs) if absent.
    curve=True appends (x_t, x_r, y_t, y_r) of the upper half of the lobe at +x_t (critical curve, caustic)."""
    u = 1 - y
    lam = 1 - 1 / u
    if ks * -Q_MIN <= -lam:
        return 0.0, np.nan, np.nan, np.nan
    def gfun(lx):
        x = np.atleast_1d(np.exp(lx))
        kb, kap = ks * h_nfw(x), ks * f_nfw(x)
        return float((u * (kb - lam) * (1 - (2 * kap - kb)) / (2 * (kb - kap)))[0])
    fq = lambda lx: ks * _q_nfw(np.array([np.exp(lx)]))[0] - lam
    l1 = brentq(fq, np.log(X_Q_LO), LX_QMIN, xtol=1e-14)
    hi = LX_QMIN + 1.0
    while fq(hi) < 0:
        hi += 1.0
    l2 = brentq(fq, LX_QMIN, hi, xtol=1e-14)
    r = _minsc(gfun, bounds=(l1, l2), method='bounded', options=dict(xatol=1e-12))
    lm, gmin = float(r.x), float(r.fun)
    if gmin >= 1:
        return 0.0, np.exp(l1), np.exp(l2), gmin
    p = _phi_grid(nphi, 0.0, np.arccos(np.sqrt(gmin)))
    c2 = np.cos(p)**2
    lo, hi_ = np.empty(nphi), np.empty(nphi)
    lo[0], hi_[0], lo[-1], hi_[-1] = l1, l2, lm, lm

    def root(c, a, b):                      # a or b may be the (numerical) minimum: no bracket within its tolerance
        fa, fb = gfun(a) - c, gfun(b) - c
        return brentq(lambda v: gfun(v) - c, a, b, xtol=1e-14) if fa * fb < 0 else lm
    for i in range(1, nphi - 1):
        lo[i] = root(c2[i], l1, lm)
        hi_[i] = root(c2[i], lm, l2)
    lx = np.concatenate([lo, hi_[::-1]]); pp = np.concatenate([p, p[::-1]])   # out along x_-, back along x_+
    x = np.exp(lx)
    kb = ks * h_nfw(x)
    yt = (lam - kb) * x * np.cos(pp)
    yr = (1 - kb) * x * np.sin(pp)
    out = (4 * abs(_shoelace_open(yt, yr)), np.exp(l1), np.exp(l2), gmin)      # 2 (mirror in phi) x 2 lobes
    return out + ((x * np.cos(pp), x * np.sin(pp), yt, yr),) if curve else out


X_Q_LO = 1.0                                          # q > 0 below X_Q = 1.318: x_1 is bracketed by [1, x_qmin]


def area_nfw_sad(y, ks, nphi=801):
    """Outer saddle caustic area [r_s^2] (0 if |mu_h| ks |Q_MIN| <= 1)."""
    return nfw_sad_outer(y, ks, nphi)[0]


class NFWSadTable:
    """A_sad(y, ks) = ks exp(T(s, log10 ks)), s = nfw_sad_s(y, ks); 0 for s <= 0. T is tabulated in (ln s, log10 ks)
    (A/ks depends on s up to O(ks) corrections) and extrapolated linearly in ln s below the first node (A ~ s^p)."""

    def __init__(self, ls, lk, T):
        from scipy.interpolate import RegularGridInterpolator as RGI
        self.ls, self.lk, self.T = ls, lk, T
        self._f = RGI((ls, lk), T, bounds_error=False, fill_value=None)

    def __call__(self, y, ks):
        y, ks = np.broadcast_arrays(np.asarray(y, float), np.asarray(ks, float))
        s = nfw_sad_s(y, ks)
        ok = s > 0
        out = np.zeros(y.shape)
        if ok.any():
            lsv = np.log(s[ok])
            lkv = np.clip(np.log10(ks[ok]), self.lk[0], self.lk[-1])
            T = self._f(np.stack([np.minimum(lsv, self.ls[-1]), lkv], -1))
            out[ok] = ks[ok] * np.exp(T)
        return out


def _sad_cell(args):
    ls, lk = args
    ks = 10**lk
    s = np.exp(ls)
    mu = np.exp(s) / (ks * -Q_MIN)
    try:
        A = area_nfw_sad(1 / (mu + 1), ks)
    except Exception:
        return np.nan
    return np.log(A / ks) if A > 0 else np.nan


def build_nfw_sad_table(ks_range, nproc=48):
    """Table arrays (keys nfw_sad_ls, nfw_sad_lk, nfw_sad_T) for NFWSadTable."""
    from multiprocessing import Pool
    # kappa_s clipped like the minimum-image ratio table (cl/tables.py): above ~1 (extreme c tail) A/ks is held fixed; the
    # isolated Einstein radius stays inside the lobes (ks h(X_Q) < 1) up to ks = 2.1
    ls = np.linspace(np.log(1e-4), np.log(12.0), 60)
    lk = np.linspace(np.log10(max(ks_range[0], 1e-4)) - 0.1, np.log10(min(ks_range[1], 0.9)) + 0.1, 24)
    with Pool(nproc) as p:
        T = np.array(p.map(_sad_cell, [(a, b) for a in ls for b in lk], chunksize=2)).reshape(ls.size, lk.size)
    from .tables import _fill_nan_nearest
    return dict(nfw_sad_ls=ls, nfw_sad_lk=lk, nfw_sad_T=_fill_nan_nearest(T))


class NFWAreaTable:
    """A_NFW(delta, kappa_s) = approx * ratio(r = delta/kappa_s, kappa_s); ratio -> 1 at large r."""

    def __init__(self, lr_grid=None, lk_grid=None, ratio=None):
        if ratio is None:
            lr_grid = np.linspace(np.log10(0.02), np.log10(40.0), 40)
            lk_grid = np.linspace(-4.5, np.log10(0.6), 26)
            ratio = np.full((lr_grid.size, lk_grid.size), np.nan)
            for i, lr in enumerate(lr_grid):
                for j, lk in enumerate(lk_grid):
                    ks = 10**lk; d = 10**lr * ks
                    if d >= 0.55:                # only u in (1, 2] (delta <= 1/2) is needed
                        continue
                    ex = area_nfw_exact(d, ks)
                    ratio[i, j] = ex / area_nfw_approx(np.array([d]), np.array([ks]))[0]
            # fill unneeded corners by nearest valid value along r
            for j in range(lk_grid.size):
                col = ratio[:, j]; ok = np.isfinite(col)
                if ok.any():
                    ratio[~ok, j] = np.interp(lr_grid[~ok], lr_grid[ok], col[ok])
            ratio[~np.isfinite(ratio)] = 1.0
        self.lr_grid, self.lk_grid, self.ratio = lr_grid, lk_grid, ratio
        self._interp = RegularGridInterpolator((lr_grid, lk_grid), ratio, bounds_error=False, fill_value=None)

    def __call__(self, delta, ks):
        delta, ks = np.broadcast_arrays(np.asarray(delta, float), np.asarray(ks, float))
        lr = np.clip(np.log10(delta / ks), self.lr_grid[0], self.lr_grid[-1])
        lk = np.clip(np.log10(ks), self.lk_grid[0], self.lk_grid[-1])
        rat = self._interp(np.stack([lr.ravel(), lk.ravel()], -1)).reshape(lr.shape)
        rat = np.where(np.log10(delta / ks) > self.lr_grid[-1], 1.0, rat)
        return area_nfw_approx(delta, ks) * rat

    def state(self):
        return dict(lr_grid=self.lr_grid, lk_grid=self.lk_grid, ratio=self.ratio)


# ---------------------------------------------------------------- gSIS
def area_gsis_min(u, k, nphi=4001):
    """Minimum macro-image (u > 1): eq:sigma_min_gsis with stable roots [xi_E^2]."""
    p = _phi_grid(nphi)
    kp = kbar_roots(np.cos(p)**2, u, k)[1]
    x = kp**(-1 / k)
    yt = (1 - 1 / u - kp) * x * np.cos(p)
    yr = (1 - kp) * x * np.sin(p)
    return 4 * abs(_shoelace_open(yt, yr))


def area_gsis_sad(u, k, nphi=4001):
    """Saddle macro-image (u < 1): both lobes' caustics, exact trace [xi_E^2]."""
    ps = phi_star(u, k)
    if ps <= 1e-12:
        return 0.0
    p = _phi_grid(nphi, 0.0, ps)
    km, kp = kbar_roots(np.cos(p)**2, u, k)
    out = []
    for kb, pp in ((km, p), (kp[::-1], p[::-1])):        # out along one root, back along the other
        x = kb**(-1 / k)
        out.append(((1 - 1 / u - kb) * x * np.cos(pp), (1 - kb) * x * np.sin(pp)))
    yt = np.concatenate([out[0][0], out[1][0]]); yr = np.concatenate([out[0][1], out[1][1]])
    return 4 * abs(_shoelace_open(yt, yr))                 # 2 (mirror in phi) x 2 lobes


def area_gsis_sad_deltoid(u, k):
    """eq:A_saddle_deltoid (draft approximation), for comparison."""
    xt = ((1 - u) / (u * (k - 1)))**(-1 / k)
    yrs = np.sqrt(u * (k - 1) / k) * (np.sqrt(xt) - 1)**2 * xt**(-1 / (2 * k))
    yts = k * ((1 - u) / (u * (k - 1)))**(1 - 1 / k)
    return 16 * np.pi / (27 * np.sqrt(3)) * abs(yrs) * (1 / u - abs(yts))


# ---------------------------------------------------------------- brute force (tests only)
def area_bruteforce(lens_kbar, u, box, n=3000, nbin=600, xc=0.0):
    """Source-plane area with >= 2 more images than outside, from |det A|-weighted image-plane sampling.

    lens_kbar(x) -> kappabar(x) of the subhalo. Images with |x| < xc (central images) are dropped.
    Returns the area of the region where the image count exceeds that far away by >= 1.5.
    """
    g = np.linspace(-box, box, n); X, Y = np.meshgrid(g, g, indexing='ij')   # X = x_t, Y = x_r
    R = np.hypot(X, Y)
    kb = lens_kbar(R)
    yt = (1 - 1 / u) * X - kb * X
    yr = Y - kb * Y
    dx = g[1] - g[0]
    J = np.abs(np.gradient(yt, dx, axis=0) * np.gradient(yr, dx, axis=1)
               - np.gradient(yt, dx, axis=1) * np.gradient(yr, dx, axis=0))
    keep = (R > xc) & (R < 0.95 * box)
    ext = 0.6 * max(np.abs(yt[keep]).max(), 1e-30)
    exr = 0.6 * max(np.abs(yr[keep]).max(), 1e-30)
    H, ex, ey = np.histogram2d(yt[keep], yr[keep], bins=nbin, range=[[-ext, ext], [-exr, exr]],
                               weights=J[keep] * dx * dx)
    cell = (ex[1] - ex[0]) * (ey[1] - ey[0])
    N = H / cell
    base = np.median(N[N > 0])
    return np.sum(N > base + 1.5) * cell
