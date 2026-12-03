"""Axisymmetric subhalo lens functions: NFW (xi_0 = r_s) and gSIS (xi_0 = xi_E).

NFW: kappa = kappa_s f(x), kappabar = kappa_s h(x) (sssec:NFW), with the small-x series guard
(F(x) + ln(x/2) cancels catastrophically below x ~ 1e-2). gSIS: kappabar = x^-k (sssec:sidm_profile).
"""
import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import brentq
from scipy.special import gamma as Gamma_fn

XSW = 1e-2
sc = lambda a: float(np.ravel(a)[0])


def calF(x):
    x = np.asarray(x, float); out = np.ones_like(x)
    lo = (x < 1 - 1e-8) & (x >= XSW); hi = x > 1 + 1e-8; tiny = x < XSW
    out[lo] = np.arccosh(1 / x[lo]) / np.sqrt(1 - x[lo]**2)
    out[hi] = np.arccos(1 / x[hi]) / np.sqrt(x[hi]**2 - 1)
    out[tiny] = np.log(2 / x[tiny])
    return out


def f_nfw(x):
    """kappa / kappa_s."""
    x = np.asarray(x, float); out = np.full_like(x, 1 / 3)
    m = (np.abs(x - 1) > 1e-8) & (x >= XSW); tiny = x < XSW
    out[m] = (1 - calF(x[m])) / (x[m]**2 - 1)
    out[tiny] = np.log(2 / x[tiny]) - 1
    return out


def h_nfw(x):
    """kappabar / kappa_s."""
    x = np.asarray(x, float); out = np.empty_like(x)
    m = x >= XSW; tiny = ~m
    out[m] = 2 / x[m]**2 * (calF(x[m]) + np.log(x[m] / 2))
    out[tiny] = np.log(2 / x[tiny]) - 0.5
    return out


def q_nfw(x):
    return 2 * f_nfw(x) - h_nfw(x)


X_Q = brentq(lambda x: sc(q_nfw(np.array([x]))), 1.0, 3.0, xtol=1e-14)

# monotone inverses of h and q (exact, tabulated)
_xh = np.geomspace(1e-14, 1e10, 20000)
_hg = h_nfw(_xh)
_xq = np.unique(np.concatenate([np.geomspace(1e-14, 0.9 * X_Q, 10000),
                                X_Q - np.geomspace(1e-9, 0.1 * X_Q, 10000)]))
_qg = q_nfw(_xq)
_ok = _qg > 1e-12
_xq, _qg = _xq[_ok], _qg[_ok]
assert np.all(np.diff(_hg) < 0) and np.all(np.diff(_qg) < 0)
_inv_h = interp1d(np.log(_hg[::-1]), np.log(_xh[::-1]), bounds_error=False)
_inv_q = interp1d(np.log(_qg[::-1]), np.log(_xq[::-1]), bounds_error=False)
_HMIN, _HMAX, _QMIN, _QMAX = _hg[-1], _hg[0], _qg[-1], _qg[0]


def half_axes(r):
    """(ell_r, ell_t) of the induced critical curve [units of r_s] from r = delta/kappa_s.

    ell_r: h(ell_r) = r (radial-axis cusp); ell_t: q(ell_t) = r (tangential-axis fold).
    Exact inversion, with the asymptotics of eq:ell_NFW beyond the table and saturation at X_Q.
    """
    r = np.asarray(r, float)
    with np.errstate(invalid='ignore'):
        ell_r = np.exp(_inv_h(np.log(np.clip(r, _HMIN, _HMAX))))
        ell_t = np.exp(_inv_q(np.log(np.clip(r, _QMIN, _QMAX))))
    ell_r = np.where(r > _HMAX, 2 * np.exp(-0.5 - r), ell_r)
    ell_t = np.where(r > _QMAX, 2 * np.exp(-1.5 - r), ell_t)
    ell_t = np.where(r < _QMIN, X_Q, ell_t)
    return ell_r, ell_t


# ---- gSIS ----
def beta_k(k):
    return np.sqrt(np.pi) * Gamma_fn(k / 2) / Gamma_fn((k + 1) / 2)


def kbar_roots(c2, u, k):
    """Stable roots (kbar_-, kbar_+) of u(k-1) kbar^2 + B kbar + (1-u) = 0 (eq:crit_quadratic)."""
    A = u * (k - 1)
    B = (k - 1) + u * (2 - k) - k * np.asarray(c2, float)
    C = 1 - u
    q = -0.5 * (B + np.where(B >= 0, 1.0, -1.0) * np.sqrt(np.maximum(B * B - 4 * A * C, 0.0)))
    r1 = q / A
    with np.errstate(divide='ignore', invalid='ignore'):
        r2 = np.where(q != 0, C / np.where(q == 0, 1.0, q), np.inf)
    return np.minimum(r1, r2), np.maximum(r1, r2)


def phi_star(u, k):
    """Largest angle with real saddle-lobe roots."""
    return np.arccos(np.clip((np.sqrt(u) + np.sqrt((k - 1) * (1 - u))) / np.sqrt(k), -1.0, 1.0))
