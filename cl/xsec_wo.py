"""Wave-optics cross section <A^src_WO>_rho (app:geo_vs_wave), ported from wo_geo_vs_wave.ipynb §§3-8b.

Everything is dimensionless: lengths in units of the subhalo scale xi_0 (r_s for NFW, xi_E for gSIS),
and the geometry enters only through w0 = (xi_0 / xi_F(f0))^2. Areas are returned in units of xi_0^2.
Changes from the notebook: (1) the NFW induced-critical-curve crossing ell_r used for the resolvedness
test and the x-grid range is the exact inversion (half_axes) rather than the cusp formula 2e^{-1/2-delta/ks}
-- identical except within ~kappa_s of the host critical curve; (2) failures (no bracket) return NaN.
The old lune method (wo_area_avg) treats only the minimum macro-image (u > 1); the current method (wo2_*, WO2) both.
"""
import numpy as np
from scipy.optimize import brentq

from .lensfuncs import half_axes

# ---------------------------------------------------------------- mismatch norms (notebook §3)
FGRID = None


def mismatch_norms(cfg, nf=160):
    """(N_INVF, N_LNF, <f>_W): 1-M^2 per unit amplitude for I = i f0/f and I = ln(f/f0)."""
    global FGRID
    fgrid = np.geomspace(cfg.wf_flow, cfg.wf_fhigh, nf)
    FGRID = fgrid
    import lal, lalsimulation as ls
    df = 0.0625
    q = cfg.wf_q; m1 = cfg.wf_mtot * q / (1 + q); m2 = cfg.wf_mtot / (1 + q)
    hp, hc = ls.SimInspiralChooseFDWaveform(m1 * lal.MSUN_SI, m2 * lal.MSUN_SI, 0, 0, 0, 0, 0, 0, 400e6 * lal.PC_SI,
                                            0, 0, 0, 0, 0, df, cfg.wf_flow - 2, cfg.wf_fhigh + 8, 40.0,
                                            lal.CreateDict(), ls.IMRPhenomD)
    fw = np.arange(hp.data.length) * df
    Hh = np.interp(fgrid, fw, np.abs(hp.data.data))
    S = np.array([ls.SimNoisePSDaLIGOZeroDetHighPower(x) for x in fgrid])
    W = Hh**2 / S * np.gradient(fgrid); W /= W.sum()

    def ext_norm(I):
        B = np.array([np.ones_like(fgrid), 1j * np.ones_like(fgrid), 2j * np.pi * fgrid])
        G = np.real(np.einsum('if,jf,f->ij', B.conj(), B, W)); v = np.real(np.einsum('if,f,f->i', B.conj(), I, W))
        R = I - np.linalg.solve(G, v) @ B
        return float(np.sum(W * np.abs(R)**2))
    return ext_norm(1j * cfg.f0 / fgrid), ext_norm(np.log(fgrid / cfg.f0) + 0j), float(np.sum(W * fgrid))


def rho_nodes(cfg):
    """Gauss-Legendre nodes in s = (rho_min/rho)^3 (uniform on (0,1] under p(rho) = 3 rho_min^3/rho^4)."""
    s, ws = np.polynomial.legendre.leggauss(cfg.n_rho)
    s, ws = 0.5 * (s + 1), 0.5 * ws
    return cfg.rho_min * s**(-1 / 3), ws


# ---------------------------------------------------------------- profiles (notebook §4)
def _F(x):
    return np.where(x < 1, np.arccosh(1 / np.minimum(x, 1 - 1e-15)) / np.sqrt(np.abs(1 - x**2) + 1e-300),
                    np.arccos(1 / np.maximum(x, 1 + 1e-15)) / np.sqrt(np.abs(x**2 - 1) + 1e-300))


def h_nb(x):
    x = np.asarray(x, float); out = np.empty_like(x); s = x < 1e-3
    L = np.log(2 / x[s]); out[s] = L - 0.5 + x[s]**2 * (0.75 * L - 7 / 16)
    xl = x[~s]; out[~s] = 2 / xl**2 * (_F(xl) + np.log(xl / 2))
    return out


def Dnfw_over_ks(x):
    x = np.asarray(x, float); out = np.empty_like(x); s = x < 1e-3
    L = np.log(2 / x[s]); out[s] = 1 + x[s]**2 * (13 / 8 - 1.5 * L)
    xl = x[~s]; f = (1 - _F(xl)) / (xl**2 - 1); out[~s] = 2 * (h_nb(xl) - f)
    return out


def profile(model, x, ks, k):
    """kbar, D, D1 = dlnD/dlnx, D2 = dD1/dlnx."""
    x = np.asarray(x, float)
    if model == 'gsis':
        kb = x**(-k); return kb, k * kb, -k * np.ones_like(x), np.zeros_like(x)
    d = 1e-3; lD = lambda y: np.log(Dnfw_over_ks(y))
    return (ks * h_nb(x), ks * Dnfw_over_ks(x), (lD(x * np.exp(d)) - lD(x * np.exp(-d))) / (2 * d),
            (lD(x * np.exp(d)) - 2 * lD(x) + lD(x * np.exp(-d))) / d**2)


def ell_r(model, u, ks, k):
    lam = 1 - 1 / u
    if model == 'nfw':
        return float(half_axes(np.array([lam / ks]))[0][0])
    return lam**(-1 / k)


# ---------------------------------------------------------------- C1 and extents (notebook §5, §8b)
def C1_axis(axis, u, kb, D, D1, D2, x):
    lam = 1 - 1 / u
    A_rho, A_tau = ((lam - kb + D), (1 - kb)) if axis == 't' else ((1 - kb + D), (lam - kb))
    mr, mt = 1 / A_rho, 1 / A_tau
    p3r, p3t = -(D / x) * (1 + D1), -D / x
    p4rr, p4rt, p4tt = (D / x**2) * (1 - D1**2 - D2), (D / x**2) * (1 - D1), -3 * D / x**2
    quart = (p4rr * mr**2 + 2 * p4rt * mr * mt + p4tt * mt**2) / 8
    cub = (9 * mr * (p3r * mr + p3t * mt)**2 + 6 * (p3r**2 * mr**3 + 3 * p3t**2 * mr * mt**2)) / 72
    return quart + cub, np.maximum(np.abs(mr), np.abs(mt)), A_rho * A_tau


def extents_max(model, u, w0, ks, k, aths, n_fail):
    """Axis extents (xi_0 units): detectable (one per threshold), failure region, critical curve."""
    lr0 = ell_r(model, u, ks, k)
    lt0 = float(half_axes(np.array([(1 - 1 / u) / ks]))[1][0]) if model == 'nfw' else 1.0
    Lx = np.sqrt(u / (u - 1) / w0)
    x = np.geomspace(1e-3 * min(lt0, Lx), 1e3 * max(lr0, Lx), 1500)
    if model == 'nfw': x = x[x < 50]
    out = {}
    for ax in ('t', 'r'):
        kb, D, D1, D2 = profile(model, x, ks, k)
        jc = np.where(C1_axis(ax, u, kb, D, D1, D2, x)[2] <= 0)[0].max()
        lo, hi = x[jc], x[min(jc + 1, len(x) - 1)]
        fine = np.linspace(lo * (1 - 2e-3), hi * (1 + 2e-3) + 80 * Lx, 8000)
        xx = np.unique(np.concatenate([x, fine[fine > 0]]))
        if model == 'nfw': xx = xx[xx < 50]
        kb, D, D1, D2 = profile(model, xx, ks, k)
        C1, nmu, detA = C1_axis(ax, u, kb, D, D1, D2, xx)
        eta = nmu / (w0 * xx**2); g = nmu * D
        a = np.abs(C1 / w0)
        outer = lambda m: xx[np.where(m)[0].max()] if m.any() else 0.0
        out[ax] = dict(det=np.array([outer(a >= th) for th in aths]),
                       fail=outer(np.maximum(eta, g**2 * eta) > 1 / n_fail**2), crit=outer(detA <= 0))
    return out


def lune(a1, b1, a2, b2):
    """Area of the axis-aligned ellipse (a1, b1) outside the concentric ellipse (a2, b2) (eq:lune)."""
    if b1 <= b2 and a1 <= a2: return 0.0
    if a1 >= a2 and b1 >= b2: return np.pi * (a1 * b1 - a2 * b2)
    if a1 >= a2: a1, b1, a2, b2 = b1, a1, b2, a2
    phs = np.arctan(np.sqrt((1 / a1**2 - 1 / a2**2) / (1 / b2**2 - 1 / b1**2)))
    S = lambda a, b: a * b * (np.pi / 2 - np.arctan(a / b * np.tan(phs)))
    return 2 * (S(a1, b1) - S(a2, b2))


def areas_wo(model, u, w0, ks, k, aths, n_fail):
    """(A_fail, A_lune(rho)) source-plane, in xi_0^2 (eq:A_WO), for a resolved subhalo."""
    e = extents_max(model, u, w0, ks, k, aths, n_fail)
    lt, lr, lam = e['t']['crit'], e['r']['crit'], 1 - 1 / u
    kb = lambda x: profile(model, np.atleast_1d(x), ks, k)[0][0]
    yct = abs(lam - kb(lt)) * lt
    xst = brentq(lambda x: (lam - kb(x)) * x - yct, lr * (1 + 1e-9), 50 * lr)

    def src(Xt, Xr):
        if Xr <= 0: return 0.0
        kX, DX, _, _ = profile(model, np.atleast_1d(Xr), ks, k)
        return lune(Xt, Xr, xst, lr) * abs(((lam - kX) * (1 - kX + DX))[0])
    Afail = src(e['t']['fail'], e['r']['fail'])
    Alune = np.array([src(Xt, Xr) for Xt, Xr in zip(e['t']['det'], e['r']['det'])])
    return Afail, Alune


def center_mismatch_nfw(ks, w0, u, n_lnf, nit=300):
    """(1-M^2 at rho = 1, ||mu|| ks) for an image at the centre of an unresolved NFW (notebook §7)."""
    lam = 1 - 1 / u
    L = np.sqrt(u / (u - 1) / w0)
    for _ in range(nit):
        K0 = ks * h_nb(np.array([L]))[0]
        if K0 >= lam: return np.nan, np.nan
        mut, mur = 1 / (lam - K0), 1 / (1 - K0)
        Ln = np.sqrt(max(mut, mur) / w0)
        if abs(Ln / L - 1) < 1e-10: break
        L = np.sqrt(L * Ln)
    return (ks * (mut + mur) / 4)**2 * n_lnf, max(mut, mur) * ks


def wo_area_avg(model, u, w0, ks, k, cfg, norms, rho_w):
    """<A^src_WO>_rho in xi_0^2 units: max(A_fail, A_lune(rho)) averaged over p(rho) (eq:A_WO_avg).

    Unresolved (ell_r < L_h): NFW gets a_unres_xiF2 * xi_F^2 = a_unres_xiF2 / w0 if the centre mismatch is
    detectable at rho_born, else 0; gSIS gets 0 (all gSIS subhalos in the SHMF are resolved at f0).
    Returns (area, flag) with flag 1 = resolved, 0 = unresolved, -1 = failure (NaN area).
    """
    n_invf, n_lnf = norms
    rhos, wr = rho_w
    lrL = ell_r(model, u, ks, k) * np.sqrt(w0 * (u - 1) / u)
    if lrL >= 1:
        aths = np.sqrt(1.0 / (rhos**2 * n_invf))
        try:
            Af, Al = areas_wo(model, u, w0, ks, k, aths, cfg.n_fail)
            return float(np.maximum(Al, Af) @ wr), 1
        except Exception:
            return np.nan, -1
    if model == 'gsis':
        return 0.0, 0
    mm, _ = center_mismatch_nfw(ks, w0, u, n_lnf)
    det = np.isfinite(mm) and cfg.rho_born**2 * mm > 1
    return (cfg.a_unres_xiF2 / w0 if det else 0.0), 0


# ==================================================================================================================
# Current method (paper, method v13: app:taylor_validity eq:delta_star, app:wo_unresolved,
# app:wo_xsec eq:A_WO_F), both macro-image branches. The previous method (v12: delta_* = max(X^(1/3), X),
# xbar = 2 x_F/sqrt(ks), gate delta_* > 1, A = 4 Delta^2 A_GO) is not included.
#
# Per subhalo and SNR rho (p(rho) = 3 rho_min^3 / rho^4):
#   ell_c, Lambda_c: crossing of the induced critical curve with the cusp axis (x_r for minima, x_t for saddles)
#     NFW min: ks h(ell_c) = 1/|mu_h| (exact; 'printed': 2 exp(-1/2 - 1/(|mu_h| ks))), NFW sad: ell_c = x_E; Lambda = D(ell_c);
#     gSIS min: ell_c = |mu_h|^(1/k), Lambda = k/|mu_h|; gSIS sad: ell_c = x_E = 1, Lambda = D(1) = k (eq:Lambda_c at the tau
#     crossing)
#   X = (x_F/ell_c)^2 / Lambda_c (x_F = w0^-1/2; called `e` / `le` = ln X below), and (eq:delta_star)
#     ln(1 + delta_*) = (3/2) W_0[(2/3) X^(1/3)]   for X <= e^2   (g_c^2 eta branch)
#                     = (1/2) W_0[2 X]             for X >  e^2   (eta branch; ell_c < x_F/(e sqrt(Lambda_c)))
#     continuous, delta_* = e - 1 at X = e^2. The kernel scale is x_* = ell_c (1 + delta_*).
#   delta_C(rho): extent |x|/ell_c - 1 from the crossing, into the singly imaged side, over which |C^(1)|/w0 >= C_th(rho)
#   Delta(rho) = max(delta_*, delta_C(rho)),  F(Delta) = int_{max(1-Delta,0)}^{1+Delta} s |ln s| ds   (eq:A_WO_F)
#   NFW with delta_* > e - 1 (X > e^2): A_WO(rho) = 8 F(Delta) A_GO if eps >= eps_th(rho) = 1.43/rho, else 0
#     (Born tilt eps = ks Tr(mu_*)/4, mu_*,a = 1/(lambda_h,a - kbar(x_*)); EPS_FOOTNOTE multiplies by the footnote factor
#     [1 + 1/(2 ln(1+delta_*))]^-1, neglected in the paper); the rho average runs over the detectable tail (nodes mapped
#     onto s in (0, s_th], s_th = min[1, (rho_min eps/1.43)^3], weight s_th)
#   otherwise (incl. all gSIS): A_WO(rho) = 8 F(Delta) A_GO
#   A_GO (scale only): NFW min = area_nfw_approx; NFW sad = (pi I0(1)/2) ks x_E^2/(e u); gSIS = exact traces. Evaluated
#     in logs (asymptote (pi I0(1)/2) ks ell_c^2/(e u) where it underflows), since F(delta_*) A_GO stays finite
#     (-> 2 pi I0(1)/e x_F^2/u = 2.9 x_F^2/u) while F and A_GO separately over/underflow for ell_c ~ e^(-1e6).
# Tabulated (cl/tables.py, build_wo2_tables) as
#   L_n  = ln(delta_C(rho_n)/delta_*) at the standard rho nodes, and
#   Lt_n = the same at the tail nodes (NFW only);
#   F is applied after interpolation, so the kink at delta_C = delta_* is not smeared; delta_*, eps, s_th and A_GO are
#   evaluated exactly per subhalo in cl/tau.py.
# NFW is tabulated in (log10 y, log10 ks, log10 X) rather than r_s/xi_F: for ell_c << 1 the NFW profile is scale free
# (kbar = kbar_c - ks ln(x/ell_c), D = ks), the result depends on (y, ks, X) only, and it is evaluated in units of ell_c
# (no underflow for ell_c ~ exp(-1e6)).
# ==================================================================================================================
from scipy.special import lambertw

WO2_METHOD = 'v13'                  # recorded in the tables / tau caches; caches built with another method are rebuilt
LN2 = np.log(2.0)
NFW_ELL = 'exact'                   # NFW ell_c: 'exact' crossing (default) or 'printed' asymptote
LN_ELL_SCALED = np.log(1e-6)        # NFW: below this ell_c, evaluate in the scale-free (series) form
D_MAX = 1e3                         # delta_C scan limit
LE_GATE = 2.0                       # ln X at the branch point of eq:delta_star: delta_* = e - 1 <=> X = e^2
EPS_FOOTNOTE = False                # include the order-unity footnote factor of eq:Fborn_tilt in eps (paper: neglected)


def mu_branch(y, br):
    """(u, |mu_h|) of branch 'min' (u = 1 + y) or 'sad' (u = 1 - y)."""
    y = np.asarray(y, float)
    return (1 + y, (1 + y) / y) if br == 'min' else (1 - y, (1 - y) / y)


def crossing(model, br, y, ks, k, ell=None):
    """(ln ell_c, Lambda_c) [ell_c in xi_0 units], vectorized (eq:delta_star inputs).

    NFW, ell = 'printed': ell_c = 2 exp(-1/2 - lambda/ks), lambda = 1/|mu_h| (min) or 1 (sad), Lambda = ks -- the ell << 1
    asymptote (eq:ellc_NFW_min). ell = 'exact' (default, NFW_ELL): ks h(ell_c) = lambda exactly
    (cl.lensfuncs.half_axes; the x_r cusp of the minimum, the isolated Einstein radius x_E for the saddle) and
    Lambda = D(ell_c) (eq:Lambda_c, tau crossing). The two agree for ell_c << 1; near the host critical curve
    (|u - 1| <~ ks) the asymptote is far off. gSIS: exact either way."""
    y = np.asarray(y, float); ks = np.asarray(ks, float)
    _, mu = mu_branch(y, br)
    if model == 'nfw':
        lam = 1 / mu if br == 'min' else 1.0
        r = lam / ks
        lnl = LN2 - 0.5 - r
        if (ell or NFW_ELL) == 'printed':
            return lnl, ks * np.ones_like(mu)
        from .lensfuncs import _HMAX
        rr = np.minimum(r, _HMAX)
        lnl = np.where(r >= _HMAX, lnl, np.log(half_axes(rr)[0]))
        x = np.exp(np.maximum(lnl, -700.0))
        return lnl, ks * Dnfw_over_ks(np.atleast_1d(x)).reshape(np.shape(x))
    if br == 'min':
        return np.log(mu) / k, k / mu
    return np.zeros_like(mu), k * np.ones_like(mu)              # eq:ellc_gSIS_saddle: ell_c = x_E = 1, Lambda_c = D(1) = k (eq:Lambda_c)


def ln_e(ln_w0, lnl, Lam):
    """ln X, X = (x_F/ell_c)^2/Lambda_c (the argument of eq:delta_star)."""
    return -ln_w0 - 2 * lnl - np.log(Lam)


def w0_exp(L):
    """W_0(e^L) (principal Lambert W), vectorized and overflow-safe."""
    L = np.asarray(L, float)
    out = np.empty(L.shape)
    big = L > 600
    out[~big] = lambertw(np.exp(L[~big])).real
    w = L[big] - np.log(L[big])
    for _ in range(6):                          # w + ln w = L; contraction factor 1/w <= 1/590
        w = L[big] - np.log(w)
    out[big] = w
    return out


def ln1p_dstar(le):
    """ln(1 + delta_*) from le = ln X (eq:delta_star, both branches)."""
    le = np.asarray(le, float)
    b1 = 1.5 * w0_exp(np.log(2 / 3) + np.minimum(le, LE_GATE) / 3)
    b2 = 0.5 * w0_exp(LN2 + np.maximum(le, LE_GATE))
    return np.where(le <= LE_GATE, b1, b2)


def ln_dstar(le):
    """ln delta_* (eq:delta_star); delta_* -> X^(1/3) for X -> 0."""
    le = np.asarray(le, float)
    lp = ln1p_dstar(np.maximum(le, -600.0))
    with np.errstate(divide='ignore'):
        ld = lp + np.log(-np.expm1(-lp))
    return np.where(le < -600.0, le / 3, ld)


def x_star(lnl, le):
    """ln x_* = ln[ell_c (1 + delta_*)], the self-consistent kernel scale (eq:x_star_eta, app:wo_unresolved)."""
    return lnl + ln1p_dstar(le)


def ln_F(ln_d):
    """ln F(Delta), F(Delta) = int_{max(1-Delta,0)}^{1+Delta} s |ln s| ds (eq:A_WO_F), from ln Delta; overflow-safe.
    F = Delta^2 (1 - Delta^2/12 - Delta^4/60 + ...) for Delta << 1; F = 1/2 + b^2 (ln b - 1/2)/2, b = 1 + Delta, for Delta >= 1."""
    ln_d = np.asarray(ln_d, float)
    d = np.exp(np.minimum(ln_d, 0.0))
    lb = np.logaddexp(0.0, ln_d)
    with np.errstate(divide='ignore', invalid='ignore'):
        big = 2 * lb + np.log(0.5 * (lb - 0.5) + 0.5 * np.exp(-2 * lb))
        a, b = 1 - d, 1 + d
        mid = np.log(0.5 + 0.5 * a * a * np.log(np.maximum(a, 1e-300)) - 0.25 * a * a + 0.5 * b * b * np.log(b) - 0.25 * b * b)
        small = 2 * ln_d + np.log1p(-d * d / 12 - d**4 / 60)
    return np.where(ln_d >= 0, big, np.where(d < 1e-2, small, mid))


def born_eps(br, y, ks, ln_w0, lnl=None, Lam=None):
    """Born amplitude tilt eps = ks Tr(mu_*)/4 of an NFW subhalo, mu_*,a = 1/(lambda_h,a - kbar(x_*)),
    x_* = ell_c (1 + delta_*) (app:wo_unresolved, eq:bar_mu; eq:Fborn_tilt). (lnl, Lam) from crossing() if not given."""
    from .lensfuncs import h_nfw
    y = np.asarray(y, float); ks = np.asarray(ks, float)
    if lnl is None:
        lnl, Lam = crossing('nfw', br, y, ks, None)
    u, _ = mu_branch(y, br)
    lam = 1 - 1 / u
    lp = ln1p_dstar(ln_e(ln_w0, lnl, Lam))
    lxs = lnl + lp
    small = lxs < np.log(1e-3)
    xs = np.exp(np.clip(lxs, np.log(1e-3), 300.0))
    kb = np.where(small, ks * (LN2 - 0.5 - lxs), ks * h_nfw(np.atleast_1d(xs)).reshape(np.shape(xs)))
    with np.errstate(divide='ignore'):
        eps = ks / 4 * np.abs(1 / (lam - kb) + 1 / (1 - kb))
        if EPS_FOOTNOTE:
            eps = eps / (1 + 1 / (2 * lp))
    return eps


def s_tail(eps, rho_min, eps_th1):
    """Detectable fraction of p(rho): s_th = min[1, (rho_min eps / eps_th1)^3]."""
    return np.minimum(1.0, (rho_min * np.asarray(eps, float) / eps_th1)**3)


def area_go_scale(model, br, y, ks, k, lnl=None):
    """A_GO used inside the WO formula [xi_0^2] (see header)."""
    from . import xsec_go as go
    y = np.asarray(y, float)
    u, _ = mu_branch(y, br)
    if model == 'nfw':
        ks = np.asarray(ks, float)
        if br == 'min':
            return go.area_nfw_approx(np.broadcast_to(y / (1 + y), ks.shape), ks)
        lnl = crossing('nfw', 'sad', y, ks, k)[0] if lnl is None else lnl
        return go.NFW_SHAPE * ks * np.exp(2 * np.maximum(lnl, -400)) / (np.e * np.maximum(u, 1e-4))
    f = go.area_gsis_min if br == 'min' else go.area_gsis_sad
    return np.array([f(max(uu, 1e-4), k) for uu in np.ravel(u)]).reshape(np.shape(u))


def ln_area_go(model, br, y, ks, lnl, A_go):
    """ln A_GO; for NFW where A_GO underflows, the ell_c << 1 asymptote ln[(pi I0(1)/2) ks ell_c^2/(e u)]."""
    from . import xsec_go as go
    A_go = np.asarray(A_go, float)
    with np.errstate(divide='ignore'):
        lA = np.log(A_go)
    if model != 'nfw':
        return lA
    u, _ = mu_branch(y, br)
    asym = np.log(go.NFW_SHAPE * np.asarray(ks, float) / (np.e * np.maximum(u, 1e-4))) + 2 * np.asarray(lnl, float)
    return np.where(A_go > 1e-250, lA, asym)


def area_from_L(model, le, L, Lt, s_th, lnA, w_nodes):
    """<A_WO>_rho (units of A_GO's) from L (standard nodes) and Lt (tail nodes; NFW) on the last axis (see header)."""
    le = np.asarray(le, float); lnA = np.asarray(lnA, float)
    lds = ln_dstar(le)[..., None]
    with np.errstate(over='ignore', invalid='ignore'):
        A = 8 * (np.exp(ln_F(lds + np.maximum(L, 0.0)) + lnA[..., None]) @ w_nodes)
        if model != 'nfw':
            return A
        At = 8 * np.asarray(s_th, float) * (np.exp(ln_F(lds + np.maximum(Lt, 0.0)) + lnA[..., None]) @ w_nodes)
    return np.where(le > LE_GATE, At, A)


def delta_C(model, br, y, ks, k, ln_w0, aths_list):
    """delta_C for every threshold array in aths_list (thresholds on |C^(1)|/w0); NaN if no crossing is found near
    ell_c, 0 where nothing is detectable."""
    with np.errstate(all='ignore'):
        return _delta_C(model, br, y, ks, k, ln_w0, aths_list)


def _delta_C(model, br, y, ks, k, ln_w0, aths_list):
    u, _ = mu_branch(y, br)
    u = max(u, 1e-4)
    axis = 'r' if br == 'min' else 't'
    lnl = float(np.ravel(crossing(model, br, np.array([y]), np.array([ks]), k)[0])[0])
    scaled = model == 'nfw' and lnl < LN_ELL_SCALED
    if scaled:                                  # x = ell_c t, kbar = kbar_c - ks ln t; C1(x)/w0 = C1_t(t) e Lambda
        kbc = ks * (LN2 - 0.5 - lnl)
        prof = lambda t: (kbc - ks * np.log(t), ks * np.ones_like(t), np.zeros_like(t), np.zeros_like(t))
        targ = lambda t: t
        fac = np.exp(-ln_w0 - 2 * lnl)
        tmax = np.inf
    else:
        ell = np.exp(lnl)
        prof = lambda t: profile(model, ell * t, ks, k)
        targ = lambda t: ell * t
        fac = np.exp(-ln_w0)
        tmax = 50 / ell if model == 'nfw' else np.inf
    par = np.sign(1 - 1 / u)
    det_ax = lambda t: C1_axis(axis, u, *prof(t), targ(t))[2]
    ts = np.geomspace(1 / 3, 3, 3001); dv = det_ax(ts)
    ch = np.where(np.sign(dv[1:]) != np.sign(dv[:-1]))[0]
    if not ch.size:
        return [np.full(len(a), np.nan) for a in aths_list]
    i = ch[np.argmin(np.abs(np.log(ts[ch])))]
    tc = brentq(lambda t: det_ax(np.array([t]))[0], ts[i], ts[i + 1], xtol=1e-15 * ts[i])
    out_side = np.sign(det_ax(np.array([tc * (1 + 1e-6)]))[0]) == par
    d = np.geomspace(1e-7, D_MAX if out_side else 1 - 1e-9, 6000)
    t = tc * (1 + d) if out_side else tc * (1 - d)
    t = t[t < tmax]
    if t.size == 0:                             # crossing beyond the NFW profile range (x >= 50 r_s): no delta_C
        return [np.full(len(a), np.nan) for a in aths_list]
    C1, _, dA = C1_axis(axis, u, *prof(t), targ(t))
    a = np.abs(C1) * fac
    single = np.sign(dA) == par
    res = []
    for aths in aths_list:
        ok = single[None, :] & (a[None, :] >= np.asarray(aths)[:, None])
        first_bad = np.where((~ok).any(1), np.argmin(ok, 1), ok.shape[1])
        j = first_bad - 1
        t0 = tc if (model == 'nfw' and NFW_ELL == 'exact') else 1.0     # extent from the crossing found (exact) or ell_c
        res.append(np.where(j >= 0, np.abs(t[np.maximum(j, 0)] / t0 - 1), 0.0))
    return res


L_FLOOR = -60.0          # ln(delta_C/delta_*) where nothing is detectable (delta_C = 0) or no crossing is found


def wo2_cell(model, br, y, ks, k, ln_w0, norms, s_nodes, w_nodes, rho_min=12.0, mm_thr=1.0):
    """(L, Lt, ln X, eps) for one subhalo: L[n] = ln(delta_C(rho_n)/delta_*) at the standard rho nodes, Lt[n] the same at
    the tail nodes (NFW only, else NaN), both floored at L_FLOOR. norms = (N_INVF, N_LNF)."""
    n_invf, n_lnf = norms
    lnl, Lam = (float(np.ravel(v)[0]) for v in crossing(model, br, np.array([y]), np.array([ks]), k))
    le = float(ln_e(ln_w0, lnl, Lam)); lds = float(ln_dstar(le))
    aths = lambda rhos: np.sqrt(mm_thr / (rhos**2 * n_invf))
    rhos = rho_min * s_nodes**(-1 / 3)
    lists = [aths(rhos)]
    eps = np.nan
    if model == 'nfw':
        eps = float(np.ravel(born_eps(br, np.array([y]), np.array([ks]), ln_w0, np.array([lnl]), np.array([Lam])))[0])
        s_th = float(s_tail(eps, rho_min, np.sqrt(mm_thr / n_lnf)))
        lists.append(aths(rho_min * (max(s_th, 1e-300) * s_nodes)**(-1 / 3)))
    dC = delta_C(model, br, y, ks, k, ln_w0, lists)
    with np.errstate(divide='ignore', invalid='ignore'):
        Ls = [np.maximum(np.log(np.where(np.isfinite(d), d, 0.0)) - lds, L_FLOOR) for d in dC]
    Lt = Ls[1] if model == 'nfw' else np.full(len(s_nodes), np.nan)
    return Ls[0], Lt, le, eps


def wo2_area(model, br, y, ks, k, ln_w0, norms, s_nodes, w_nodes, rho_min=12.0, mm_thr=1.0):
    """(<A_WO>_rho, A_GO) [xi_0^2] for one subhalo, computed directly (no tables)."""
    L, Lt, le, eps = wo2_cell(model, br, y, ks, k, ln_w0, norms, s_nodes, w_nodes, rho_min, mm_thr)
    ya, ka = np.array([y]), np.array([ks])
    lnl = crossing(model, br, ya, ka, k)[0]
    Ago = area_go_scale(model, br, ya, ka, k, lnl if model == 'nfw' else None)
    lnA = ln_area_go(model, br, ya, ka, lnl, Ago)
    s_th = s_tail(eps, rho_min, np.sqrt(mm_thr / norms[1])) if model == 'nfw' else np.nan
    A = area_from_L(model, np.array([le]), L[None], Lt[None], np.array([s_th]), lnA, w_nodes)
    return float(A[0]), float(np.ravel(Ago)[0])


# ---------------------------------------------------------------- tabulated version (tables from cl/tables.py)
class WO2:
    """Interpolators of the tabulated L, Lt; `area(model, br, y, ks, ln_w0)` gives <A_WO>_rho [xi_0^2] per subhalo."""

    def __init__(self, tab, cfg):
        from scipy.interpolate import RegularGridInterpolator as RGI
        self.ell = str(tab.get('wo2_nfw_ell', 'printed'))                # NFW ell_c convention of the tables
        self.method = str(tab.get('wo2_method', 'v12'))
        self.k, self.rho_min, self.mm_thr = cfg.k_gsis, cfg.rho_min, 1.0
        self.n_lnf = float(tab['wo2_norms'][1])
        self.w_nodes = tab['wo2_w_rho']
        self.eps_th1 = np.sqrt(self.mm_thr / self.n_lnf)
        self.ax = {'nfw': (tab['wo2_nfw_ly'], tab['wo2_nfw_lk'], tab['wo2_nfw_le']),
                   'gsis': (tab['wo2_gsis_ly'], tab['wo2_gsis_lw'])}
        self.f = {}
        for br in ('min', 'sad'):
            self.f['nfw', br, 'L'] = RGI(self.ax['nfw'], tab[f'wo2_nfw_{br}_L'])
            self.f['nfw', br, 'Lt'] = RGI(self.ax['nfw'], tab[f'wo2_nfw_{br}_Lt'])
            self.f['gsis', br, 'L'] = RGI(self.ax['gsis'], tab[f'wo2_gsis_{br}_L'])

    def _ev(self, key, cols):
        ax = self.ax[key[0]]
        pts = np.stack([np.clip(np.ravel(c), a[0], a[-1]) for c, a in zip(cols, ax)], -1)
        v = self.f[key](pts)
        return v.reshape(np.shape(cols[0]) + v.shape[1:])

    def area(self, model, br, y, ks, ln_w0, A_go=None):
        """<A_WO>_rho [xi_0^2]; arrays broadcast together. A_go: the WO-formula GO scale if already computed."""
        if self.method != WO2_METHOD:          # raised here, not in __init__ (pool initializers must not raise)
            raise ValueError(f'WO tables were built with method {self.method}, code is {WO2_METHOD}: rebuild them '
                             '(main.py tables)')
        y, ks, ln_w0 = np.broadcast_arrays(np.asarray(y, float), np.asarray(ks, float), np.asarray(ln_w0, float))
        lnl, Lam = crossing(model, br, y, ks, self.k, ell=self.ell)
        le = ln_e(ln_w0, lnl, Lam)
        ly = np.log10(y)
        if A_go is None:
            A_go = area_go_scale(model, br, y, ks, self.k, lnl if model == 'nfw' else None)
        lnA = ln_area_go(model, br, y, ks, lnl, np.broadcast_to(A_go, y.shape))
        if model == 'gsis':
            L = self._ev(('gsis', br, 'L'), (ly, ln_w0 / (2 * np.log(10))))
            return area_from_L('gsis', le, L, None, None, lnA, self.w_nodes)
        cols = (ly, np.log10(ks), le / np.log(10))
        L = self._ev(('nfw', br, 'L'), cols)
        Lt = self._ev(('nfw', br, 'Lt'), cols)
        s_th = s_tail(born_eps(br, y, ks, ln_w0, lnl, Lam), self.rho_min, self.eps_th1)
        return area_from_L('nfw', le, L, Lt, s_th, lnA, self.w_nodes)
