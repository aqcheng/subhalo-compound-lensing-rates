"""Time-delay scale of subhalo images and its rate-weighted distribution.

**Current definition (paper `eq:delta_t_sh`, heuristic section "Characteristic time delay")**:
Delta t_sh = (1+z_l) xi_0^2 D(ell_c) ell_c^2 / (8 c D_eff),  D = |dkbar/dln x| at ell_c,  kbar(ell_c) = lambda_h,t
(images split by Delta x ~ ell_c along the critical direction; caustic compressed by D, Delta y ~ D ell_c; Delta phi ~ Delta x Delta y).
NFW: D = kappa_s * Dnfw_over_ks(ell_c) (-> kappa_s for ell_c << 1, i.e. kappa_s ell_c^2/4 = the exact Delta phi_0 below);
gSIS: D = k ell_c^-k = k lambda, Delta phi = k lambda^(1-2/k)/8. `TD_DEF = 'Dl2_8'`. The exact Delta phi_0 is also available (`ln_dphi0_nfw`, `dphi0_gsis`, below).

For a source at the centre of the subhalo-induced caustic (y = 0) of the quadrupole compound lens, the delay between
the saddle S = (0, x_s) and the two degenerate minima M = (+-ell_r, 0) is (eq:dphi0_raw)

    Delta phi_0 = x_s^2 / 2 - lambda ell_r^2 / 2 + psi(ell_r) - psi(x_s),   kbar(ell_r) = lambda, kbar(x_s) = 1,

with lambda = lambda_h,t = 1 - 1/u = y / (1 + y) (y = u - 1 > 0), and the physical scale (eq:dt0)

    Delta t_0 = 4 M_Lz Delta phi_0 = (1 + z_l) xi_0^2 Delta phi_0 / (c D_eff)            [s, detector frame].

Scope: **minimum macro-image only** (u > 1) and **GO cross section only** (distinct subhalo images exist only inside
the induced caustic; the WO cross section has a single image and carries no delay, but it does enter the optical depth
tau_total that sets 1 - e^-tau; fiducial cross section cl.deliver.FID = per-subhalo max(A_GO, A_WO)). The saddle macro-image (gSIS only, subdominant) is excluded.

Rate weighting: the rate density of (cell, subhalo) is
    [w_y P L zw](cell) * (1 - e^-tau_tot) / tau_tot * d tau_GO(subhalo),
so the integral of dR/dlog10 Delta t_0 is the GO share of the minimum-image CL rate R_CL^m (FID).
"""
import json
import os

import numpy as np
from multiprocessing import Pool

from . import cosmo as cc
from . import tau as tu
from . import xsec_go as go
from .lensfuncs import XSW, half_axes, h_nfw
from .rates import tau0
from .deliver import Deliver, FID
from .config import stamp_ok

LN10 = np.log(10.0)
TD_EDGES = np.arange(-7.0, 7.0 + 1e-9, 0.05)          # log10(Delta t_0 / s); rev4 dev: weight in -5.2 ... 5.9
HCOMP = ('nfw_go', 'gsis_go')
TD_DEF = 'Dl2_8'                                        # D(ell_c) ell_c^2/8 (eq:delta_t_sh); earlier 'Dl2_4', 'lam_ell2', 'dphi0'
N_SUB = 16                                              # sub-nodes per y cell in the histograms
_LN2 = np.log(2.0)


# ==================================================================== dimensionless delays
def dphi0_gsis(lam, k):
    """eq:dphi0_gsis: k/(2(2-k)) (lambda^(1-2/k) - 1), units of xi_E^2 (k = 1: (1/lambda - 1)/2)."""
    lam = np.asarray(lam, float)
    return k / (2 * (2 - k)) * np.expm1((1 - 2 / k) * np.log(lam))


def Psi_nfw(x):
    """NFW lensing potential / kappa_s (xi_0 = r_s, kappa_s = 2 rho_s r_s / Sigma_cr): Psi'(x) = x h(x), Psi(0) = 0.
    ln^2(x/2) - arccosh^2(1/x) (x < 1), ln^2(x/2) + arccos^2(1/x) (x > 1); series (x^2/2) ln(2/x) below XSW."""
    x = np.asarray(x, float)
    out = np.empty_like(x)
    t = x < XSW; lo = (x >= XSW) & (x < 1); hi = x >= 1
    out[t] = 0.5 * x[t]**2 * np.log(2 / x[t])
    out[lo] = np.log(x[lo] / 2)**2 - np.arccosh(1 / x[lo])**2
    out[hi] = np.log(x[hi] / 2)**2 + np.arccos(1 / x[hi])**2
    return out


def ln_root_h(r):
    """ln x with h(x) = r (exact table inverse; series root ln2 - 1/2 - r where x < XSW, consistent with h_nfw)."""
    r = np.asarray(r, float)
    lser = _LN2 - 0.5 - r
    with np.errstate(divide='ignore', invalid='ignore'):
        lex = np.log(half_axes(np.minimum(r, 50.0))[0])
    return np.where(lser < np.log(XSW), lser, lex)


def ln_dphi0_nfw(lam, ks):
    """ln Delta phi_0 for an NFW subhalo (units of r_s^2), eq:dphi0_raw with the closed-form NFW potential.

    eq:dphi0_raw is stationary in ell_r and x_s, so the tabulated root inversion is ample. Where ell_r < XSW (the
    small-x series regime of h, kbar = kappa_s (ln(2/x) - 1/2)) the expression reduces exactly to
    Delta phi_0 = (kappa_s/4)(ell_r^2 - x_s^2) = (kappa_s/e)(e^{-2 lambda/kappa_s} - e^{-2/kappa_s}), evaluated in logs
    (ell_r can be astronomically small). lambda <= 1/2 here, so ell_r and x_s never approach each other.
    """
    lam, ks = np.broadcast_arrays(np.asarray(lam, float), np.asarray(ks, float))
    ll = ln_root_h(lam / ks)                       # ln ell_r
    ls = ln_root_h(1 / ks)                         # ln x_s
    ser = ll < np.log(XSW)
    out = np.empty(lam.shape)
    out[ser] = np.log(ks[ser] / 4) + 2 * ll[ser] + np.log(-np.expm1(2 * (ls[ser] - ll[ser])))
    e = ~ser
    if e.any():
        l_, s_ = np.exp(ll[e]), np.exp(ls[e])
        d = ks[e] * (Psi_nfw(l_) - Psi_nfw(s_)) - 0.5 * lam[e] * l_**2 + 0.5 * s_**2
        out[e] = np.log(d)
    return out


def dphi0_nfw(lam, ks):
    """Delta phi_0 for an NFW subhalo [r_s^2] (see ln_dphi0_nfw); underflows to 0 for lambda/kappa_s >~ 350."""
    return np.exp(ln_dphi0_nfw(lam, ks))


def dphi0_nfw_quad(lam, ks, n=400):
    """eq:dphi0 by quadrature in ln x (Gauss-Legendre), independent of the closed-form potential (tests)."""
    from scipy.optimize import brentq
    kb = lambda lx: ks * h_nfw(np.array([np.exp(lx)]))[0]
    lo_b = _LN2 - 0.5 - 1 / ks - 5
    lsx = brentq(lambda lx: kb(lx) - 1, lo_b, 30.0, xtol=1e-14)
    lel = brentq(lambda lx: kb(lx) - lam, lsx, 30.0, xtol=1e-14)
    t, w = np.polynomial.legendre.leggauss(n)
    lx = 0.5 * (lel - lsx) * t + 0.5 * (lel + lsx)
    x = np.exp(lx)
    integ = (ks * h_nfw(x) - lam) * x**2
    return 0.5 * (lel - lsx) * np.sum(w * integ) + 0.5 * (1 - lam) * np.exp(2 * lsx)


def dphi0_nfw_table(lr=np.linspace(-2, 3, 101), lk=np.linspace(-3, 1, 41)):
    """Delta phi_0 / [(kappa_s/4)(ell_r^2 - x_s^2)] on (log10(lambda/kappa_s), log10 kappa_s) -> 1 in the series
    regime. Diagnostic only: the pipeline evaluates the closed form directly (it is vectorized and exact)."""
    R, K = np.meshgrid(10**lr, 10**lk, indexing='ij')
    lam = R * K
    ok = lam < 1
    out = np.full(R.shape, np.nan)
    ll, ls = ln_root_h(R[ok]), ln_root_h(1 / K[ok])
    out[ok] = np.exp(ln_dphi0_nfw(lam[ok], K[ok]) - np.log(K[ok] / 4) - 2 * ll - np.log(-np.expm1(2 * (ls - ll))))
    return lr, lk, out


def ln_dphi_sh_gsis(lam, k):
    """ln of the characteristic phase scale lambda ell_r^2 (eq:delta_t_sh), gSIS: ell_r = lambda^(-1/k)."""
    return (1 - 2 / k) * np.log(np.asarray(lam, float))


def ln_dphi_D_nfw(lam, ks):
    """ln[D(ell_c) ell_c^2 / 8] (units of r_s^2), NFW: kappa_s h(ell_c) = lambda, D = kappa_s Dnfw_over_ks(ell_c) (eq:delta_t_sh)."""
    from .xsec_wo import Dnfw_over_ks
    lam, ks = np.broadcast_arrays(np.asarray(lam, float), np.asarray(ks, float))
    lnl = ln_root_h(lam / ks)
    x = np.exp(np.maximum(lnl, -700.0))
    D_ks = np.where(lnl < np.log(1e-3), 1.0, Dnfw_over_ks(np.maximum(x, 1e-300).ravel()).reshape(x.shape))
    return np.log(ks * D_ks / 8) + 2 * lnl


def ln_dphi_D_gsis(lam, k):
    """ln[D(ell_c) ell_c^2 / 8] (units of xi_E^2), gSIS: ell_c = lambda^(-1/k), D = k lambda -> k lambda^(1-2/k)/8."""
    return np.log(k / 8) + (1 - 2 / k) * np.log(np.asarray(lam, float))


def ln_dphi_sh_nfw(lam, ks):
    """ln of lambda ell_r^2 (units of r_s^2), NFW: kbar(ell_r) = kappa_s h(ell_r) = lambda (outer critical curve)."""
    lam, ks = np.broadcast_arrays(np.asarray(lam, float), np.asarray(ks, float))
    return np.log(lam) + 2 * ln_root_h(lam / ks)


def dt_scale(zl, zs):
    """4 M_Lz / xi_0^2 = (1 + z_l) / (c D_eff)  [s / kpc^2]."""
    return (1 + np.asarray(zl, float)) / (cc.D_eff(zl, zs) * cc.MPC_KPC * cc.C_KPC_S)


# ==================================================================== per-(y, t, z_s) histograms
_T = {}


def _init(cfg, grids, cbar_state, tables, nfw_mode, iy, edges, n_sub=1):
    tu._init(cfg, grids, cbar_state, tables, nfw_mode)       # sets tu._S (NFW GO ratio interpolator, cbar, tables)
    _T.update(iy=iy, edges=edges, n_sub=n_sub)


def _deposit(H1, ib, val, wt, nb):
    """Cloud-in-cell deposit of weights wt at fractional bin coordinate val into rows ib of H (shape (n, nb))."""
    j = np.floor(val).astype(int)
    fr = val - j
    j = np.clip(j, 0, nb - 1); j1 = np.clip(j + 1, 0, nb - 1)
    n = H1.shape[0]
    H1 += (np.bincount(ib * nb + j, wt * (1 - fr), n * nb) + np.bincount(ib * nb + j1, wt * fr, n * nb)).reshape(n, nb)


def _subcells(y, iy, n_sub):
    """Sub-nodes (ny, n_sub) of the y cells of nodes iy and their weights (each row sums to 1, ~ y dy)."""
    ly = np.log(y)
    k = np.asarray(iy)
    lo = np.where(k == k[0], ly[k], 0.5 * (ly[np.maximum(k - 1, 0)] + ly[k]))
    hi = np.where(k == k[-1], ly[k], 0.5 * (ly[np.minimum(k + 1, len(y) - 1)] + ly[k]))
    if n_sub <= 1:
        return y[k][:, None], np.ones((len(k), 1))
    t = (np.arange(n_sub) + 0.5) / n_sub
    lys = lo[:, None] + (hi - lo)[:, None] * t[None, :]
    ys = np.exp(lys)
    w = ys**2                                                    # y dy = y^2 dln y, uniform dln y
    return ys, w / w.sum(1, keepdims=True)


def _one_zs(j):
    """Histograms of the GO optical-depth integrand (the I_b integrand of cl/tau.py: SHMF dm x p(c) dc x A xi_0^2,
    before |mu| Sigma_sh G) in log10 Delta t_0, for the minimum image, y nodes iy, all z_l nodes at z_s index j."""
    S, cfg, g, tab = tu._S, tu._S['cfg'], tu._S['grids'], tu._S['tab']
    iy, edges = _T['iy'], _T['edges']
    nb = len(edges) - 1; db = edges[1] - edges[0]
    zs = g.zs[j]
    ny, nt = len(iy), len(g.t)
    # sub-sample each y cell (the delay varies by ~0.1 dex between y nodes for NFW, more than a bin): n_sub nodes
    # uniform in ln y across the cell [geometric midpoints to the neighbours; half cells at the ends], weighted by
    # y dy and normalized per node, so every node keeps its pipeline weight (Deliver) and its sub-cell average
    ys, ws = _subcells(g.y, iy, _T['n_sub'])                     # (ny, n_sub)
    nsub = ys.shape[1]
    yv = ys.ravel()
    shmf_w = g.wlnm * g.m / cfg.m0 * (g.m / cfg.m0)**(-cfg.alpha)
    lam = yv / (1 + yv)                                          # = delta = lambda_h,t
    lyg = np.log(g.y); lAg = np.log(np.maximum(tab['gsis_go_min'], 1e-300))
    Ag_sub = np.exp(np.interp(np.log(yv), lyg, lAg))             # gSIS GO area at the sub-nodes [xi_E^2]
    wsub = ws.ravel()
    H = {c: np.zeros((ny, nt, nb)) for c in HCOMP}
    I = {c: np.zeros((ny, nt)) for c in HCOMP}
    M1 = {c: np.zeros((ny, nt)) for c in HCOMP}                  # first moment: sum w Delta t_0 [s]
    lphi_g = ln_dphi_D_gsis(lam, cfg.k_gsis)                     # (ny,) D ell_c^2/8 [xi_E^2] (eq:delta_t_sh)
    mode = S.get('nfw_mode', 'exact')
    for i in range(nt):
        zl = g.zl[i, j]
        c, r_s, ks, xiE, xiF, wc = tu.population_arrays(cfg, g, S['cbar'], zl, zs)
        sc = dt_scale(zl, zs)
        shp = (ny * nsub,) + ks.shape
        ks3 = np.broadcast_to(ks[None], shp)
        d3 = np.broadcast_to(lam[:, None, None], shp)
        # ---- NFW GO area [kpc^2], mirroring cl/tau.py::_one_zs
        if mode == 'draft':
            u3 = 1 / (1 - d3)
            ell = 2 * np.exp(-0.5 - d3 / ks3)
            A_n = go.NFW_SHAPE * ks3 * ell**2 / (u3 * np.e) * r_s[None]**2
        else:
            lr = np.log10(d3 / ks3)
            rat = S['nfw_go'](np.stack([tu._clip(lr, tab['nfw_go_lr']).ravel(),
                                        tu._clip(np.log10(ks3), tab['nfw_go_lk']).ravel()], -1)).reshape(shp)
            rat = np.where(lr > tab['nfw_go_lr'][-1], 1.0, rat)
            A_n = go.area_nfw_approx(d3, ks3) * (rat if mode == 'exact' else 1.0) * r_s[None]**2
        A_g = Ag_sub[:, None, None] * xiE[None]**2
        w_cm = wc[:, None] * shmf_w[None, :]                      # (nc, nm)
        ldt_n = (ln_dphi_D_nfw(d3, ks3) + np.log(sc * r_s[None]**2)) / LN10   # D ell_c^2/8 [r_s^2] (eq:delta_t_sh)
        ldt_g = (lphi_g[:, None, None] + np.log(sc * xiE[None]**2)) / LN10
        ib = np.broadcast_to((np.arange(ny * nsub) // nsub)[:, None, None], shp).ravel()
        for name, A, ldt in (('nfw_go', A_n, ldt_n), ('gsis_go', A_g, np.broadcast_to(ldt_g, shp))):
            wt = (A * w_cm[None] * wsub[:, None, None]).ravel()
            I[name][:, i] = wt.reshape(ny, -1).sum(1)
            ld = ldt.ravel()
            M1[name][:, i] = (wt * 10**np.minimum(ld, 300)).reshape(ny, -1).sum(1)
            Hi = np.zeros((ny, nb))
            _deposit(Hi, ib, (ld - edges[0]) / db - 0.5, wt, nb)      # bin centres at edges[:-1] + db/2
            H[name][:, i] = Hi
    return j, H, I, M1


def compute_td_hist(cfg, g, cbar, tables, nfw_mode=None, cut=None, edges=TD_EDGES, nproc=48, n_sub=N_SUB):
    """Per-(y, t, z_s, bin) histograms of the minimum-image GO optical-depth integrand in log10 Delta t_0.

    Returns dict: iy (y indices kept: |mu_m| below the cut), edges, H_{nfw_go,gsis_go} (ny', nt, nz, nb) [kpc^2],
    I_{...} (ny', nt, nz) = H summed over bins (equals cl/tau.py I_b for the same cfg/tables), M1_{...} (first moment,
    kpc^2 s). Bin contents are cloud-in-cell deposits centred on the bin centres (end bins hold the overflow).
    """
    nfw_mode = nfw_mode or cfg.nfw_mode
    cut = cut or cfg.cut_fiducial
    ycut = {cfg.cut_keys[0]: g.y_cut_min, cfg.cut_keys[1]: g.y_cut_min2, 'all': 0.0}[cut]
    iy = np.where(g.y >= ycut * (1 - 1e-12))[0]
    ny, nt, nz, nb = len(iy), len(g.t), len(g.zs), len(edges) - 1
    out = {f'H_{c}': np.zeros((ny, nt, nz, nb), np.float32) for c in HCOMP}
    out.update({f'I_{c}': np.zeros((ny, nt, nz)) for c in HCOMP})
    out.update({f'M1_{c}': np.zeros((ny, nt, nz)) for c in HCOMP})
    with Pool(min(nproc, nz), initializer=_init, initargs=(cfg, g, cbar.state(), tables, nfw_mode, iy, edges, n_sub)) as p:
        for j, H, I, M1 in p.imap_unordered(_one_zs, range(nz)):
            for c in HCOMP:
                out[f'H_{c}'][:, :, j] = H[c]; out[f'I_{c}'][:, :, j] = I[c]; out[f'M1_{c}'][:, :, j] = M1[c]
    out.update(iy=iy, edges=np.asarray(edges), cut=cut, nfw_mode=nfw_mode, n_sub=n_sub, td_def=np.array(TD_DEF))
    return out


# ==================================================================== rate-weighted distributions
def _weighted_q(x, w, qs):
    cw = np.cumsum(w) / w.sum()
    return np.interp(qs, cw, x)


def td_distribution(cfg, g, I, sel, rate_model, H, sigmas=None, fs=(0.0, 0.2, 1.0), sig_keys=('mid', 'lo', 'hi')):
    """dR/dlog10 Delta t_0 [yr^-1 dex^-1] of minimum-image CL events with distinct (GO) subhalo images.

    I: the optical-depth integrals of the deliverables (cache/tau.npz), used for tau_total = tau0(I, f, FID, 'm')G
    (same 1 - e^-tau as R_CL^m in the deliverables). H: output of compute_td_hist (its cut sets the |mu_m| region).
    Scenarios: 'O4' = minimum image detected (P_m), '3G' = no selection (P = 1).
    """
    sigmas = g.sigma if sigmas is None else sigmas
    D = Deliver(cfg, g, I, sel, rate_model, sigmas)
    iy, edges, cut = H['iy'], H['edges'], str(H['cut'])
    cen = 0.5 * (edges[1:] + edges[:-1]); db = edges[1] - edges[0]
    sv = {'mid': cfg.sigma_sh, 'lo': 10**(cfg.log10_sigma_sh - cfg.log10_sigma_sh_lo),
          'hi': 10**(cfg.log10_sigma_sh + cfg.log10_sigma_sh_hi)}
    mu = ((1 + g.y) / g.y)[iy]
    wy = D.wcut['m'][cut][iy]
    res = dict(td_edges=edges, td_centres=cen)
    summ = {}
    for scen, P in (('O4', D.P['m']), ('3G', D.P['1'])):
        A = wy[:, None, None, None] * P[iy][:, None, :, None] * D.L[None] * D.zw[None, None, :, None]   # (ny', nt, nz, ns)
        for f in fs:
            for sk in sig_keys:
                s = sv[sk]
                t0 = tau0(I, f, FID, 'm', g.y, s)[iy]                                      # (ny', nt, nz)
                tau = t0[..., None] * D.G[None]
                with np.errstate(invalid='ignore', divide='ignore'):
                    fac = np.where(tau > 0, -np.expm1(-tau) / np.where(tau > 0, tau, 1.0), 1.0) * D.G[None]
                Wc = (A * fac).sum(-1) * mu[:, None, None] * s                              # per unit I_GO
                R_CL = float((A * -np.expm1(-tau)).sum())                                   # R_CL^m (FID)
                tgo = tau0(I, f, 'GO', 'm', g.y, s)[iy]
                R_GO_I = float((Wc * tgo / (mu[:, None, None] * s)).sum())                  # GO part, from the tau cache
                h = np.zeros(len(cen)); m1 = 0.0; R_GO_H = 0.0
                for comp, wf in (('nfw_go', 1 - f), ('gsis_go', f)):
                    if wf == 0:
                        continue
                    h += wf * np.einsum('ytz,ytzb->b', Wc, H[f'H_{comp}'].astype(float))
                    m1 += wf * float((Wc * H[f'M1_{comp}']).sum())
                    R_GO_H += wf * float((Wc * H[f'I_{comp}']).sum())
                suf = '' if sk == 'mid' else f'_{sk}'
                key = f'{scen}_f{f:g}{suf}'
                res[f'td_dRdlog_{key}'] = h / db
                tot = h.sum()
                q = _weighted_q(cen, h, [0.16, 0.5, 0.84]) if tot > 0 else [np.nan] * 3
                summ[key] = dict(R_CL_m=R_CL, R_GO=R_GO_H, R_GO_from_tau_cache=R_GO_I,
                                 GO_share=R_GO_I / R_CL if R_CL > 0 else 0.0,
                                 hist_vs_tau_cache=R_GO_H / R_GO_I if R_GO_I > 0 else np.nan,
                                 mean_s=m1 / R_GO_H if R_GO_H > 0 else np.nan,
                                 mean_log10_s=float((h * cen).sum() / tot) if tot > 0 else np.nan,
                                 median_s=10**q[1], q16_s=10**q[0], q84_s=10**q[2],
                                 edge_frac=float((h[0] + h[-1]) / tot) if tot > 0 else 0.0)
    summ['cut'] = cut
    summ['scope'] = 'minimum macro-image, GO (multiple subhalo images) only; tau_total = GO + WO'
    return res, summ


MACRO_MODEL = {0.0: 'CDM', 0.2: 'SIDMa', 1.0: 'SIDMb'}
MACRO_SCEN = {'O4': 'Ofour', '3G': 'threeG'}


def macros(summ):
    """td{Mean|Median}{Ofour|threeG}{CDM|SIDMa|SIDMb} [s] (central Sigma_sh) for main.py's write_macros."""
    out = {}
    for sc, sn in MACRO_SCEN.items():
        for f, mn in MACRO_MODEL.items():
            d = summ.get(f'{sc}_f{f:g}')
            if d is None:
                continue
            out[f'tdMean{sn}{mn}'] = float(d['mean_s'])
            out[f'tdMedian{sn}{mn}'] = float(d['median_s'])
    return out


def run_stage(cfg, g, I, sel, tables, rate_model, cbar, cache='cache', out='mu_25', tag='', force=False,
              log=print, cut=None, stamp=None):
    """Stage 'tdelay': histograms -> cache/tdelay{tag}.npz; distributions -> <out>/tdelay.{npz,json} (out = run directory)."""
    cut = cut or cfg.cut_fiducial
    path = f'{cache}/tdelay{tag}.npz'
    H = None
    if os.path.exists(path) and not force:
        H = dict(np.load(path))
        if (len(H['edges']) != len(TD_EDGES) or str(H['cut']) != cut or str(H['nfw_mode']) != cfg.nfw_mode
                or int(H.get('n_sub', 1)) != N_SUB or str(H.get('td_def', 'lam_ell2')) != TD_DEF
                or (stamp is not None and not stamp_ok(H, stamp))):           # y grid / subhalo population
            H = None
    if H is None:
        log('tdelay: histograms of the GO optical depth in Delta t_0')
        H = compute_td_hist(cfg, g, cbar, tables, cut=cut)
        H.update(stamp or {})
        np.savez(path, **H)
    log('tdelay: rate-weighted distributions')
    res, summ = td_distribution(cfg, g, I, sel, rate_model, H)
    summ['macros'] = macros(summ)
    os.makedirs(out, exist_ok=True)
    np.savez(f'{out}/tdelay.npz', **res)
    with open(f'{out}/tdelay.json', 'w') as fh:
        json.dump(summ, fh, indent=1, default=float)
    return res, summ
