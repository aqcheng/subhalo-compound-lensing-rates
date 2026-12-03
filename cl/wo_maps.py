"""Arrays for the wave-optics appendix figures of paper_figures.ipynb -> cache/wo_figdata.npz (stage `main.py wofig`).

Built on the pipeline's own functions (cl.xsec_wo, cl.subhalo), so the
figures and the pipeline share one implementation. Fixed geometry: z_l = cfg.zl_fixed (0.5), z_s = cfg.zs_fixed (2),
f_0 = cfg.f0 (90 Hz), Diemer & Joyce median concentration (cl.subhalo.CBar). Lengths in pc.

Contents (keys of build_figdata):
  wa_{nfw,gsis}_{min,sad}_{Ago,Awo,dstar,eps}   <A_WO>_rho and A_GO [pc^2], delta_*, Born tilt eps (NFW) on (wa_lM, wa_mu):
      cl.xsec_wo.wo2_area (method v13) per subhalo; figures wo_area_log{,_all}, wo_area_ratio, center_mismatch_nfw.
  {ds01,ds05,ds1}_*   whole-plane region maps of an NFW minimum at |mu_h| = 5 with the mass (median c) that gives
      delta_* = 0.1, 0.5, 1 (eq:delta_star v13 at the r-axis C-point); figure wo_regions_tot. Fields on an n x n image-plane
      grid (subhalo units): C = C^(1)/w0 (eq:C1), fail = max(eta, g^2 eta) (eq:g_eta, pointwise, ||mu|| incl. the subhalo),
      multi (source inside the outer caustic), YT/YR (source position), crit/caus (outer critical curve / caustic).
  ks_*   kappa_s(z_infall) at median c (app:zinfall); figure kappa_s_vs_zinfall.
"""
from dataclasses import replace

import numpy as np
from scipy.optimize import brentq

from . import cosmo as cc
from . import xsec_wo as XW
from .subhalo import CBar, nfw_props, gsis_xiE

REG_MUH = 5.0                          # region maps: NFW minimum at |mu_h| = 5 (u = 5/4)
REG_RHOS = (12.0, 50.0)                # SNRs of the detectability contours
DSTARS = {'ds01': 0.1, 'ds05': 0.5, 'ds1': 1.0}
EXT_MIN, N_MAP = 4.2, 1400             # map half-width >= EXT_MIN ell_r (covers |x|,|y| < 3.3 ell_r and its source image)
WA_LM, WA_MU = np.linspace(6, 10.7, 95), np.linspace(2, 50, 481)     # wo_area grids: log10 M_sh, |mu_h| (2-50: covers every run cut)
KS_ZINF, KS_MASSES = np.linspace(2, 6, 41), np.array([1e4, 1e6, 1e8, 1e10])
MM_THR = 1.0                           # detectable if rho^2 (1 - M^2) > MM_THR (eq:det_criterion)


class Geo:
    """Fixed lens geometry and subhalo properties (median c)."""

    def __init__(self, cfg, cbar=None):
        self.cfg, self.k = cfg, cfg.k_gsis
        self.zl, self.zs = cfg.zl_fixed, cfg.zs_fixed
        self.cbar = cbar or CBar()
        self.xiF = cc.xi_F(cfg.f0, self.zl, self.zs) * 1e3                       # pc
        self.norms = XW.mismatch_norms(cfg)[:2]                                    # (N_INVF, N_LNF)
        s, ws = np.polynomial.legendre.leggauss(cfg.n_rho)
        self.s_rho, self.w_rho = 0.5 * (s + 1), 0.5 * ws

    def subhalo(self, model, M):
        """(xi_0 [pc], kappa_s) at the median concentration; kappa_s = None for the gSIS."""
        m = np.atleast_1d(float(M)); c = self.cbar(m, self.zl + self.cfg.dz_infall)
        if model == 'nfw':
            r_s, _, ks = nfw_props(m, c, self.zl, self.zs, self.cfg)
            return float(np.ravel(r_s)[0]) * 1e3, float(np.ravel(ks)[0])
        return float(np.ravel(gsis_xiE(m, c, self.zl, self.zs, self.cfg))[0]) * 1e3, None

    def aths(self, rhos):
        """Thresholds on |C^(1)|/w0 at SNR rho (eq:a_th)."""
        return np.sqrt(MM_THR / (np.asarray(rhos, float)**2 * self.norms[0]))


# ---------------------------------------------------------------- region maps (wo_geo_vs_wave.ipynb §9)
def fields_2d(geo, model, u, xi0, ks, ext, n):
    """Image-plane fields (subhalo units) on an n x n grid of half-width ext."""
    import contourpy
    from matplotlib.path import Path
    k = geo.k; lam = 1 - 1 / u; w0 = (xi0 / geo.xiF)**2
    g1 = np.linspace(-ext, ext, n); XT, XR = np.meshgrid(g1, g1)
    x = np.hypot(XT, XR); kb, D, D1, D2 = XW.profile(model, x, ks, k); nt, nr = XT / x, XR / x
    A = np.empty(x.shape + (2, 2))
    A[..., 0, 0] = lam - kb + D * nt**2; A[..., 1, 1] = 1 - kb + D * nr**2; A[..., 0, 1] = A[..., 1, 0] = D * nt * nr
    det = np.linalg.det(A); mu = np.linalg.inv(A); nmu = np.max(1 / np.abs(np.linalg.eigvalsh(A)), -1)
    Rm = np.stack([np.stack([nt, nr], -1), np.stack([-nr, nt], -1)], -2)          # rows: rho-hat, tau-hat
    ml = np.einsum('...ai,...ij,...bj->...ab', Rm, mu, Rm)
    T3 = np.zeros(x.shape + (2, 2, 2)); T4 = np.zeros(x.shape + (2, 2, 2, 2))
    T3[..., 0, 0, 0] = -(D / x) * (1 + D1)
    for ix in [(0, 1, 1), (1, 0, 1), (1, 1, 0)]:
        T3[(Ellipsis,) + ix] = -D / x
    T4[..., 0, 0, 0, 0] = (D / x**2) * (1 - D1**2 - D2); T4[..., 1, 1, 1, 1] = -3 * D / x**2
    for ix in [(0, 0, 1, 1), (0, 1, 0, 1), (0, 1, 1, 0), (1, 0, 0, 1), (1, 0, 1, 0), (1, 1, 0, 0)]:
        T4[(Ellipsis,) + ix] = (D / x**2) * (1 - D1)
    C1 = (np.einsum('...abcd,...ab,...cd->...', T4, ml, ml) / 8
          + np.einsum('...abc,...def,...ab,...de,...cf->...', T3, T3, ml, ml, ml) / 8
          + np.einsum('...abc,...def,...ad,...be,...cf->...', T3, T3, ml, ml, ml) / 12)
    eta = nmu / (w0 * x**2); g = nmu * D
    lines = contourpy.contour_generator(XT, XR, det).lines(0.0)
    crit = max(lines, key=lambda q: np.ptp(q[:, 1]))                              # outer critical curve
    kc = XW.profile(model, np.hypot(*crit.T), ks, k)[0]
    caus = np.column_stack([(lam - kc) * crit[:, 0], (1 - kc) * crit[:, 1]])
    YT, YR = (lam - kb) * XT, (1 - kb) * XR
    multi = Path(caus).contains_points(np.column_stack([YT.ravel(), YR.ravel()])).reshape(x.shape)
    return dict(X=XT, Y=XR, C=C1 / w0, fail=np.maximum(eta, g**2 * eta), YT=YT, YR=YR, multi=multi, crit=crit, caus=caus)


def c_point(geo, model, u, xi0, ks):
    """Outer critical-curve crossing ell_c on the r axis (C-point), Lambda_c (eq:Lambda_c), delta_* (eq:delta_star, v13)."""
    lam = 1 - 1 / u
    e = XW.extents_max(model, u, (xi0 / geo.xiF)**2, ks, geo.k, np.array([1.0]), geo.cfg.n_fail)
    lc = e['r']['crit']
    kb, D, D1, _ = (float(v[0]) for v in XW.profile(model, np.array([lc]), ks, geo.k))
    Lam = D if abs(lam - kb) < abs(1 - kb + D) else D * abs(1 + D1)              # tau vs rho crossing (eq:crossing_types)
    X = (geo.xiF / xi0 / lc)**2 / Lam
    return lc, Lam, float(np.exp(XW.ln_dstar(np.log(X))))


def region_map(geo, M, model='nfw', u=None, rhos=REG_RHOS, n=N_MAP):
    """Whole-plane map of one subhalo (median c) at |mu_h| = REG_MUH, grid half-width >= EXT_MIN ell_r."""
    u = REG_MUH / (REG_MUH - 1) if u is None else u
    xi0, ks = geo.subhalo(model, M); lam = 1 - 1 / u
    aths = geo.aths(rhos)
    e = XW.extents_max(model, u, (xi0 / geo.xiF)**2, ks, geo.k, aths, geo.cfg.n_fail)
    lt, lr = e['t']['crit'], e['r']['crit']
    kb = lambda x: XW.profile(model, np.atleast_1d(x), ks, geo.k)[0][0]
    yct = abs(lam - kb(lt)) * lt
    xst = brentq(lambda x: (lam - kb(x)) * x - yct, lr * (1 + 1e-9), 50 * lr)   # outer t-axis point of the multi-image region
    ext = max(1.3 * max(xst, e['t']['fail'], e['r']['fail'], *e['t']['det'], *e['r']['det']), EXT_MIN * lr)
    d = fields_2d(geo, model, u, xi0, ks, ext, n)
    d.update(aths=aths, rhos=np.asarray(rhos), lt=lt, lr=lr, M=M, u=u, ks=ks, xi0=xi0,
             dstar=c_point(geo, model, u, xi0, ks)[2])
    return d


def mass_for_dstar(geo, dstar, model='nfw', u=None):
    """Subhalo mass (median c) whose delta_* at the r-axis C-point equals dstar."""
    u = REG_MUH / (REG_MUH - 1) if u is None else u
    f = lambda lm: np.log(c_point(geo, model, u, *geo.subhalo(model, 10**lm))[2] / dstar)
    return 10**brentq(f, 6, 11, xtol=1e-6)


# ---------------------------------------------------------------- WO and GO areas per subhalo (method v13)
def wo_area_grid(geo, model, br, lM=WA_LM, mus=WA_MU):
    """<A_WO>_rho, A_GO [pc^2], delta_*, eps (NFW) on (lM, |mu_h|), from cl.xsec_wo.wo2_area (direct, no tables)."""
    sh = (lM.size, mus.size)
    Ago, Awo, dst, eps = (np.full(sh, np.nan) for _ in range(4))
    for i, lm in enumerate(lM):
        xi0, ks = geo.subhalo(model, 10**lm)
        ln_w0 = 2 * np.log(xi0 / geo.xiF)
        ks_ = ks if model == 'nfw' else 1.0
        for j, mu in enumerate(mus):
            y = 1 / (mu - 1) if br == 'min' else 1 / (mu + 1)
            a_wo, a_go = XW.wo2_area(model, br, y, ks_, geo.k, ln_w0, geo.norms, geo.s_rho, geo.w_rho,
                                     geo.cfg.rho_min, MM_THR)
            lnl, Lam = (float(np.ravel(v)[0]) for v in XW.crossing(model, br, np.array([y]), np.array([ks_]), geo.k))
            dst[i, j] = np.exp(float(XW.ln_dstar(XW.ln_e(ln_w0, lnl, Lam))))
            if model == 'nfw':                         # every cell (enters A_WO only where delta_* > e - 1)
                eps[i, j] = float(np.ravel(XW.born_eps(br, np.array([y]), np.array([ks]), ln_w0,
                                                       np.array([lnl]), np.array([Lam])))[0])
            Awo[i, j], Ago[i, j] = a_wo * xi0**2, a_go * xi0**2
    return Ago, Awo, dst, eps


def ks_vs_zinfall(cfg, cbar):
    """kappa_s at median c vs the assumed infall redshift (app:zinfall), z_l = cfg.zl_fixed, z_s = cfg.zs_fixed."""
    zl, zs = cfg.zl_fixed, cfg.zs_fixed
    return np.array([[float(np.ravel(nfw_props(np.array([m]), np.atleast_1d(cbar(np.array([m]), z)), zl, zs,
                                               replace(cfg, dz_infall=z - zl))[2])[0]) for z in KS_ZINF]
                     for m in KS_MASSES])


# ---------------------------------------------------------------- everything
MAP_KEYS_F32 = ('X', 'Y', 'C', 'fail', 'YT', 'YR')
MAP_KEYS = ('crit', 'caus', 'aths', 'rhos', 'lt', 'lr', 'M', 'u', 'ks', 'xi0', 'dstar')


def build_figdata(cfg, cbar=None, log=print):
    geo = Geo(cfg, cbar)
    out = dict(ZL=geo.zl, ZS=geo.zs, F0=cfg.f0, N_FAIL=cfg.n_fail, MM_THR=MM_THR, wo2_method=XW.WO2_METHOD,
               wa_lM=WA_LM, wa_mu=WA_MU)
    for p, ds in DSTARS.items():
        M = mass_for_dstar(geo, ds)
        R = region_map(geo, M)
        out.update({f'{p}_{k}': np.asarray(R[k], np.float32) for k in MAP_KEYS_F32})
        out.update({f'{p}_{k}': R[k] for k in MAP_KEYS}, **{f'{p}_multi': R['multi'], f'{p}_dstar_target': ds})
        log(f"wofig {p}: M = {M:.3e}, kappa_s = {R['ks']:.4f}, ell_r = {R['lr']:.3e} r_s, delta_* = {R['dstar']:.3f}")
    for model in ('nfw', 'gsis'):
        for br in ('min', 'sad'):
            Ago, Awo, dst, eps = wo_area_grid(geo, model, br)
            out.update({f'wa_{model}_{br}_Ago': Ago, f'wa_{model}_{br}_Awo': Awo, f'wa_{model}_{br}_dstar': dst,
                        f'wa_{model}_{br}_eps': eps})
            log(f'wofig wo_area {model} {br}: delta_* > e - 1 in {np.mean(dst > np.e - 1):.2f} of cells')
    out.update(ks_zinf=KS_ZINF, ks_masses=KS_MASSES, ks_vs_zinf=ks_vs_zinfall(cfg, geo.cbar),
               ks_zinf_fid=cfg.zl_fixed + cfg.dz_infall)
    return out
