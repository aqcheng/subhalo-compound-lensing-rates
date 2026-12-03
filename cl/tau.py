"""Optical-depth integrals.

tau_b(y; z_l, z_s, M_h) = |mu_b(y)| Sigma_sh G(M_h, z_l) I_b(y; z_l, z_s)        (eq:tau_of_u)
I_b = int dm (1/m0)(m/m0)^-alpha int dc p(c|m) A_b(u, m, c) xi_0^2      [kpc^2]

Components: {model}_{go|wo|max|wodom}[_sad]; no suffix = minimum image, _sad = saddle image.
  nfw_go, nfw_go_sad, gsis_go, gsis_go_sad: GO (eq:A_caustic). nfw_go_sad = the outer saddle critical curve (two lobes on
    the t axis), present only for |mu_h| > 21.8/kappa_s (cl/xsec_go.py, NFWSadTable); the inner (isolated-lens) curve is left
    out of GO as before (its ~e^(-2/kappa_s) area enters only as the scale of the NFW-saddle WO cross section)
  nfw_wo, nfw_wo_sad, gsis_wo, gsis_wo_sad: WO, current method of the paper's wave-optics appendix (cl/xsec_wo.py, WO2)
  nfw_max, nfw_max_sad, gsis_max, gsis_max_sad: per-subhalo max(A_GO, A_WO) (definition 'max', the fiducial one)
  nfw_wodom, nfw_wodom_sad, gsis_wodom, gsis_wodom_sad: the 'max' area of the subhalos with A_WO > A_GO only (0 elsewhere);
    their share of tau_max is the WO-dominated fraction of p(CL) (cl/deliver.py)
"""
import numpy as np
from multiprocessing import Pool
from scipy.interpolate import RegularGridInterpolator

from . import cosmo as cc
from . import subhalo as sh
from . import xsec_go as go
from . import xsec_wo as wo

COMPONENTS = ('nfw_go', 'nfw_go_sad', 'nfw_wo', 'gsis_go', 'gsis_wo', 'gsis_go_sad', 'nfw_wo_sad', 'gsis_wo_sad',
              'nfw_max', 'nfw_max_sad', 'gsis_max', 'gsis_max_sad',
              'nfw_wodom', 'nfw_wodom_sad', 'gsis_wodom', 'gsis_wodom_sad')
_S = {}


def population_arrays(cfg, grids, cbar, zl, zs):
    """(c, r_s, kappa_s, xi_E, xi_F, wc) for one geometry; arrays shaped (n_c, n_m)."""
    cf, wc = sh.c_nodes(cfg.n_c, cfg.sigma_log10c)
    c = cbar(grids.m, zl + cfg.dz_infall)[None, :] * cf[:, None]
    m = grids.m[None, :]
    r_s, _, ks = sh.nfw_props(m, c, zl, zs, cfg)
    xiE = sh.gsis_xiE(m, c, zl, zs, cfg)
    return c, r_s, ks, xiE, cc.xi_F(cfg.f0, zl, zs), wc


def ranges(cfg, grids, cbar):
    ks_l, rs_l, xe_l = [], [], []
    for j, zs in enumerate(grids.zs):
        for i in range(len(grids.t)):
            _, r_s, ks, xiE, xiF, _ = population_arrays(cfg, grids, cbar, grids.zl[i, j], zs)
            ks_l.append([ks.min(), ks.max()]); rs_l.append([(r_s / xiF).min(), (r_s / xiF).max()])
            xe_l.append([(xiE / xiF).min(), (xiE / xiF).max()])
    f = lambda a: (np.min(np.array(a)[:, 0]), np.max(np.array(a)[:, 1]))
    return dict(ks=f(ks_l), rs_xiF=f(rs_l), xiE_xiF=f(xe_l))


def mass_weights_above(grids, m_lo):
    """Trapezoid weights on the ln m grid for the integral restricted to m >= m_lo (piecewise-linear integrand, partial
    cell at the threshold). With m_lo <= m_min this equals grids.wlnm."""
    x, w = grids.lnm, np.zeros(len(grids.lnm))
    xl = np.log(m_lo)
    for i in range(len(x) - 1):
        a, b = max(x[i], xl), x[i + 1]
        if b <= a:
            continue
        dx = x[i + 1] - x[i]
        ta, tb = (a - x[i]) / dx, (b - x[i]) / dx
        w[i] += (b - a) * (1 - 0.5 * (ta + tb)); w[i + 1] += (b - a) * 0.5 * (ta + tb)
    return w


def _init(cfg, grids, cbar_state, tables, nfw_mode='exact', all_m=False, m_lo=None):
    _S['cfg'], _S['grids'], _S['nfw_mode'], _S['all_m'], _S['m_lo'] = cfg, grids, nfw_mode, all_m, m_lo
    _S['cbar'] = sh.CBar(**cbar_state)
    _S['tab'] = tables
    _S['nfw_go'] = RegularGridInterpolator((tables['nfw_go_lr'], tables['nfw_go_lk']), tables['nfw_go_ratio'])
    _S['nfw_sad'] = (go.NFWSadTable(tables['nfw_sad_ls'], tables['nfw_sad_lk'], tables['nfw_sad_T'])
                     if 'nfw_sad_T' in tables else None)                  # outer saddle curve (absent in old table caches)
    # WO, current method (both branches); absent in pre-wo2 table caches (e.g. cache/rev4), which GO-only users
    # (cl.timedelay) still load -- raising here would hang their multiprocessing pools
    _S['wo2'] = wo.WO2(tables, cfg) if any(k.startswith('wo2_') for k in tables) else None


def _clip(v, g):
    return np.clip(v, g[0], g[-1])


def _one_zs(j):
    cfg, g, tab = _S['cfg'], _S['grids'], _S['tab']
    zs = g.zs[j]
    ny, nt, nm = len(g.y), len(g.t), len(g.m)
    wl = g.wlnm if _S.get('m_lo') is None else mass_weights_above(g, _S['m_lo'])
    shmf_w = wl * g.m / cfg.m0 * (g.m / cfg.m0)**(-cfg.alpha)            # dm (1/m0)(m/m0)^-alpha
    want_m = _S.get('all_m', False) or (j == g.i_zs_fixed)
    out = {c: np.zeros((ny, nt)) for c in COMPONENTS}
    perm = {c: np.zeros((ny, nt, nm)) for c in COMPONENTS} if want_m else None
    delta = (g.y / (1 + g.y))[:, None, None]
    for i in range(nt):
        zl = g.zl[i, j]
        c, r_s, ks, xiE, xiF, wc = population_arrays(cfg, g, _S['cbar'], zl, zs)
        ks3 = np.broadcast_to(ks[None], (ny,) + ks.shape)
        d3 = np.broadcast_to(delta, ks3.shape)
        # NFW GO: approx * exact/approx ratio
        lr = np.log10(d3 / ks3)
        rat = _S['nfw_go'](np.stack([_clip(lr, tab['nfw_go_lr']).ravel(),
                                     _clip(np.log10(ks3), tab['nfw_go_lk']).ravel()], -1)).reshape(ks3.shape)
        rat = np.where(lr > tab['nfw_go_lr'][-1], 1.0, rat)
        mode = _S.get('nfw_mode', 'exact')
        if mode == 'draft':                                                        # eq:sigma_rect_NFW as printed
            u3 = 1 / (1 - d3)
            ell = 2 * np.exp(-0.5 - d3 / ks3)
            A = go.NFW_SHAPE * ks3 * ell**2 / (u3 * np.e) * r_s[None]**2
        else:                                                                      # closed-form shape, exact extents
            A = go.area_nfw_approx(d3, ks3) * (rat if mode == 'exact' else 1.0) * r_s[None]**2   # kpc^2
        comp = {'nfw_go': A}
        y3s = np.broadcast_to(g.y[:, None, None], ks3.shape)                       # saddle: u = 1 - y
        comp['nfw_go_sad'] = (_S['nfw_sad'](y3s, ks3) * r_s[None]**2 if _S['nfw_sad'] is not None
                              else np.zeros(ks3.shape))
        # WO (current method; cl/xsec_wo.py): per subhalo, both branches
        W2 = _S['wo2']
        y3 = np.broadcast_to(g.y[:, None, None], ks3.shape)
        lw_n = np.broadcast_to(2 * np.log(r_s[None] / xiF), ks3.shape)                 # ln w0, w0 = (r_s/xi_F)^2
        lw_g = np.broadcast_to(2 * np.log(xiE[None] / xiF), ks3.shape)
        A_go_min = A if mode == 'extent' else go.area_nfw_approx(d3, ks3) * r_s[None]**2   # WO-formula GO scale [kpc^2]
        rs2 = np.broadcast_to(r_s[None]**2, ks3.shape)
        comp['nfw_wo'] = W2.area('nfw', 'min', y3, ks3, lw_n, A_go=A_go_min / rs2) * rs2
        comp['nfw_wo_sad'] = W2.area('nfw', 'sad', y3, ks3, lw_n) * rs2
        # gSIS
        xe2 = xiE[None]**2
        comp['gsis_go'] = tab['gsis_go_min'][:, None, None] * xe2
        comp['gsis_go_sad'] = tab['gsis_go_sad'][:, None, None] * xe2
        one = np.ones(ks3.shape)
        comp['gsis_wo'] = W2.area('gsis', 'min', y3, one, lw_g, A_go=tab['gsis_go_min'][:, None, None] * one) * xe2
        comp['gsis_wo_sad'] = W2.area('gsis', 'sad', y3, one, lw_g, A_go=tab['gsis_go_sad'][:, None, None] * one) * xe2
        # 'max': per-subhalo max(A_GO, A_WO); 'wodom': the same, only where WO wins
        for mo in ('nfw', 'gsis'):
            for sf in ('', '_sad'):
                a_go, a_wo = comp[f'{mo}_go{sf}'], comp[f'{mo}_wo{sf}']
                comp[f'{mo}_max{sf}'] = np.maximum(a_go, a_wo)
                comp[f'{mo}_wodom{sf}'] = np.where(a_wo > a_go, a_wo, 0.0)
        for name, Av in comp.items():
            per_m = np.einsum('ycm,c->ym', Av, wc) * shmf_w[None, :]              # (ny, nm)
            out[name][:, i] = per_m.sum(1)
            if want_m:
                perm[name][:, i, :] = per_m
    return j, out, perm


def compute_perm_all(cfg, grids, cbar, tables, nproc=48):
    """Per-mass-bin optical-depth integrals for every (y, t, z_s): {component: (ny, nt, nz_s, nm)}; bins sum to I."""
    ny, nt, nz, nm = len(grids.y), len(grids.t), len(grids.zs), len(grids.m)
    P = {c: np.zeros((ny, nt, nz, nm)) for c in COMPONENTS}
    with Pool(nproc, initializer=_init, initargs=(cfg, grids, cbar.state(), tables, cfg.nfw_mode, True)) as p:
        for j, out, perm in p.imap_unordered(_one_zs, range(nz)):
            for c in COMPONENTS:
                P[c][:, :, j, :] = perm[c]
    return P


def compute_I(cfg, grids, cbar, tables, nproc=48, nfw_mode=None, m_lo=None):
    """nfw_mode: 'exact' (traced caustic), 'extent' ((pi I0(1)/2) y_t^c y_r^c with exact axis crossings),
    'draft' (eq:sigma_rect_NFW with ell = 2 exp(-1/2 - delta/kappa_s))."""
    nfw_mode = nfw_mode or cfg.nfw_mode
    ny, nt, nz = len(grids.y), len(grids.t), len(grids.zs)
    I = {c: np.zeros((ny, nt, nz)) for c in COMPONENTS}
    dI_dlnm = None
    with Pool(nproc, initializer=_init, initargs=(cfg, grids, cbar.state(), tables, nfw_mode, False, m_lo)) as p:
        for j, out, perm in p.imap_unordered(_one_zs, range(nz)):
            for c in COMPONENTS:
                I[c][:, :, j] = out[c]
            if perm is not None:
                dI_dlnm = {c: perm[c] / grids.wlnm[None, None, :] for c in COMPONENTS}
    return I, dI_dlnm


def nfw_x_einstein(ks):
    """Isolated NFW Einstein radius in units of r_s: kappa_s h(x) = 1 (series root 2 exp(-1/2 - 1/kappa_s) when tiny)."""
    from scipy.optimize import brentq
    from .lensfuncs import h_nfw, XSW
    ks = np.atleast_1d(np.asarray(ks, float))
    with np.errstate(over='ignore'):
        x = 2 * np.exp(-0.5 - 1 / ks)
    for i in np.where(x >= XSW)[0]:
        x[i] = np.exp(brentq(lambda lx: ks[i] * h_nfw(np.array([np.exp(lx)]))[0] - 1, np.log(XSW) - 2, 10.0))
    return x


def subhalo_properties(cfg, cbar, zl, zs, m):
    """Median and +-1 sigma (in c) subhalo properties vs mass, for the population figure."""
    out = {}
    for lab, s in (('med', 0.0), ('lo', -1.0), ('hi', 1.0)):
        c = cbar(m, zl + cfg.dz_infall) * 10**(s * cfg.sigma_log10c)
        r_s, rho_s, ks = sh.nfw_props(m, c, zl, zs, cfg)
        out[f'c_{lab}'] = c; out[f'rs_{lab}'] = r_s; out[f'ks_{lab}'] = ks
        out[f'xiE_{lab}'] = sh.gsis_xiE(m, c, zl, zs, cfg)
        out[f'xiENFW_{lab}'] = r_s * nfw_x_einstein(ks)
    out['xiF'] = cc.xi_F(cfg.f0, zl, zs)
    return out
