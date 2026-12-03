"""Per-subhalo cross-section tables in dimensionless variables (built once, reused for every geometry).

GO:  NFW ratio exact/approx on (log10 delta/kappa_s, log10 kappa_s); gSIS A^m(y), A^s(y) on the y grid; NFW saddle outer
     caustic ln(A/kappa_s) on (ln s, log10 kappa_s), s = ln(|mu_h| kappa_s |q_min|) (cl/xsec_go.py, keys nfw_sad_*).
WO (current method, build_wo2_tables, keys wo2_*): Q, V of cl/xsec_wo.py for both branches; NFW on
     (log10 y, log10 kappa_s, log10 e), gSIS on (log10 y, log10 xi_E/xi_F). Used by cl/tau.py.
WO (old lune construction, keys wo_*; kept for the table figure only): <A_WO>_rho in units of xi_F^2 (= A[xi_0^2] * w0):
     gSIS on (log10 y, log10 xi_E/xi_F); NFW on (log10 y, log10 kappa_s, log10 r_s/xi_F). Minimum image only.
"""
import os
import numpy as np
from multiprocessing import Pool

from . import xsec_go as go
from . import xsec_wo as wo

_W = {}


def _init(cfg, norms, rho_w):
    _W.update(cfg=cfg, norms=norms, rho_w=rho_w)


def _nfw_ratio_cell(args):
    lr, lk = args
    ks = 10**lk; d = 10**lr * ks
    if d >= 0.55:
        return np.nan
    try:
        return go.area_nfw_exact(d, ks) / go.area_nfw_approx(np.array([d]), np.array([ks]))[0]
    except Exception:
        return np.nan


def _wo_cell(args):
    model, ly, lk, lw = args
    cfg, norms, rw = _W['cfg'], _W['norms'], _W['rho_w']
    u = 1 + 10**ly
    w0 = 10**(2 * lw)
    ks = 10**lk if model == 'nfw' else 0.0
    A, flag = wo.wo_area_avg(model, u, w0, ks, cfg.k_gsis, cfg, norms, rw)
    return A * w0, flag                       # area in xi_F^2 units


def _fill_nan_nearest(a):
    """Fill NaNs with the nearest valid value (index distance), any dimension."""
    from scipy.ndimage import distance_transform_edt
    bad = ~np.isfinite(a)
    if not bad.any():
        return a
    idx = distance_transform_edt(bad, return_distances=False, return_indices=True)
    return a[tuple(idx)]


def gsis_go_tables(cfg, y):
    """gSIS GO areas [xi_E^2] on a y grid: minimum, saddle (exact trace) and the draft's saddle deltoid."""
    k = cfg.k_gsis
    return dict(gsis_go_min=np.array([go.area_gsis_min(1 + v, k) for v in y]),
                gsis_go_sad=np.array([go.area_gsis_sad(max(1 - v, 1e-4), k) for v in y]),
                gsis_go_sad_deltoid=np.array([go.area_gsis_sad_deltoid(max(1 - v, 1e-4), k) if 1 - v < 1 / k else 0.0
                                              for v in y]))


def build_tables(cfg, grids, ranges, nproc=32, log=print):
    out = {}
    # ---- GO: NFW correction ratio
    lr_grid = np.linspace(np.log10(0.02), np.log10(40.0), 40)
    lk_grid = np.linspace(np.log10(ranges['ks'][0]) - 0.1, np.log10(min(ranges['ks'][1], 0.9)) + 0.1, 26)
    cells = [(a, b) for a in lr_grid for b in lk_grid]
    with Pool(nproc) as p:
        rat = np.array(p.map(_nfw_ratio_cell, cells, chunksize=4)).reshape(lr_grid.size, lk_grid.size)
    for j in range(lk_grid.size):
        col = rat[:, j]; ok = np.isfinite(col)
        if ok.any():
            rat[~ok, j] = np.interp(lr_grid[~ok], lr_grid[ok], col[ok])
    rat[~np.isfinite(rat)] = 1.0
    out.update(nfw_go_lr=lr_grid, nfw_go_lk=lk_grid, nfw_go_ratio=rat)
    log(f'  NFW GO ratio table: min {rat.min():.3f}, max {rat.max():.3f}')

    # ---- GO: gSIS areas on the y grid
    out.update(gsis_go_tables(cfg, grids.y))

    # ---- WO tables
    norms = wo.mismatch_norms(cfg)
    rho_w = wo.rho_nodes(cfg)
    out['wo_norms'] = np.array(norms)
    ly = np.linspace(-5, 0, 41)
    lw_g = np.linspace(np.log10(ranges['xiE_xiF'][0]) - 0.2, np.log10(ranges['xiE_xiF'][1]) + 0.2, 46)
    cells = [('gsis', a, 0.0, c) for a in ly for c in lw_g]
    with Pool(nproc, initializer=_init, initargs=(cfg, norms[:2], rho_w)) as p:
        res = p.map(_wo_cell, cells, chunksize=4)
    A = np.array([r[0] for r in res]).reshape(ly.size, lw_g.size)
    F = np.array([r[1] for r in res]).reshape(ly.size, lw_g.size)
    log(f'  gSIS WO table: {np.sum(F == 1)} resolved, {np.sum(F == 0)} unresolved, {np.sum(F == -1)} failed')
    out.update(wo_gsis_ly=ly, wo_gsis_lw=lw_g, wo_gsis=_fill_nan_nearest(A), wo_gsis_flag=F)

    lk_w = np.linspace(np.log10(ranges['ks'][0]) - 0.1, np.log10(min(ranges['ks'][1], 0.9)) + 0.1, 24)
    lw_n = np.linspace(np.log10(ranges['rs_xiF'][0]) - 0.2, np.log10(ranges['rs_xiF'][1]) + 0.2, 28)
    ly_n = np.linspace(-5, 0, 33)
    cells = [('nfw', a, b, c) for a in ly_n for b in lk_w for c in lw_n]
    with Pool(nproc, initializer=_init, initargs=(cfg, norms[:2], rho_w)) as p:
        res = p.map(_wo_cell, cells, chunksize=8)
    shp = (ly_n.size, lk_w.size, lw_n.size)
    A = np.array([r[0] for r in res]).reshape(shp)
    F = np.array([r[1] for r in res]).reshape(shp)
    log(f'  NFW WO table: {np.sum(F == 1)} resolved, {np.sum(F == 0)} unresolved, {np.sum(F == -1)} failed')
    out.update(wo_nfw_ly=ly_n, wo_nfw_lk=lk_w, wo_nfw_lw=lw_n, wo_nfw=_fill_nan_nearest(A), wo_nfw_flag=F)
    return out


# ---------------------------------------------------------------- WO, current method (cl/xsec_wo.py, wo2_*)
def _wo2_cell(args):
    model, br, ly, lk, lx = args
    cfg, norms = _W['cfg'], _W['norms']
    s, ws = _W['s'], _W['ws']
    y, k = 10**ly, cfg.k_gsis
    if model == 'nfw':
        ks = 10**lk
        lnl, Lam = (float(np.ravel(v)[0]) for v in wo.crossing('nfw', br, np.array([y]), np.array([ks]), k))
        ln_w0 = -lx * np.log(10) - 2 * lnl - np.log(Lam)                 # lx = log10 e
    else:
        ks, ln_w0 = 0.0, 2 * lx * np.log(10)                             # lx = log10 xi_E/xi_F
    try:
        L, Lt, _, _ = wo.wo2_cell(model, br, y, ks, k, ln_w0, norms, s, ws, cfg.rho_min)
    except Exception:
        return np.full(2 * len(s), np.nan)
    return np.concatenate([L, Lt])


def build_wo2_tables(cfg, ranges, nproc=90, log=print):
    """L (standard rho nodes) and Lt (tail rho nodes, NFW) of the current WO method (cl/xsec_wo.py header, method
    wo.WO2_METHOD) for both branches. Keys wo2_*. NFW on (log10 y, log10 ks, log10 X), gSIS on (log10 y, log10 xi_E/xi_F)."""
    import time
    t0 = time.time()
    norms = tuple(wo.mismatch_norms(cfg)[:2])
    s, ws = np.polynomial.legendre.leggauss(cfg.n_rho)
    s, ws = 0.5 * (s + 1), 0.5 * ws
    k = cfg.k_gsis
    # NFW grid: finer in kappa_s >= 1e-3 (top of the SHMF) and in 0 < log10 X < 8 (gate at log10 X = 2/ln 10 = 0.87)
    ly_n = np.linspace(-5, 0, 81)
    lk0, lk1 = np.log10(ranges['ks'][0]) - 0.1, np.log10(ranges['ks'][1]) + 0.1
    lk = np.unique(np.concatenate([np.arange(lk0, -3.0, 0.2), np.arange(-3.0, lk1 + 0.1, 0.1)]))
    le = np.unique(np.concatenate([np.arange(-18.0, 0.0, 0.25), np.arange(0.0, 8.0, 0.125), np.arange(8.0, 14.01, 0.25)]))
    ysw = np.log10(1 / (1 / (k - 1) + 1))                                # gSIS saddle: ell_c switch at |mu_h| = 1/(k-1)
    dsw = np.geomspace(1e-6, 0.15, 40)                                   # the saddle lobes pinch there: Q varies fast
    ly_g = np.unique(np.concatenate([np.linspace(-5, 0, 81), ysw - dsw, ysw + dsw]))
    lw = np.arange(np.log10(ranges['xiE_xiF'][0]) - 0.2, np.log10(ranges['xiE_xiF'][1]) + 0.25, 0.1)
    wo.NFW_ELL = cfg.wo_nfw_ell
    out = dict(wo2_method=np.array(wo.WO2_METHOD), wo2_nfw_ell=np.array(cfg.wo_nfw_ell), wo2_nfw_ly=ly_n, wo2_nfw_lk=lk, wo2_nfw_le=le, wo2_gsis_ly=ly_g, wo2_gsis_lw=lw, wo2_norms=np.array(norms),
               wo2_s_rho=s, wo2_w_rho=ws)
    with Pool(nproc, initializer=_init_wo2, initargs=(cfg, norms, s, ws)) as p:
        for br in ('min', 'sad'):
            cells = [('nfw', br, a, b, c) for a in ly_n for b in lk for c in le]
            r = np.array(p.map(_wo2_cell, cells, chunksize=64)).reshape(ly_n.size, lk.size, le.size, -1)
            n = len(s)
            bad = ~np.isfinite(r[..., 0])
            log(f'  WO2 NFW {br}: {bad.size} cells, {bad.sum()} failed ({time.time() - t0:.0f} s)')
            out[f'wo2_nfw_{br}_L'] = _fill_nan_nearest(r[..., :n])
            out[f'wo2_nfw_{br}_Lt'] = _fill_nan_nearest(r[..., n:])
            cells = [('gsis', br, a, 0.0, c) for a in ly_g for c in lw]
            r = np.array(p.map(_wo2_cell, cells, chunksize=8)).reshape(ly_g.size, lw.size, -1)
            log(f'  WO2 gSIS {br}: {r[..., 0].size} cells, {(~np.isfinite(r[..., 0])).sum()} failed ({time.time() - t0:.0f} s)')
            out[f'wo2_gsis_{br}_L'] = _fill_nan_nearest(r[..., :len(s)])
    return out


def _init_wo2(cfg, norms, s, ws):
    _W.update(cfg=cfg, norms=norms, s=s, ws=ws)
    wo.NFW_ELL = cfg.wo_nfw_ell
