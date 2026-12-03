"""Resolved / unresolved split of the wave-optics cross section.

The resolved part <A_WO>_rho (lune / failure region) is tabulated as before (only the cells flagged 'resolved' are used;
the others are filled from the resolved side so interpolation never mixes regimes).  The unresolved part is NOT interpolated:
it is a step (a_unres * xi_F^2 where the centre mismatch of an unresolved NFW is detectable at rho_born, else 0), so we
tabulate the thresholds in log10(u-1) instead:

    ly_res(kappa_s, r_s/xi_F)   subhalo resolved (ell_r >= L_h) for  log10(u-1) <= ly_res
    ly_det(kappa_s, r_s/xi_F)   unresolved but detectable (rho_born^2 (1-M^2) > 1) for  ly_res < log10(u-1) < ly_det

and the per-subhalo regime is decided exactly (to table accuracy in the thresholds) inside cl/tau.py.  gSIS: only ly_res(xi_E/xi_F)
(unresolved gSIS get 0).  Built from the existing flag arrays plus a cheap scan; nothing else is recomputed.
"""
import numpy as np
from multiprocessing import Pool

from . import xsec_wo as wo

_C = {}
SENT_LO, SENT_HI = -5.5, 0.5            # sentinels (just outside the tabulated log10(u-1) range [-5, 0])


def _init(cfg, n_lnf, ly):
    _C.update(cfg=cfg, n_lnf=n_lnf, ly=ly)


def _crossing(ly, f):
    """Largest ly where f >= 0 holds as a contiguous region starting at the left; linear interpolation of the sign change.
    Returns SENT_HI if f >= 0 everywhere, SENT_LO if nowhere."""
    ok = f >= 0
    if ok.all():
        return SENT_HI
    if not ok[0]:
        return SENT_LO
    i = int(np.argmax(~ok))                                  # first failure
    f0, f1 = f[i - 1], f[i]
    return float(ly[i - 1] + (ly[i] - ly[i - 1]) * f0 / (f0 - f1))


def _cell(args):
    model, lk, lw = args
    cfg, n_lnf, ly = _C['cfg'], _C['n_lnf'], _C['ly']
    w0 = 10**(2 * lw); ks = 10**lk if model == 'nfw' else 0.0
    lrL = np.empty(ly.size)
    for i, l in enumerate(ly):
        u = 1 + 10**l
        with np.errstate(divide='ignore'):
            lrL[i] = np.log(wo.ell_r(model, u, ks, cfg.k_gsis) * np.sqrt(w0 * (u - 1) / u))
    res = _crossing(ly, lrL)
    if model == 'gsis':
        return res, res
    det = np.zeros(ly.size)
    for i, l in enumerate(ly):
        if lrL[i] >= 0:
            det[i] = -1.0; continue
        mm, _ = wo.center_mismatch_nfw(ks, w0, 1 + 10**l, n_lnf)
        det[i] = np.log(cfg.rho_born**2 * mm) if np.isfinite(mm) and mm > 0 else -1.0
    # detectable band: first ly beyond ly_res at which rho_born^2 mm drops below 1 (mm decreases away from the critical curve)
    j0 = int(np.searchsorted(ly, res)) if res > SENT_LO else 0
    d = det[j0:]
    if res >= SENT_HI or d.size == 0:
        return res, res
    ok = d >= 0
    if not ok[0]:
        return res, res
    k = int(np.argmax(~ok)) if (~ok).any() else d.size
    if k >= d.size:
        return res, SENT_HI
    lyj = ly[j0:]
    return res, float(lyj[k - 1] + (lyj[k] - lyj[k - 1]) * d[k - 1] / (d[k - 1] - d[k]))


def build_split(tables, cfg, nproc=48, nscan=240):
    ly = np.linspace(-5, 0, nscan)
    n_lnf = float(tables['wo_norms'][1])
    out = {}
    lk, lw_n, lw_g = tables['wo_nfw_lk'], tables['wo_nfw_lw'], tables['wo_gsis_lw']
    cells = [('nfw', a, c) for a in lk for c in lw_n]
    with Pool(nproc, initializer=_init, initargs=(cfg, n_lnf, ly)) as p:
        r = np.array(p.map(_cell, cells, chunksize=4)).reshape(lk.size, lw_n.size, 2)
        g = np.array(p.map(_cell, [('gsis', 0.0, c) for c in lw_g], chunksize=2))
    out['wo_nfw_ly_res'], out['wo_nfw_ly_det'] = r[..., 0], r[..., 1]
    out['wo_gsis_ly_res'] = g[:, 0]
    # resolved-only tables: unresolved / failed cells are filled from the resolved side
    from .tables import _fill_nan_nearest
    for m in ('nfw', 'gsis'):
        A = np.where(tables[f'wo_{m}_flag'] == 1, tables[f'wo_{m}'], np.nan)
        out[f'wo_{m}_res'] = _fill_nan_nearest(A)
    return out
