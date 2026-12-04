"""Compound lensing of gravitational waves by dark matter subhalos: full pipeline.

    python main.py all            # every stage (skips stages whose cache exists)
    python main.py tables|tau|selection|deliver|wheresel|rclm|tdelay|macros|wofig [--force]
    python main.py deliver --config configs/v26_like.toml    # Vujeva-like population -> v26_like/

Every output goes to the run directory <run>/: the config's `run` (configs/*.toml), else cl.config.run_name ('mu_25' for
the fiducial cut |mu_h| < 25); --run overrides. Caches are shared across runs in cache/; the population-dependent ones carry
the config's `tag` (--tag overrides), and every y- or population-dependent cache stores a stamp (y grid, config values) and
is rebuilt when it does not match. cache/tables.npz is rebuilt on the union of the ranges if a run's population falls outside.
  tables     cache/tables.npz       per-subhalo GO/WO cross-section tables (dimensionless)
  tau        cache/tau.npz          I_b(y; z_l, z_s) for every component, dI/dln m at z_s = 2
  selection  cache/selection.npz    P_b(y, z_s), p_det(d_L_eff, z_s), SNR calibration, time-in-band weights
  deliver    <run>/deliverables.npz/.json   PRIMARY: event-level p(CL | sigma_v, |mu_h| < 5 / 10), rates, magnification and
                                    redshift distributions, fixed geometry z_s=2, z_l=0.5, subhalo properties, checks
  tdelay     <run>/tdelay.npz/.json   rate-weighted subhalo-image time-delay scale, O4 and 3G
  macros     <run>/macros.tex, CL.tex, CL_WO.tex, SL.tex   every quoted number as a LaTeX macro (also by deliver)
  wheresel   <run>/where_sel.npz    d^2R/d|mu_h| dlog10 M_sh with selection (where_from figures)
  rclm       <run>/R_CL_Msh.npz     dR_CL/dlog10 M_sh of CL images (O4/3G, all f_coll, cuts, Sigma_sub CI); sbatch (48 procs)
  wofig      cache/wo_figdata.npz   arrays of the wave-optics appendix figures (cl/wo_maps.py; independent of the run)
Plots: paper_figures.ipynb -> <run>/figures/ and other_figures/ (not tracked).
"""
import argparse
import json
import os
import time

import numpy as np

from cl.config import Config, load, run_name, cache_stamp, stamp_ok, SEL_KEYS
from cl.grids import Grids
from cl import cosmo as cc
from cl import subhalo as sh
from cl import tables as tb
from cl import xsec_go as go
from cl import tau as tu
from cl import hosts
from cl.xsec_wo import WO2_METHOD
from cl.population import MassModel, MadauDickinson, median_hyper, chirp_time

CACHE = 'cache'
OUT = 'mu_25'     # run directory (set in main() from --run / cl.config.run_name)
TAG = ''          # --tag: suffix of the population-dependent caches (tau, tau_variants, tau_gt, tdelay)
GTAG = ''         # y-grid suffix: the |mu_h| cuts are grid nodes, so runs with non-default cuts get their own y-dependent
                  # caches (tau, tau_variants, tau_gt, tdelay, selection, gSIS GO tables), e.g. '_mu5-25'


def grid_tag(cfg):
    d = Config()
    return '' if (cfg.mu_cut, cfg.mu_cut2) == (d.mu_cut, d.mu_cut2) else f'_mu{cfg.mu_cut:g}-{cfg.mu_cut2:g}'


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def get_cbar(force=False):
    path = f'{CACHE}/cbar.npz'
    if os.path.exists(path) and not force:
        return sh.CBar(**dict(np.load(path)))
    cb = sh.CBar(); np.savez(path, **cb.state())
    return cb


def stage_tables(cfg, g, force=False, force_wo2=False):
    path = f'{CACHE}/tables.npz'
    rg = None
    if os.path.exists(path) and not force:
        out = dict(np.load(path))
        rg = tu.ranges(cfg, g, get_cbar())                 # (kappa_s, r_s/xi_F, xi_E/xi_F) range of this run's population
        if not all(out[f'range_{k}'][0] <= lo * (1 + 1e-9) and hi <= out[f'range_{k}'][1] * (1 + 1e-9) for k, (lo, hi) in rg.items()):
            log('tables: the cached tables do not cover this population; rebuilding on the union of both ranges')
            rg = {k: (min(lo, out[f'range_{k}'][0]), max(hi, out[f'range_{k}'][1])) for k, (lo, hi) in rg.items()}
            return _build_tables(cfg, g, path, rg)
        if 'wo_nfw_ly_res' not in out:                      # resolved/unresolved split of the WO tables (cl/wo_split.py): cheap, reuses the tables
            from cl import wo_split
            log('tables: resolved/unresolved WO split')
            out.update(wo_split.build_split(out, cfg))
            np.savez(path, **out)
        if ('wo2_nfw_min_L' not in out or str(out.get('wo2_nfw_ell', 'printed')) != cfg.wo_nfw_ell
                or str(out.get('wo2_method', 'v12')) != WO2_METHOD or force_wo2):             # WO, current method (cl/xsec_wo.py): both branches
            log('tables: WO cross section (current method, both branches)')
            out.update(tb.build_wo2_tables(cfg, {k: out[f'range_{k}'] for k in ('ks', 'rs_xiF', 'xiE_xiF')}, log=log))
            np.savez(path, **out)
        if 'nfw_sad_T' not in out:                          # NFW saddle: outer critical curve (cl/xsec_go.py, ~1 min)
            log('tables: NFW saddle outer-caustic areas')
            out.update(go.build_nfw_sad_table(out['range_ks']))
            np.savez(path, **out)
        return _gsis_on_grid(cfg, g, out, path)
    log('tables: population ranges')
    return _build_tables(cfg, g, path, tu.ranges(cfg, g, get_cbar()))


def _build_tables(cfg, g, path, rg):
    log('  ', {k: (f'{v[0]:.3g}', f'{v[1]:.3g}') for k, v in rg.items()})
    out = tb.build_tables(cfg, g, rg, log=log)
    out.update({f'range_{k}': np.array(v) for k, v in rg.items()})
    out.update(tb.build_wo2_tables(cfg, rg, log=log))
    out.update(go.build_nfw_sad_table(rg['ks']))
    np.savez(path, **out)
    return _gsis_on_grid(cfg, g, out, path)


def _gsis_on_grid(cfg, g, out, path):
    """The gSIS GO tables are the only y-dependent tables: default grid -> stored in tables.npz (key gsis_y); other grids
    (non-default |mu_h| cuts) -> cache/tables_gsis{GTAG}.npz, so the shared tables.npz is never overwritten by such a run."""
    keys = ('gsis_go_min', 'gsis_go_sad', 'gsis_go_sad_deltoid')
    ok = lambda d: len(d['gsis_go_min']) == len(g.y) and ('gsis_y' not in d or np.array_equal(d['gsis_y'], g.y))
    if not GTAG:
        if not ok(out):
            log('tables: recomputing gSIS GO areas on the new y grid')
            out.update(tb.gsis_go_tables(cfg, g.y), gsis_y=g.y)
            np.savez(path, **out)
        return out
    pg = f'{CACHE}/tables_gsis{GTAG}.npz'
    gt = dict(np.load(pg)) if os.path.exists(pg) else None
    if gt is None or not ok(gt):
        log(f'tables: gSIS GO areas on the y grid of this run -> {pg}')
        gt = dict(tb.gsis_go_tables(cfg, g.y), gsis_y=g.y)
        np.savez(pg, **gt)
    return dict(out, **{k: gt[k] for k in keys})


def stage_tau(cfg, g, tables, force=False):
    path = f'{CACHE}/tau{TAG}{GTAG}.npz'
    ell = str(tables.get('wo2_nfw_ell', 'printed'))                 # WO table convention the cache was built with
    if (os.path.exists(path) and not force and 'I_nfw_wodom_sad' in np.load(path).files   # (older caches: no NFW saddle GO, no wodom)
            and str(np.load(path).get('wo2_nfw_ell', 'printed')) == ell
            and str(np.load(path).get('wo2_method', 'v12')) == str(tables.get('wo2_method', 'v12'))
            and str(np.load(path).get('nfw_mode', 'draft')) == cfg.nfw_mode       # NFW GO area convention
            and stamp_ok(np.load(path), cache_stamp(cfg, g))):             # y grid and subhalo population
        d = dict(np.load(path))
        I = {k[2:]: v for k, v in d.items() if k.startswith('I_')}
        dI = {k[3:]: v for k, v in d.items() if k.startswith('dI_')}
        return I, dI
    log('tau: integrating over subhalo mass and concentration')
    I, dI = tu.compute_I(cfg, g, get_cbar(), tables)
    np.savez(path, **{f'I_{k}': v for k, v in I.items()}, **{f'dI_{k}': v for k, v in dI.items()}, wo2_nfw_ell=np.array(ell),
             wo2_method=np.array(str(tables.get('wo2_method', 'v12'))), nfw_mode=np.array(cfg.nfw_mode), **cache_stamp(cfg, g))
    return I, dI


def rate_model(cfg, hp):
    return MadauDickinson(cfg.md_R0, cfg.md_gamma, cfg.md_kappa, cfg.md_zp)


def stage_selection(cfg, g, force=False):
    path = f'{CACHE}/selection{GTAG}.npz'
    if os.path.exists(path) and not force and stamp_ok(np.load(path), cache_stamp(cfg, g, SEL_KEYS)):
        return dict(np.load(path))
    from cl.selection import load_injections, Selection, branch_pdet
    hp = median_hyper(cfg.pop_file)
    mm = MassModel(hp)
    rm = rate_model(cfg, hp)
    log('selection: loading injections')
    inj = load_injections(cfg)
    S = Selection(inj, mm, cfg)
    # coefficients for the time-in-band accumulation: intrinsic lensed-image rate per (y, z_s) cell
    vdf = hosts.VDF(cfg)
    jac = g.wt[:, None] * g.zs[None, :]
    tauSL = (hosts.dtau_dzl(vdf, g.zl, g.zs[None, :]) * jac).sum(0)
    cell = (2 * g.y * g.trap_w(g.y))[:, None] * (rm.dN_dz(g.zs) * g.trap_w(g.zs) * tauSL)[None, :]
    coef = {'m': cell, 's': cell, 'both': cell}
    log('selection: P_b(y, z_s) and time-in-band weights')
    out, tbw = branch_pdet(S, g.y, g.zs, coef)
    log('selection: p_det(d_L_eff, z_s) table and unlensed checks')
    dle = np.geomspace(30.0, 1e5, 70)
    zs_tab = np.array([0.5, 1.0, 2.0, 3.0, 4.0, 6.0])
    pdt, ess = S.pdet_table(dle, zs_tab)
    zu = np.linspace(0.01, 3.0, 120)
    pd_unl = np.array([S.pdet_point(cc.d_L(z), z) for z in zu])
    # direct check of the estimator against shells of injections (rho_obs >= threshold at the injection's own z)
    z = inj['z']; N = float(inj['total_generated']); pz = np.exp(inj['lnpdraw_z'])
    wm = inj['weights'] * mm.p_m1m2(inj['mass1_source'], inj['mass2_source']) * np.exp(-inj['lnpdraw_m'])
    o = np.argsort(z); zz = z[o]
    cdf = np.concatenate([[0], np.cumsum(0.5 * (pz[o][1:] + pz[o][:-1]) * np.diff(zz))])
    det = inj['observed_phase_maximized_snr_net'] >= cfg.rho_det
    zchk = np.array([0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 1.6])
    direct = []
    for zc in zchk:
        a, b = 0.95 * zc, 1.05 * zc; s = (z > a) & (z < b)
        direct.append(np.sum(wm[s & det]) / (N * (np.interp(b, zz, cdf) - np.interp(a, zz, cdf))))
    resc = np.array([S.pdet_point(cc.d_L(zc), zc) for zc in zchk])
    # p_det vs true luminosity distance for fixed host magnifications (detector-frame masses at z(d_L))
    dLg = np.geomspace(100.0, 1e5, 90)
    zg = np.interp(dLg, cc.d_L(np.linspace(0, 15, 30001)), np.linspace(0, 15, 30001))
    for mu in (1, 2, 4, 10):
        out[f'pdet_mu{mu}'] = np.array([S.pdet_point(d / np.sqrt(mu), z) for d, z in zip(dLg, zg)])
    out.update(pdet_mu_dL=dLg, pdet_mu_z=zg)
    # unlensed p_det on the source-redshift grid (for the redshift-distribution figure)
    out['unl_pdet_zs'] = np.array([S.pdet_point(cc.d_L(z), z) for z in g.zs])
    # direct shell estimator vs. the rescaling estimator, for lensed sources (masses redshifted to z_s)
    chk = []
    for zs_ in (1.0, 2.0, 4.0):
        for dle_ in (400.0, 1000.0, 2000.0, 4000.0, 8000.0):
            ps, n = S.pdet_shell(dle_, zs_)
            chk.append((zs_, dle_, ps, S.pdet_point(dle_, zs_), n))
    out['chk2'] = np.array(chk)             # columns: z_s, d_L_eff, shell, rescaled, N_shell
    # time in band
    T = chirp_time(S.mc_det, cfg.f_band)
    w_unl = wm * rm.dN_dz(z) / pz * det
    out.update(pdet_dle=dle, pdet_zs=zs_tab, pdet_table=pdt, pdet_ess=ess, unl_z=zu, unl_pdet=pd_unl,
               chk_z=zchk, chk_direct=np.array(direct), chk_rescaled=resc,
               cal_x=S.cal_x, cal_p=S.cal_p, cal_edges=S.cal_edges, cal_n=S.cal_n,
               unl_rate=np.trapezoid(rm.dN_dz(zu) * pd_unl, zu),
               tband_T=T, tband_w_m=tbw['m'], tband_w_s=tbw['s'], tband_w_both=tbw['both'], tband_w_unl=w_unl)
    # compact time-in-band histograms (the per-injection arrays are large)
    edges = np.linspace(-1.5, 2.5, 161)
    lT = np.log10(T)
    for k in ('m', 's', 'both', 'unl'):
        out[f'tband_hist_{k}'] = np.histogram(lT, edges, weights=out[f'tband_w_{k}'])[0]
        wv = out[f'tband_w_{k}']
        oo = np.argsort(T); cw = np.cumsum(wv[oo]); cw /= cw[-1]
        out[f'tband_q_{k}'] = np.interp([0.05, 0.16, 0.5, 0.84, 0.95], cw, T[oo])
        out[f'tband_mean_{k}'] = np.sum(wv * T) / np.sum(wv)
        del out[f'tband_w_{k}']
    out['tband_edges'] = edges
    del out['tband_T']
    np.savez(path, **out)
    return out


def stage_deliver(cfg, g, I, sel, tables):
    """Deliverables: event-level p(CL | sigma_v, |mu_h| < 5), rates, distributions."""
    from cl import deliver
    hp = median_hyper(cfg.pop_file)
    rm = rate_model(cfg, hp)
    path = f'{CACHE}/tau_variants{TAG}{GTAG}.npz'
    others = [m for m in ('exact', 'extent', 'draft') if m != cfg.nfw_mode]
    if (os.path.exists(path) and set(others) <= set(np.load(path).files)
            and stamp_ok(np.load(path), cache_stamp(cfg, g))):
        V = dict(np.load(path))
    else:
        log('deliver: optical depths with the approximate NFW areas')
        V = {mode: tu.compute_I(cfg, g, get_cbar(), tables, nfw_mode=mode)[0]['nfw_go']
             for mode in ('exact', 'extent', 'draft') if mode != cfg.nfw_mode}
        np.savez(path, **V, **cache_stamp(cfg, g))
    ratio = np.where(tables['gsis_go_sad'] > 0,
                     tables['gsis_go_sad_deltoid'] / np.maximum(tables['gsis_go_sad'], 1e-300), 0.0)
    variants = {f'nfw_{m}': dict(I, nfw_go=V[m]) for m in others}
    variants.update({'sad_deltoid': dict(I, gsis_go_sad=I['gsis_go_sad'] * ratio[:, None, None]),
                     'fiducial': I, f'nfw_{cfg.nfw_mode}': I})
    pg = f'{CACHE}/tau_gt{TAG}{GTAG}.npz'                                     # optical depth from subhalos above cfg.m_split
    if (os.path.exists(pg) and float(np.load(pg)['m_split']) == cfg.m_split and np.load(pg)['nfw_go'].shape == I['nfw_go'].shape
            and 'nfw_wodom_sad' in np.load(pg).files and str(np.load(pg).get('wo2_nfw_ell', 'printed')) == str(tables.get('wo2_nfw_ell', 'printed'))
            and str(np.load(pg).get('wo2_method', 'v12')) == str(tables.get('wo2_method', 'v12'))
            and str(np.load(pg).get('nfw_mode', 'draft')) == cfg.nfw_mode and stamp_ok(np.load(pg), cache_stamp(cfg, g))):
        I_gt = {k: v for k, v in np.load(pg).items()
                if k not in ('m_split', 'wo2_nfw_ell', 'wo2_method', 'nfw_mode', 'stamp_y', 'stamp_cfg')}
    else:
        log(f'deliver: optical depths from subhalos above {cfg.m_split:g} Msun')
        I_gt = tu.compute_I(cfg, g, get_cbar(), tables, m_lo=cfg.m_split)[0]
        np.savez(pg, m_split=cfg.m_split, wo2_nfw_ell=np.array(str(tables.get('wo2_nfw_ell', 'printed'))),
                 wo2_method=np.array(str(tables.get('wo2_method', 'v12'))),
                 nfw_mode=np.array(cfg.nfw_mode), **I_gt, **cache_stamp(cfg, g))
    res, summ = deliver.run(cfg, g, I, sel, rm, tables, get_cbar(), log=log, I_variants=variants, I_gt=I_gt)
    summ['config'] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.asdict().items()}
    np.savez(f'{OUT}/deliverables.npz', **res)
    with open(f'{OUT}/deliverables.json', 'w') as fh:
        json.dump(summ, fh, indent=1, default=float)
    write_macros(cfg, summ, sel)
    return res, summ


def write_macros(cfg, summ=None, sel=None):
    """<run>/macros.tex and the tables <run>/CL.tex, CL_WO.tex, SL.tex from the deliverables (+ time delays if computed)."""
    from cl import macros
    if summ is None:
        with open(f'{OUT}/deliverables.json') as fh:
            summ = json.load(fh)
    extra = {}
    if sel is not None:
        extra['RdetUnlensedOfour'] = float(sel['unl_rate'])
    tdp = f'{OUT}/tdelay.json'
    if os.path.exists(tdp):
        with open(tdp) as fh:
            extra.update(json.load(fh).get('macros', {}))
    vals = macros.collect(summ, cfg, extra)
    macros.write_macros(vals, f'{OUT}/macros.tex')
    macros.write_tables(f'{OUT}/tables.tex', vals)
    log(f'macros: {len(vals)} numbers -> {OUT}/macros.tex')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['tables', 'tau', 'selection', 'deliver', 'wheresel', 'rclm', 'tdelay', 'macros', 'wofig',
                                      'all'])
    ap.add_argument('--config', default=None)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--tag', default=None, help='suffix of the population-dependent caches (default: the config\'s `tag`)')
    ap.add_argument('--run', default=None, help='output directory (default: the config\'s `run`, else cl.config.run_name, '
                                                'e.g. mu_25)')
    a = ap.parse_args()
    os.makedirs(CACHE, exist_ok=True)
    global TAG, OUT, GTAG
    cfg = load(a.config)
    TAG = cfg.tag if a.tag is None else a.tag
    GTAG = grid_tag(cfg)
    OUT = a.run or cfg.run or run_name(cfg, TAG)
    os.makedirs(f'{OUT}/figures', exist_ok=True)
    log(f'run directory: {OUT}/')
    g = Grids(cfg)
    st = a.stage
    tables = stage_tables(cfg, g, force=a.force and st == 'tables')
    if st == 'tables':
        return
    if st == 'wofig':
        from cl import wo_maps
        log('wofig: wave-optics figure arrays -> cache/wo_figdata.npz')
        np.savez_compressed(f'{CACHE}/wo_figdata.npz', **wo_maps.build_figdata(cfg, get_cbar(), log=log))
        log('wofig: done')
        return
    I, dI = stage_tau(cfg, g, tables, force=a.force and st == 'tau')
    if st == 'tau':
        return
    sel = stage_selection(cfg, g, force=a.force and st == 'selection')
    if st == 'selection':
        return
    if st == 'wheresel':
        from cl import deliver
        log('wheresel: per-mass-bin optical depths for all z_s')
        from dataclasses import replace
        cfg_w = cfg if cfg.where_unres else replace(cfg, a_unres_xiF2=0.0)   # attribution without the unresolved-NFW WO term
        Pm = tu.compute_perm_all(cfg_w, g, get_cbar(), tables)
        W = deliver.where_from_selected(cfg, g, I, Pm, sel, rate_model(cfg, median_hyper(cfg.pop_file)))
        np.savez(f'{OUT}/where_sel.npz', **W)
        log('wheresel: done')
        return
    if st == 'rclm':
        from cl import deliver
        log('rclm: per-mass-bin optical depths for all z_s -> dR_CL/dlog10 M_sh')
        Pm = tu.compute_perm_all(cfg, g, get_cbar(), tables)
        W = deliver.rate_vs_msh(cfg, g, I, Pm, sel, rate_model(cfg, None))
        np.savez(f'{OUT}/R_CL_Msh.npz', **W)
        log('rclm: done')
        return
    if st == 'tdelay':
        from cl import timedelay as td
        res, summ = td.run_stage(cfg, g, I, sel, tables, rate_model(cfg, None), get_cbar(), cache=CACHE, out=OUT,
                                 tag=TAG + GTAG, force=a.force, log=log, stamp=cache_stamp(cfg, g))
        log('tdelay:', summ['macros'])
        write_macros(cfg, sel=sel)
        return
    if st == 'macros':
        write_macros(cfg, sel=sel)
        return
    log('deliver')
    stage_deliver(cfg, g, I, sel, tables)
    if st == 'all':
        from cl import timedelay as td
        td.run_stage(cfg, g, I, sel, tables, rate_model(cfg, None), get_cbar(), cache=CACHE, out=OUT, tag=TAG + GTAG, log=log,
                     stamp=cache_stamp(cfg, g))
        write_macros(cfg, sel=sel)
    log('done')


if __name__ == '__main__':
    main()
