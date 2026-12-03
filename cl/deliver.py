"""Primary deliverables: event-level p(CL) vs host velocity dispersion, conditioned on |mu_h|.

Conventions
-----------
* A lensed *event* is one source behind an SIS host at source offset y = |u - 1| in (0, 1), p(y) = 2y. It has a
  minimum image (|mu_m| = (1+y)/y) and a saddle image (|mu_s| = (1-y)/y = |mu_m| - 2).
* Each image b is compound lensed with probability c_b = 1 - exp(-tau_b) (independent subhalo populations at the
  two image positions).
* Event-level conditioning on |mu_h| < mu_c means both images have |mu_h| < mu_c, i.e. |mu_m| < mu_c,
  y > 1/(mu_c - 1). Per-branch numbers condition on the image's own magnification.
* Probabilities are *conditional* on the region (renormalized):
    intr : p = < c_m + c_s - c_m c_s >                                  (either image CL'd)
    det  : p = < P_m c_m + P_s c_s - P_b c_m c_s > / < P_m + P_s - P_b >  (a detected image is CL'd, given >= 1
                                                                         image detected)
    both : p = < P_b (c_m + c_s - c_m c_s) > / < P_b >                   (either image CL'd, given both detected)
  with <.> = int dy 2y [region] dz_s dN/dz_s int dz_l dtau_SL/dz_l dsigma; P_m, P_s, P_b = P(minimum / saddle /
  both detected). At fixed sigma the lens weight is dV_c/dz (D_ls/D_s)^2 at that sigma; no host-mass weighting.
* Rates [yr^-1] are the same integrals without the denominator (O4a+O4b sensitivity).
"""
import numpy as np

from . import cosmo as cc
from . import hosts
from . import tau as tu
from .grids import Grids
from .rates import tau0
from .subhalo import G_scaling
from .tables import gsis_go_tables

DEFS = ('GO', 'WO', 'GO+WO', 'max')     # 'max': per-subhalo max(A_GO, A_WO) (cl/tau.py)
FID = 'max'                              # fiducial cross section (distributions, mass split, attribution maps)
LN10 = np.log(10.0)


def masked_w(y, ycut):
    """Trapezoid weights of p(y) = 2y on y >= ycut (ycut must be a grid point; 0 = no cut)."""
    w = np.zeros_like(y)
    s = y >= ycut * (1 - 1e-12)
    w[s] = 2 * y[s] * Grids.trap_w(y[s])
    return w


def _either(cm, cs):
    return cm + cs - cm * cs


class Deliver:
    def __init__(self, cfg, g, I, sel, rate_model, sigmas):
        self.cfg, self.g, self.I = cfg, g, I
        self.sig = sigmas
        vdf = hosts.VDF(cfg)
        jac = g.wt[:, None] * g.zs[None, :]
        ws = g.trap_w(g.sigma)
        self.L = (hosts.dtau_dzl_dsigma(vdf, g.sigma[None, None, :], g.zl[:, :, None], g.zs[None, :, None])
                  * jac[:, :, None] * ws[None, None, :])                       # (nt, nz, nsig)
        self.G = G_scaling(hosts.M_host_of_sigma(g.sigma[None, None, :], g.zl[:, :, None]), g.zl[:, :, None], cfg)
        self.dNdz = rate_model.dN_dz(g.zs)
        self.zw = self.dNdz * g.trap_w(g.zs)                                      # (nz,)
        self.tau_SL = self.L.sum((0, 2))
        y = g.y
        k1, k2 = cfg.cut_keys                                                     # 'mu5', 'mu10' (comparison, fiducial)
        self.wcut = {'ev': {k1: masked_w(y, g.y_cut_min), k2: masked_w(y, g.y_cut_min2), 'all': masked_w(y, 0)},
                     'm': {k1: masked_w(y, g.y_cut_min), k2: masked_w(y, g.y_cut_min2), 'all': masked_w(y, 0)},
                     's': {k1: masked_w(y, g.y_cut_sad), k2: masked_w(y, g.y_cut_sad2), 'all': masked_w(y, 0)}}
        one = np.ones((len(y), len(g.zs)))
        self.P = {'m': sel['P_m'], 's': sel['P_s'], 'b': sel['P_both'], '1': one}

    # ---- helpers
    def _c(self, f, d, b, sigma_sh):
        t0 = tau0(self.I, f, d, b, self.g.y, sigma_sh)                          # (ny, nt, nz)
        return -np.expm1(-t0[..., None] * self.G[None])                          # (ny, nt, nz, nsig)

    def _sum(self, wy, Pyz, X, keep):
        """sum_y,t,z,sigma wy P X L zw, keeping axis 'sig', 'zs', 'y' or none."""
        A = wy[:, None, None, None] * Pyz[:, None, :, None] * self.L[None] * self.zw[None, None, :, None]
        if X is not None:
            A = A * X
        if keep == 'sig':
            return A.sum((0, 1, 2))
        if keep == 'zs':
            return A.sum((0, 1, 3))
        if keep == 'y':
            return A.sum((1, 2, 3))
        return float(A.sum())

    def event(self, cm, cs, sel, cut, keep='sig'):
        """(num, den) of the event-level probability; see module docstring."""
        w = self.wcut['ev'][cut]
        P = self.P
        if sel == 'intr':
            return self._sum(w, P['1'], _either(cm, cs), keep), self._sum(w, P['1'], None, keep)
        if sel == 'det':
            num = (self._sum(w, P['m'], cm, keep) + self._sum(w, P['s'], cs, keep)
                   - self._sum(w, P['b'], cm * cs, keep))
            den = self._sum(w, P['m'], None, keep) + self._sum(w, P['s'], None, keep) - self._sum(w, P['b'], None, keep)
            return num, den
        return self._sum(w, P['b'], _either(cm, cs), keep), self._sum(w, P['b'], None, keep)

    def event_share(self, cm, cs, sm, ss, sel, cut):
        """Numerator of the event-level p(CL) attributed to a subset of subhalos whose share of the optical depth of
        branch b is s_b(y, z_l, z_s) (the attribution is tau-weighted: p = 1 - e^-tau, tau = sum of the subhalo
        contributions; the double-CL term takes the event-level share). Denominators are those of `event`."""
        w, P = self.wcut['ev'][cut], self.P
        tm, ts = -np.log1p(-np.minimum(cm, 1 - 1e-15)), -np.log1p(-np.minimum(cs, 1 - 1e-15))
        se = np.where(tm + ts > 0, (tm * sm + ts * ss) / np.maximum(tm + ts, 1e-300), 0.0)
        if sel == 'intr':
            return self._sum(w, P['1'], _either(cm, cs) * se, None)
        if sel == 'det':
            return (self._sum(w, P['m'], cm * sm, None) + self._sum(w, P['s'], cs * ss, None)
                    - self._sum(w, P['b'], cm * cs * se, None))
        return self._sum(w, P['b'], _either(cm, cs) * se, None)

    def branch(self, c, b, sel, cut, keep=None):
        """(R_CL, R_hL) for images of branch b: sel 'intr' (no selection) or 'det' (that image detected)."""
        w = self.wcut[b][cut]
        Pyz = self.P['1'] if sel == 'intr' else self.P[b]
        return self._sum(w, Pyz, c, keep), self._sum(w, Pyz, None, keep)


def _shares(D, cm, cs, sh_, f, cuts):
    """Fraction of the CL rate / p(CL) (per branch b = m, s, per event ev; O4 'det', 3G 'intr') carried by a subset of
    subhalos whose share of branch b's optical depth is sh_[b] (y, t, z_s, 1); tau-weighted attribution.
    Per branch the fraction is the same for p(CL) and R_CL (common denominator R_SL)."""
    out = {}
    for s_ in ('intr', 'det'):
        for cut in cuts:
            for b, c in (('m', cm), ('s', cs)):
                Rc = D.branch(c, b, s_, cut)[0]
                Rg = D.branch(c * sh_[b], b, s_, cut)[0]
                out[f'frac_{b}_{s_}_f{f:g}_{cut}'] = Rg / Rc if Rc > 0 else 0.0
            num = D.event_share(cm, cs, sh_['m'], sh_['s'], s_, cut)
            tot = D.event(cm, cs, s_, cut, keep=None)[0]
            out[f'frac_ev_{s_}_f{f:g}_{cut}'] = num / tot if tot > 0 else 0.0
    return out


def run(cfg, g, I, sel, rate_model, tables, cbar, log=print, I_variants=None, I_gt=None):
    """Everything for the revised figures and numbers. Returns (arrays, summary)."""
    D = Deliver(cfg, g, I, sel, rate_model, g.sigma)
    CUTS = (*cfg.cut_keys, 'all')
    sigs = {'mid': cfg.sigma_sh, 'lo': 10**(cfg.log10_sigma_sh - cfg.log10_sigma_sh_lo),
            'hi': 10**(cfg.log10_sigma_sh + cfg.log10_sigma_sh_hi)}
    res = dict(sigma=g.sigma, y=g.y, zs=g.zs, Mh_sigma_zl05=hosts.M_host_of_sigma(g.sigma, cfg.zl_fixed))
    summ = {'rates': {}, 'p_event': {}, 'p_branch': {}, 'mu_stats': {}}
    zero = np.zeros((len(g.y), len(g.t), len(g.zs), len(g.sigma)))

    # ---------------- strongly lensed rates (per branch and event level)
    for b in ('m', 's'):
        for s_ in ('intr', 'det'):
            for cut in CUTS:
                summ['rates'][f'R_hL_{b}_{s_}_{cut}'] = D.branch(None, b, s_, cut)[1]
    for s_ in ('intr', 'det', 'both'):
        for cut in CUTS:
            summ['rates'][f'R_hL_event_{s_}_{cut}'] = D.event(zero, zero, s_, cut, keep=None)[1]

    # ---------------- CL: event-level p(sigma), rates, per-branch rates
    log('deliver: event-level p(CL | sigma_v) and rates')
    for f in cfg.f_coll:
        for d in DEFS:
            for sk, sv in sigs.items():
                cm = D._c(f, d, 'm', sv)
                cs = D._c(f, d, 's', sv)                          # both branches have GO and WO
                for s_ in ('intr', 'det', 'both'):
                    for cut in CUTS:
                        num, den = D.event(cm, cs, s_, cut, 'sig')
                        key = f'pev_{d}_f{f:g}_{s_}_{cut}_{sk}'
                        res[key + '_num'], res[key + '_den'] = num, den
                        summ['p_event'][key] = float(num.sum() / den.sum())
                        if True:                                          # all Sigma_sub edges (p(CL | z_s) bands)
                            nz, dz = D.event(cm, cs, s_, cut, 'zs')
                            res[key + '_numzs'], res[key + '_denzs'] = nz, dz
                        if s_ == 'both':
                            summ['rates'][f'R_CL_either_given_both_{d}_f{f:g}_{cut}_{sk}'] = float(num.sum())
                for b, c in (('m', cm), ('s', cs)):
                    for s_ in ('intr', 'det'):
                        for cut in CUTS:
                            Rc, Rh = D.branch(c, b, s_, cut)
                            summ['rates'][f'R_CL_{b}_{s_}_{d}_f{f:g}_{cut}_{sk}'] = Rc
                            summ['p_branch'][f'p_{b}_{s_}_{d}_f{f:g}_{cut}_{sk}'] = Rc / Rh if Rh > 0 else 0.0
                # magnification and redshift distributions (fiducial cross section FID, central Sigma_sh)
                if d == FID:
                    suf = '' if sk == 'mid' else f'_{sk}'                     # Sigma_sub edges: suffix _lo / _hi
                    for cut in CUTS:
                        for s_ in ('det', 'intr'):                     # O4 (detected images) and 3G (all images)
                            rz = sum(D.branch(c, b, s_, cut, keep='zs')[0] for b, c in (('m', cm), ('s', cs)))
                            res[f'dRdz_CL_{s_}_f{f:g}_{cut}{suf}'] = rz / g.trap_w(g.zs)
                    # event-level p(CL | |mu_m|) marginalized over z_l, z_s, sigma_v (O4: 'det'; 3G: 'intr')
                    for s_ in ('intr', 'det'):
                        num, den = D.event(cm, cs, s_, 'all', keep='y')
                        res[f'pmu_{s_}_f{f:g}{suf}_num'], res[f'pmu_{s_}_f{f:g}{suf}_den'] = num, den
                    for b, c in (('m', cm), ('s', cs)):
                        for s_ in ('intr', 'det'):
                            Pyz = D.P['1'] if s_ == 'intr' else D.P[b]
                            res[f'dR_y_CL_{b}_{s_}_f{f:g}{suf}'] = D._sum(D.wcut[b]['all'], Pyz, c, 'y')
                    res[f'dR_y_CL_either_both_f{f:g}{suf}'] = D._sum(D.wcut['ev']['all'], D.P['b'], _either(cm, cs), 'y')
    # ---------------- fraction of p(CL) from subhalos with m > cfg.m_split (FID, central Sigma_sh). The share of each
    # cell's optical depth from m > m_split is I_gt / I (it does not depend on Sigma_sh, G(M_h, z_l) or |mu_h|).
    if I_gt is not None:
        log(f'deliver: fraction of p(CL) from subhalos above {cfg.m_split:g} Msun')
        summ['mass_split'] = {'m_split': cfg.m_split}
        for f in cfg.f_coll:
            t_all = {b: tau0(I, f, FID, b, g.y, 1.0) for b in ('m', 's')}
            t_gt = {b: tau0(I_gt, f, FID, b, g.y, 1.0) for b in ('m', 's')}
            sh_ = {b: np.where(t_all[b] > 0, t_gt[b] / np.maximum(t_all[b], 1e-300), 0.0)[..., None] for b in ('m', 's')}
            cm = D._c(f, FID, 'm', sigs['mid'])
            cs = D._c(f, FID, 's', sigs['mid'])
            summ['mass_split'].update(_shares(D, cm, cs, sh_, f, CUTS))
        for k, v in summ['mass_split'].items():
            res['massfrac_' + k] = np.float64(v)
    # ---------------- fraction of p(CL) (FID = 'max') from subhalos whose WO cross section exceeds their GO one, per branch
    # and per event, central Sigma_sh. Same tau-weighted attribution as the mass split, with share tau_wodom / tau_max.
    if FID == 'max':
        log('deliver: fraction of p(CL) from WO-dominated subhalos (A_WO > A_GO)')
        summ['wo_dom'] = {}
        for f in cfg.f_coll:
            t_all = {b: tau0(I, f, 'max', b, g.y, 1.0) for b in ('m', 's')}
            t_wd = {b: tau0(I, f, 'wodom', b, g.y, 1.0) for b in ('m', 's')}
            sh_ = {b: np.where(t_all[b] > 0, t_wd[b] / np.maximum(t_all[b], 1e-300), 0.0)[..., None] for b in ('m', 's')}
            cm = D._c(f, 'max', 'm', sigs['mid'])
            cs = D._c(f, 'max', 's', sigs['mid'])
            summ['wo_dom'].update(_shares(D, cm, cs, sh_, f, CUTS))
        for k, v in summ['wo_dom'].items():
            res['wodomfrac_' + k] = np.float64(v)
    for b in ('m', 's'):
        for s_ in ('intr', 'det'):
            res[f'dR_y_hL_{b}_{s_}'] = D._sum(D.wcut[b]['all'], D.P['1'] if s_ == 'intr' else D.P[b], None, 'y')
    res['dR_y_hL_both'] = D._sum(D.wcut['ev']['all'], D.P['b'], None, 'y')
    # convert per-cell sums to dR/dlog10|mu| for each branch's own magnification
    tw = Grids.trap_w(g.y)
    jm, js = g.y * (1 + g.y) * LN10, g.y * (1 - g.y) * LN10            # |dy/dlog10 mu|
    for k in [k for k in res if k.startswith('dR_y_')]:
        jac = js if ('_s_' in k) else jm
        res['dRdlogmu_' + k[5:]] = res[k] / tw * jac
    res['mu_m'], res['mu_s'] = (1 + g.y) / g.y, (1 - g.y) / g.y
    for k in [k for k in res if k.startswith('dR_y_')]:
        mu = res['mu_s'] if '_s_' in k else res['mu_m']
        W = res[k]
        if W.sum() <= 0:
            continue
        o = np.argsort(mu); cw = np.cumsum(W[o]) / W.sum()
        q = np.interp([0.16, 0.5, 0.84], cw, mu[o])
        summ['mu_stats'][k[5:]] = dict(total_per_yr=float(W.sum()), median=float(q[1]), q16=float(q[0]),
                                       q84=float(q[2]), mean=float(np.sum(W * mu) / W.sum()),
                                       frac_gt5=float(W[mu > 5].sum() / W.sum()),
                                       frac_gt10=float(W[mu > 10].sum() / W.sum()))

    # ---------------- WO share of the total (GO+WO) rates and probabilities (both branches have a WO term); per branch
    # also the ratio of the WO-only to the GO-only rate (which definition dominates) and 'max' relative to GO+WO
    summ['wo_share'] = {}
    R = summ['rates']
    for f in cfg.f_coll:
        for cut in CUTS:
            for s_ in ('intr', 'det'):
                r_ = lambda b, d: R[f'R_CL_{b}_{s_}_{d}_f{f:g}_{cut}_mid']
                tot = r_('m', 'GO+WO') + r_('s', 'GO+WO')
                wo = r_('m', 'WO') + r_('s', 'WO')
                summ['wo_share'][f'R_CL_{s_}_f{f:g}_{cut}'] = wo / tot if tot > 0 else 0.0
                for b in ('m', 's'):
                    t_, w_, g_ = r_(b, 'GO+WO'), r_(b, 'WO'), r_(b, 'GO')
                    summ['wo_share'][f'R_CL_{b}_{s_}_f{f:g}_{cut}'] = w_ / t_ if t_ > 0 else 0.0
                    summ['wo_share'][f'WO_over_GO_{b}_{s_}_f{f:g}_{cut}'] = w_ / g_ if g_ > 0 else np.inf
                    summ['wo_share'][f'max_over_GOWO_{b}_{s_}_f{f:g}_{cut}'] = r_(b, 'max') / t_ if t_ > 0 else 0.0
            for s_ in ('intr', 'det', 'both'):
                a = summ['p_event'][f'pev_WO_f{f:g}_{s_}_{cut}_mid']; b = summ['p_event'][f'pev_GO+WO_f{f:g}_{s_}_{cut}_mid']
                summ['wo_share'][f'p_event_{s_}_f{f:g}_{cut}'] = a / b if b > 0 else 0.0

    # ---------------- source-redshift rates
    Pm, Ps = sel['P_m'], sel['P_s']
    wall = masked_w(g.y, 0)
    res['dRdz_intrinsic'] = D.dNdz
    res['dRdz_lensed_intr_events'] = D.dNdz * D.tau_SL
    res['dRdz_lensed_det_images'] = D.dNdz * D.tau_SL * ((wall[:, None] * (Pm + Ps)).sum(0))
    res['dRdz_lensed_det_m'] = D.dNdz * D.tau_SL * ((wall[:, None] * Pm).sum(0))
    res['dRdz_lensed_det_s'] = D.dNdz * D.tau_SL * ((wall[:, None] * Ps).sum(0))
    for cut in cfg.cut_keys:
        for lab, sgn in (('lt', 1), ('gt', -1)):
            r = 0
            for b, Pb in (('m', Pm), ('s', Ps)):
                wb = D.wcut[b][cut] if sgn > 0 else wall - D.wcut[b][cut]
                r = r + D.dNdz * D.tau_SL * ((wb[:, None] * Pb).sum(0))
            res[f'dRdz_lensed_det_images_{lab}{cut[2:]}'] = r
    for cut in cfg.cut_keys:                                               # 3G: all lensed images, own-|mu| cut
        res[f'dRdz_lensed_intr_images_lt{cut[2:]}'] = D.dNdz * D.tau_SL * sum(D.wcut[b][cut].sum() for b in ('m', 's'))
    res['dRdz_unlensed_det'] = D.dNdz * (1 - D.tau_SL) * sel['unl_pdet_zs']
    res['dRdz_total_det'] = res['dRdz_unlensed_det'] + res['dRdz_lensed_det_images']

    # ---------------- area-approximation variants (rates and VDF-averaged p, |mu_h| < 5 and < 10)
    if I_variants:
        log('deliver: area-approximation variants')
        var = {}
        for vname, Iv in I_variants.items():
            Dv = Deliver(cfg, g, Iv, sel, rate_model, g.sigma)
            for f in cfg.f_coll:
                cm = Dv._c(f, 'GO', 'm', cfg.sigma_sh)
                cs = Dv._c(f, 'GO', 's', cfg.sigma_sh)
                for cut in CUTS:
                    var[f'{vname}_f{f:g}_R_m_det_{cut}'] = Dv.branch(cm, 'm', 'det', cut)[0]
                    var[f'{vname}_f{f:g}_R_s_det_{cut}'] = Dv.branch(cs, 's', 'det', cut)[0]
                    for s_ in ('intr', 'det'):
                        n_, d_ = Dv.event(cm, cs, s_, cut, None)
                        var[f'{vname}_f{f:g}_p_event_{s_}_{cut}'] = n_ / d_
        summ['area_variants'] = var

    # ---------------- fixed geometry (z_s = 2, z_l = 0.5), intrinsic
    log('deliver: fixed geometry z_s = 2, z_l = 0.5')
    fx, fsum = fixed_geometry(cfg, tables, cbar, sigs)
    res.update(fx); summ['fixed_geometry'] = fsum

    # ---------------- technical outputs (formerly the legacy 'rates' stage): figures subhalo_properties, tau_fiducial
    r_, c_ = technical(cfg, g, I, sel, tables, cbar, D)
    res.update(r_); summ['checks'] = c_
    return res, summ


def technical(cfg, g, I, sel, tables, cbar, D):
    """Per-y optical depth at the fiducial geometry (z_s = cfg.zs_fixed, t-node nearest z_l = cfg.zl_fixed), p(z_l | z_s),
    subhalo properties vs mass, and consistency checks (SIS optical depth vs analytic, p_det estimator, time in band)."""
    res = {}
    j = g.i_zs_fixed
    it = int(np.argmin(np.abs(g.zl[:, j] - cfg.zl_fixed)))
    res['fid_zl'] = g.zl[it, j]
    for k, v in I.items():
        res[f'I_fid_{k}'] = v[:, it, j]
    res['p_zl_given_zs2'] = (D.L[:, j, :].sum(1) / (g.wt * g.zs[j])) / D.tau_SL[j]
    m = np.geomspace(cfg.m_min, cfg.m_max, 200)
    res.update({f'shprop_{k}': v for k, v in tu.subhalo_properties(cfg, cbar, cfg.zl_fixed, cfg.zs_fixed, m).items()})
    res['shprop_m'] = m
    jac = g.wt[:, None] * g.zs[None, :]
    tau_an = (hosts.dtau_dzl(hosts.VDF(cfg), g.zl, g.zs[None, :]) * jac).sum(0)
    checks = dict(tau_SL_zs2=float(D.tau_SL[j]), tau_SL_zs2_analytic=float(tau_an[j]),
                  unlensed_det_rate=float(sel['unl_rate']),
                  pdet_direct_vs_rescaled=dict(z=sel['chk_z'].tolist(), direct=sel['chk_direct'].tolist(),
                                               rescaled=sel['chk_rescaled'].tolist()),
                  tband={k: dict(mean=float(sel[f'tband_mean_{k}']), q05_16_50_84_95=sel[f'tband_q_{k}'].tolist())
                         for k in ('m', 's', 'both', 'unl')},
                  wo_norms=tables['wo_norms'].tolist())
    return res, checks


def where_from_selected(cfg, g, I, P, sel, rate_model, mu_map=None, sigma_sh=None):
    """d^2R / d|mu_m| dlog10 M [yr^-1] of detected CL events (FID), full population (VDF, z_l, z_s integrated)
    with selection effects: each branch weighted by the detection probability of its own image, both branches
    placed at the minimum-image magnification |mu_m| = (1 + y) / y of the source.  Returns {f: (n_mu, n_m)}."""
    D = Deliver(cfg, g, I, sel, rate_model, g.sigma)
    sv = cfg.sigma_sh if sigma_sh is None else sigma_sh
    mu_map = np.geomspace(1.0, max(10.0, cfg.mu_cut2), 121) if mu_map is None else mu_map   # up to the run's cut
    y = g.y; tw = Grids.trap_w(y)
    out = {'mu': mu_map, 'm': g.m}
    comps = {0.0: dict(m=('nfw_max',), s=('nfw_max_sad',)),                 # FID = 'max'
             1.0: dict(m=('gsis_max',), s=('gsis_max_sad',))}
    for f, cb in comps.items():
        Rym = np.zeros((len(y), len(g.m)))
        for b in ('m', 's'):
            if not cb[b]:
                continue
            c = D._c(f, FID, b, sv)                                              # (ny, nt, nz, nsig) = 1 - exp(-tau)
            A = (D.wcut[b]['all'][:, None, None, None] * D.P[b][:, None, :, None] * D.L[None] * D.zw[None, None, :, None] * c).sum(-1)
            Ic = sum(I[k] for k in cb[b]); Pc = sum(P[k] for k in cb[b])        # (ny, nt, nz), (ny, nt, nz, nm)
            frac = np.where(Ic[..., None] > 0, Pc / np.maximum(Ic[..., None], 1e-300), 0.0)
            Rym += np.einsum('ytz,ytzm->ym', A, frac)
        dens_y = Rym / tw[:, None]                                               # per unit y (y = 1 / (|mu_m| - 1))
        ok = mu_map > 2
        yy = 1 / (mu_map[ok] - 1)
        ly = np.log(y)
        H = np.zeros((len(mu_map), len(g.m)))
        for k in range(len(g.m)):
            H[ok, k] = np.interp(np.log(yy), ly, dens_y[:, k]) * yy**2           # dy/d|mu| = y^2
        out[f'f{f:g}'] = H * LN10 / g.wlnm[None, :]                              # per dex in M (wlnm: trapezoid weights, half at the ends)
        out[f'f{f:g}_check'] = Rym.sum(1)
    return out


def rate_vs_msh(cfg, g, I, P, sel, rate_model, cuts=None):
    """dR_CL/dlog10 M_sh [yr^-1 per dex] of compound-lensed images (FID; minimum + saddle images summed, as in
    dRdz_CL), O4 ('det': that image detected) and 3G ('intr'), for every f_coll, |mu_h| cut and Sigma_sub edge.
    Attribution is tau-weighted: an image with tau = sum_m tau_m contributes (1 - e^-tau) tau_m / tau to mass bin m.
    The share tau_m / tau = P_b,m / I_b depends only on (y, z_l, z_s) and f_coll (not on Sigma_sub, G or |mu_h|), and
    P (from tau.compute_perm_all with the same cfg) sums over m to I, so int dlog10 M reproduces the R_CL totals.
    Keys: dRdlogM_CL_{det|intr}_f{f}_{cut}[_lo|_hi], plus R_CL_* (totals) for the check."""
    cuts = cuts or (*cfg.cut_keys, 'all')
    D = Deliver(cfg, g, I, sel, rate_model, g.sigma)
    sigs = {'mid': cfg.sigma_sh, 'lo': 10**(cfg.log10_sigma_sh - cfg.log10_sigma_sh_lo),
            'hi': 10**(cfg.log10_sigma_sh + cfg.log10_sigma_sh_hi)}
    nm = len(g.m)
    out = {'m': g.m, 'log10m': np.log10(g.m)}
    for f in cfg.f_coll:
        mix = {'m': {'nfw_max': 1 - f, 'gsis_max': f},                              # FID = 'max'
               's': {'nfw_max_sad': 1 - f, 'gsis_max_sad': f}}
        frac = {}
        for b, wts in mix.items():
            if not any(wts.values()):
                continue
            Ib = sum(w * I[k] for k, w in wts.items())                                # (ny, nt, nz)
            Pb = sum(w * P[k] for k, w in wts.items())                                # (ny, nt, nz, nm)
            frac[b] = np.where(Ib[..., None] > 0, Pb / np.maximum(Ib[..., None], 1e-300), 0.0).reshape(-1, nm)
        for sk, sv in sigs.items():
            suf = '' if sk == 'mid' else f'_{sk}'
            c = {b: D._c(f, FID, b, sv) for b in frac}                               # (ny, nt, nz, nsig)
            for s_ in ('det', 'intr'):
                for cut in cuts:
                    rm_, tot = np.zeros(nm), 0.0
                    for b in frac:
                        Pyz = D.P['1'] if s_ == 'intr' else D.P[b]
                        A = (D.wcut[b][cut][:, None, None, None] * Pyz[:, None, :, None] * D.L[None]
                             * D.zw[None, None, :, None] * c[b]).sum(-1)               # (ny, nt, nz) rate per cell
                        rm_ += A.reshape(-1) @ frac[b]
                        tot += float(A.sum())
                    out[f'dRdlogM_CL_{s_}_f{f:g}_{cut}{suf}'] = rm_ * LN10 / g.wlnm   # per dex (trapezoid bins)
                    out[f'R_CL_{s_}_f{f:g}_{cut}{suf}'] = np.float64(tot)
    return out


# ==================================================================== fixed lens geometry
class _OneGeom(Grids):
    def __init__(self, cfg, y):
        super().__init__(cfg)
        self.y = y
        self.zs = np.array([cfg.zs_fixed]); self.i_zs_fixed = 0
        self.t, self.wt = np.array([cfg.zl_fixed / cfg.zs_fixed]), np.array([1.0])
        self.zl = self.t[:, None] * self.zs[None, :]


def fixed_geometry(cfg, tables, cbar, sigs, nfw_modes=('exact', 'extent', 'draft')):
    nfw_modes = tuple(dict.fromkeys((cfg.nfw_mode,) + tuple(nfw_modes)))
    zl, zs = cfg.zl_fixed, cfg.zs_fixed
    mu_map = np.geomspace(1.0, max(10.0, cfg.mu_cut2), 121)   # heat-map magnification nodes, up to the run's cut
    ycuts = [1 / (cfg.mu_cut - 1), 1 / (cfg.mu_cut + 1), 1 / (cfg.mu_cut2 - 1), 1 / (cfg.mu_cut2 + 1)]
    ym = 1 / (mu_map[mu_map > 2] - 1); ys = 1 / (mu_map + 1)
    y = np.unique(np.concatenate([np.geomspace(1e-5, 1.0, 700), ycuts, ym, ys]))
    y = y[(y > 0) & (y <= 1)]
    g1 = _OneGeom(cfg, y)
    tab = dict(tables); tab.update(gsis_go_tables(cfg, y))
    Iv = {}
    for mode in nfw_modes:
        tu._init(cfg, g1, cbar.state(), tab, mode)
        _, out, perm = tu._one_zs(0)
        Iv[mode] = ({k: v[:, :, None] for k, v in out.items()}, perm)
    I, perm = Iv[cfg.nfw_mode]
    if not cfg.where_unres:          # where_from map: per-mass attribution without the unresolved-NFW WO term (tau unchanged)
        from dataclasses import replace as _rep
        tu._init(_rep(cfg, a_unres_xiF2=0.0), g1, cbar.state(), tab, cfg.nfw_mode)
        perm_where = tu._one_zs(0)[2]
    else:
        perm_where = perm
    Deff_kpc = cc.D_A(zl) * cc.D_A12(zl, zs) / cc.D_A(zs) * 1e3
    sV = cc.C_KMS * np.sqrt(cfg.xiE_vujeva / (4 * np.pi * Deff_kpc))
    sg = np.unique(np.concatenate([np.geomspace(50.0, 500.0, 91), [sV]]))
    iV = int(np.argmin(np.abs(sg - sV)))
    G = G_scaling(hosts.M_host_of_sigma(sg, zl), zl, cfg)                      # (nsig,)
    k1, k2 = cfg.cut_keys; CUTS = (k1, k2, 'all')
    wev = {k1: masked_w(y, ycuts[0]), k2: masked_w(y, ycuts[2]), 'all': masked_w(y, 0)}
    wb = {'m': {k1: wev[k1], k2: wev[k2], 'all': wev['all']},
          's': {k1: masked_w(y, ycuts[1]), k2: masked_w(y, ycuts[3]), 'all': wev['all']}}
    wgt5 = masked_w(y, 0) - wev[k1]                                         # minimum |mu| > 5 (event level)
    res = dict(fx_sigma=sg, fx_Mh=hosts.M_host_of_sigma(sg, zl), fx_y=y, fx_sigma_vujeva=sV)
    summ = dict(z_l=zl, z_s=zs, sigma_vujeva=float(sV), Mh_vujeva=float(hosts.M_host_of_sigma(sV, zl)),
                xiE_kpc=cfg.xiE_vujeva, p_vujeva=cfg.p_vujeva)
    for f in cfg.f_coll:
        for d in DEFS:
            for sk, sv in sigs.items():
                tm = tau0(I, f, d, 'm', y, sv)[:, 0, 0]
                ts = tau0(I, f, d, 's', y, sv)[:, 0, 0]
                cm = -np.expm1(-tm[:, None] * G[None]); cs = -np.expm1(-ts[:, None] * G[None])
                E = _either(cm, cs)
                for cut, w in list(wev.items()) + [('gt5', wgt5)]:
                    p = (w @ E) / w.sum()
                    res[f'fx_pev_{d}_f{f:g}_{cut}_{sk}'] = p
                    summ[f'pev_{d}_f{f:g}_{cut}_{sk}_vujeva_host'] = float(p[iV])
                for b, c in (('m', cm), ('s', cs)):
                    for cut in CUTS:
                        summ[f'p_{b}_{d}_f{f:g}_{cut}_{sk}_vujeva_host'] = float((wb[b][cut] @ c[:, iV]) / wb[b][cut].sum())
                res[f'fx_cmu_m_{d}_f{f:g}_{sk}'] = cm[:, iV]                      # p(CL | mu_h), minimum image
                res[f'fx_cmu_s_{d}_f{f:g}_{sk}'] = cs[:, iV]
    # area-approximation variants at the Vujeva host (GO, minimum, NFW)
    for mode, (Iv_, _) in Iv.items():
        tm = tau0(Iv_, 0.0, 'GO', 'm', y, cfg.sigma_sh)[:, 0, 0]
        c = -np.expm1(-tm * G[iV])
        for cut in CUTS:
            summ[f'nfw_area_{mode}_p_m_{cut}'] = float((wb['m'][cut] @ c) / wb['m'][cut].sum())
    I_sad_del = I['gsis_go_sad'][:, 0, 0] * np.where(tab['gsis_go_sad'] > 0,
                                                    tab['gsis_go_sad_deltoid'] / np.maximum(tab['gsis_go_sad'], 1e-300), 0)
    for lab, Is in (('exact', I['gsis_go_sad'][:, 0, 0]), ('deltoid', I_sad_del)):
        c = -np.expm1(-(1 - y) / y * cfg.sigma_sh * Is * G[iV])
        for cut in CUTS:
            summ[f'gsis_saddle_{lab}_p_s_{cut}'] = float((wb['s'][cut] @ c) / wb['s'][cut].sum())
    # heat map d^2p / dlog10|mu_m| dlog10 m given CL, intrinsic, Vujeva host, both branches at the minimum-image
    # (without the unresolved-NFW WO term unless cfg.where_unres; tau, and hence 1 - exp(-tau), keeps it)
    # magnification |mu_m| of the source (saddle |mu_s| = |mu_m| - 2), 2 <= |mu_m| <= 10, FID = 'max'
    m, wlnm = g1.m, g1.wlnm
    tot = lambda X: dict(X, nfw_tot=X['nfw_max'], gsis_tot=X['gsis_max'],
                         nfw_tot_sad=X['nfw_max_sad'], gsis_tot_sad=X['gsis_max_sad'])
    I, perm = tot(I), tot(perm_where)
    for f, (go_m, go_s) in ((0.0, ('nfw_tot', 'nfw_tot_sad')), (1.0, ('gsis_tot', 'gsis_tot_sad'))):
        H = np.zeros((len(mu_map), len(m)))
        for b, comp, ymap, jac in (('m', go_m, lambda mu: 1 / (mu - 1), lambda yy: yy * (1 + yy)),
                                   ('s', go_s, lambda mu: 1 / (mu - 1), lambda yy: yy * (1 + yy))):   # x = mu_min
            if comp is None:
                continue
            ok = mu_map > 2
            yy = ymap(mu_map[ok])
            ly = np.log(y)                                                     # linear interpolation in ln y (nearest-neighbour gave steps)
            idx = np.clip(np.searchsorted(y, yy) - 1, 0, len(y) - 2)
            wt = np.clip((np.log(yy) - ly[idx]) / (ly[idx + 1] - ly[idx]), 0, 1)
            itp = lambda A: A[idx] * (1 - wt).reshape((-1,) + (1,) * (A.ndim - 1)) + A[idx + 1] * wt.reshape((-1,) + (1,) * (A.ndim - 1))
            mu_abs_ = (1 + yy) / yy if b == 'm' else (1 - yy) / yy
            pre = mu_abs_ * cfg.sigma_sh * G[iV]
            dI = itp(perm[comp][:, 0, :]) / wlnm[None, :]                      # dI/dln m
            tau = pre * itp(I[comp][:, 0, 0])
            fac = np.where(tau > 0, -np.expm1(-tau) / np.maximum(tau, 1e-300), 1.0)
            H[ok] += (2 * yy * jac(yy) * LN10)[:, None] * fac[:, None] * pre[:, None] * dI * LN10
        dl = np.log10(mu_map[1] / mu_map[0]); dm = np.log10(m[1] / m[0])
        H /= H.sum() * dl * dm                                                  # normalized on 1 <= |mu| <= 10
        res[f'fx_where_f{f:g}'] = H
    res['fx_where_mu'], res['fx_where_m'] = mu_map, m
    return res, summ


def vujeva_setup_check(cfg, tables, cbar, M_host=None):
    """CDM minimum-image p(CL | |mu_m| region), GO and GO+WO, at z_s = 2, z_l = 0.5 for the xi_E = 9.4 kpc host,
    with our population and with Vujeva et al.'s (Sigma_sub = 0.025 kpc^-2 in the eq:shmf convention, i.e. times
    G(M_h, z_l) like ours; 1e7 <= m <= 1e9)."""
    from dataclasses import replace
    zl = cfg.zl_fixed
    if M_host is None:
        Deff_kpc = cc.D_A(zl) * cc.D_A12(zl, cfg.zs_fixed) / cc.D_A(cfg.zs_fixed) * 1e3
        M_host = float(hosts.M_host_of_sigma(cc.C_KMS * np.sqrt(cfg.xiE_vujeva / (4 * np.pi * Deff_kpc)), zl))
    out = {}
    ls = float(np.log10(cfg.sigma_sub_vujeva))
    for lab, kw in (('ours', {}), ('Sigma_0.025', dict(log10_sigma_sh=ls)), ('m_1e7_1e9', dict(m_min=1e7, m_max=1e9)),
                    ('Sigma_0.025_m_1e7_1e9', dict(log10_sigma_sh=ls, m_min=1e7, m_max=1e9))):
        c = replace(cfg, **kw)
        res, _ = fixed_geometry(c, tables, cbar, {'mid': c.sigma_sh}, nfw_modes=(c.nfw_mode,))
        y = res['fx_y']; mu = (1 + y) / y
        w = 2 * y * Grids.trap_w(y)
        for d in ('GO', 'GO+WO'):
            p = res[f'fx_cmu_m_{d}_f0_mid']
            out[f'{lab}_{d}'] = {name: float((w[s] @ p[s]) / w[s].sum()) for name, s in
                                 (('mu_lt5', mu < 5), ('mu_5_10', (mu > 5) & (mu < 10)), ('mu_gt5', mu > 5),
                                  ('mu_gt25', mu > 25))}
    return out
