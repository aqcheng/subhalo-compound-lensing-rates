"""Selection function from the GWTC-5 O4a+O4b injections, for an observed-SNR threshold.

Detection = observed network SNR >= rho_det. Lensing by the host only rescales the amplitude, so a lensed
image at z_s with host magnification mu is detected like an unlensed source with the same detector-frame
masses at d_L_eff = d_L(z_s)/sqrt|mu|. Optimal SNR scales exactly as 1/d_L at fixed detector-frame masses;
the observed SNR does not (it contains the injection's own noise draw). Fiducial (cfg.noise_model = 'residual',
eq:rescaled_obs_SNR): rho_obs~ = rho_opt,i d_L,i / d_L_eff + (rho_obs,i - rho_opt,i), detected if >= rho_det.
Variant 'gauss': rho_obs = rho_opt + shift + N(0, 1), P = Phi(rho_opt + shift - rho_det).
The empirical P(rho_obs >= rho_det | rho_opt) of the injections is kept for comparison (cal_p).

Weights for a lensed source at z_s (injection i, detector-frame masses m_det,i, own redshift z_i):
    w_i(z_s) = weights_i * p_pop(m_det,i/(1+z_s)) (1+z_s)^-2 * (1+z_i)^2 / p_draw(m_src,i)
(the injection redshift only labels m_det; its density is taken equal to the draw density).
Completeness: the file stores only rho_opt >= 5; injections are used for d_L_eff only if
d_L,i <= complete_factor * d_L_eff (1.5: rescaled rho_opt >= 7.5 complete), and the sum is renormalized by
P_draw(z <= z_cut). This is the conditional-on-z_i form of the importance weight; integrating z_i out instead gives
eq:p_md truncated at z(1.5 d_L_eff) with normalization 1/N_draw. Both are unbiased (they differ only in variance).
"""
import os
import numpy as np
import h5py
from scipy.special import ndtr

from . import cosmo as cc
from .population import chirp_time

D_FLOOR = 150.0   # Mpc: p_det saturates below this; closer effective distances are clamped to it (too few
                  # injections lie inside it for the outward-only rescaling)

COLS = ['snr_net', 'observed_phase_maximized_snr_net', 'luminosity_distance', 'z', 'mass1_detector',
        'mass2_detector', 'mass1_source', 'mass2_source', 'lnpdraw_mass1_source',
        'lnpdraw_mass2_source_GIVEN_mass1_source', 'lnpdraw_z', 'weights']


def load_injections(cfg, cache='cache/injections.npz'):
    if os.path.exists(cache):
        d = dict(np.load(cache))
        return d
    with h5py.File(cfg.inj_file, 'r') as f:
        e = f['events']
        d = {c: e[c][:] for c in COLS}
        d['total_generated'] = np.array(f.attrs['total_generated'])
        d['total_analysis_time'] = np.array(f.attrs['total_analysis_time'])
    d['lnpdraw_m'] = d.pop('lnpdraw_mass1_source') + d.pop('lnpdraw_mass2_source_GIVEN_mass1_source')
    np.savez(cache, **d)
    return d


class Selection:
    def __init__(self, inj, mass_model, cfg):
        self.cfg = cfg
        self.mm = mass_model
        self.N = float(inj['total_generated'])
        self.T_an = float(inj['total_analysis_time'])
        self.rho_opt = inj['snr_net']
        self.rho_obs = inj['observed_phase_maximized_snr_net']
        self.dL = inj['luminosity_distance']
        self.z = inj['z']
        self.m1d, self.m2d = inj['mass1_detector'], inj['mass2_detector']
        self.A = self.rho_opt * self.dL                      # optimal SNR at 1 Mpc
        self.noise = self.rho_obs - self.rho_opt             # each injection's own noise realization (eq:rescaled_obs_SNR)
        # independent realization for the second image of the same source (the 'both detected' product): the noise of
        # a randomly permuted injection (the two images arrive at different times)
        self.noise2 = self.noise[np.random.default_rng(12345).permutation(len(self.noise))]
        self.base_w = inj['weights'] * (1 + self.z)**2 * np.exp(-inj['lnpdraw_m'])
        self.mc_det = (self.m1d * self.m2d)**0.6 / (self.m1d + self.m2d)**0.2
        # P(rho_obs >= thr | rho_opt), weighted by the mixture weights
        edges = np.concatenate([np.arange(5, 25, 0.1), [25, 30, 40, 1e9]])
        idx = np.digitize(self.rho_opt, edges) - 1
        wt = inj['weights']
        num = np.bincount(idx, wt * (self.rho_obs >= cfg.rho_det), minlength=len(edges))[:len(edges) - 1]
        den = np.bincount(idx, wt, minlength=len(edges))[:len(edges) - 1]
        cnt = np.bincount(idx, minlength=len(edges))[:len(edges) - 1]
        frac = np.where(den > 0, num / np.maximum(den, 1e-300), 1.0)
        frac = np.maximum.accumulate(frac)                  # monotone
        self.cal_x = np.concatenate([[0.0], 0.5 * (edges[:-1] + np.minimum(edges[1:], 60))])
        self.cal_p = np.concatenate([[0.0], frac])
        self.cal_n = cnt
        self.cal_edges = edges
        # draw CDF in z (lnpdraw_z sampled densely at the injections' redshifts)
        o = np.argsort(self.z)
        zs_, pz = self.z[o], np.exp(inj['lnpdraw_z'][o])
        zu, iu = np.unique(zs_, return_index=True)
        zg = np.linspace(0, zu[-1], 6001)
        pg = np.interp(zg, zu, pz[iu], left=0.0)
        cdf = np.concatenate([[0], np.cumsum(0.5 * (pg[1:] + pg[:-1]) * np.diff(zg))])
        self._zcdf, self._cdf = zg, cdf / cdf[-1]
        # distance -> redshift for the completeness cut
        self._zt = np.linspace(0, 12, 20001); self._dlt = cc.d_L(self._zt)
        self._order = np.argsort(self.dL)
        self._dL_sorted = self.dL[self._order]

    # ---- pieces
    def P_det_given_opt(self, rho):
        """'gauss' noise model: rho_obs = rho_opt + shift + N(0, 1) (shift = cfg.snr_noise_shift)."""
        return ndtr(np.asarray(rho, float) + self.cfg.snr_noise_shift - self.cfg.rho_det)

    def P_det(self, rho, sl=slice(None), second=False):
        """Detection probability of injections `sl` (slice or mask) at rescaled optimal SNR rho (1-D over the
        injections, or 2-D with the injections along axis 0)."""
        rho = np.asarray(rho, float)
        if self.cfg.noise_model == 'residual':
            n = (self.noise2 if second else self.noise)[sl]
            if rho.ndim == 2:
                n = n[:, None]
            return (rho + n >= self.cfg.rho_det).astype(float)
        return self.P_det_given_opt(rho)

    def P_det_given_opt_empirical(self, rho):
        return np.interp(rho, self.cal_x, self.cal_p, right=1.0)

    def P_draw_below_dL(self, dl):
        z = np.interp(dl, self._dlt, self._zt)
        return np.interp(z, self._zcdf, self._cdf)

    def weights_zs(self, zs):
        """w_i(z_s) (without the mixture/draw factors already in base_w)."""
        f = 1 + zs
        return self.base_w * self.mm.p_m1m2(self.m1d / f, self.m2d / f) / f**2

    # ---- main products
    def pdet_table(self, dle_grid, zs_grid, chunk=400_000):
        """p_det(d_L_eff, z_s), its effective sample size, on the grids."""
        dle_grid = np.maximum(dle_grid, D_FLOOR)
        K, J = len(dle_grid), len(zs_grid)
        num = np.zeros((K, J)); sq = np.zeros((K, J))
        W = np.empty((len(self.A), J), dtype=np.float64)
        for j, zs in enumerate(zs_grid):
            W[:, j] = self.weights_zs(zs)
        for s in range(0, len(self.A), chunk):
            sl = slice(s, s + chunk)
            rho = self.A[sl, None] / dle_grid[None, :]
            P = self.P_det(rho, sl)
            P *= (self.dL[sl, None] <= self.cfg.complete_factor * dle_grid[None, :])
            num += P.T @ W[sl]
            sq += (P**2).T @ (W[sl]**2)
        norm = self.N * self.P_draw_below_dL(self.cfg.complete_factor * dle_grid)[:, None]
        pdet = num / norm
        ess = np.where(sq > 0, num**2 / np.maximum(sq, 1e-300), 0.0)
        return pdet, ess

    def pdet_pair(self, y, zs, chunk=1_000_000):
        """P(both macro-images detected) for source position y at z_s (SIS: mu_+ = (1+y)/y, mu_- = (1-y)/y)."""
        dl = cc.d_L(zs)
        dm, ds = dl * np.sqrt(y / (1 + y)), dl * np.sqrt(y / (1 - y))
        w = self.weights_zs(zs)
        mask = self.dL <= self.cfg.complete_factor * ds        # the fainter image sets completeness
        Pm = self.P_det(self.A[mask] / dm, mask)
        Ps = self.P_det(self.A[mask] / ds, mask, second=True)
        return np.sum(w[mask] * Pm * Ps) / (self.N * self.P_draw_below_dL(self.cfg.complete_factor * ds))

    def unlensed_rate(self, rate_model, zmax=3.0, nz=200):
        """Detected unlensed BBH per year, and p(z | det), as a sanity check."""
        zg = np.linspace(0.01, zmax, nz)
        pd = np.array([self.pdet_point(cc.d_L(z), z) for z in zg])
        dn = rate_model.dN_dz(zg) * pd
        return np.trapezoid(dn, zg), zg, pd

    def pdet_point(self, dle, zs):
        dle = max(dle, D_FLOOR)
        w = self.weights_zs(zs)
        mask = self.dL <= self.cfg.complete_factor * dle
        P = self.P_det(self.A[mask] / dle, mask)
        return np.sum(w[mask] * P) / (self.N * self.P_draw_below_dL(self.cfg.complete_factor * dle))

    def pdet_shell(self, dle, zs, half_width=0.05):
        """Direct estimator (no rescaling, no calibration): injections whose own d_L lies within +-half_width of
        d_L_eff, detected on their own observed SNR, with masses reweighted to the population redshifted to z_s.
        Returns (p_det, number of injections in the shell)."""
        lo, hi = (1 - half_width) * dle, (1 + half_width) * dle
        sel = (self.dL > lo) & (self.dL < hi)
        w = self.weights_zs(zs)[sel]
        det = self.rho_obs[sel] >= self.cfg.rho_det
        norm = self.N * (self.P_draw_below_dL(hi) - self.P_draw_below_dL(lo))
        return np.sum(w * det) / norm, int(sel.sum())

    def band_time_weights(self, dle, zs):
        """Per-injection weights of detected lensed images at (d_L_eff, z_s) (for the time-in-band histogram)."""
        w = self.weights_zs(zs)
        mask = self.dL <= self.cfg.complete_factor * dle
        out = np.zeros_like(w)
        out[mask] = w[mask] * self.P_det(self.A[mask] / dle, mask)
        return out / (self.N * self.P_draw_below_dL(self.cfg.complete_factor * dle))

    def t_band(self, f):
        return chirp_time(self.mc_det, f)


# ---------------------------------------------------------------- branch detection probabilities on (y, z_s)
_G = {}


def _branch_worker(j):
    S, y, zs_grid, coef = _G['S'], _G['y'], _G['zs'], _G['coef']
    cf = S.cfg.complete_factor
    zs = zs_grid[j]
    W = S.weights_zs(zs)
    dl = cc.d_L(zs)
    with np.errstate(divide='ignore'):
        dm = np.maximum(dl * np.sqrt(y / (1 + y)), D_FLOOR)
        ds = np.where(y < 1, np.maximum(dl * np.sqrt(y / np.maximum(1 - y, 1e-300)), D_FLOOR), np.inf)
    norm_m = S.N * S.P_draw_below_dL(cf * dm)
    norm_s = S.N * S.P_draw_below_dL(np.minimum(cf * ds, 1e7))
    ny = len(y)
    res = {k: np.zeros(ny) for k in ('m', 's', 'both', 'm_sq', 's_sq', 'both_sq')}
    tb = {k: np.zeros(len(W)) for k in ('m', 's', 'both')}
    chunk = 250_000
    for s0 in range(0, len(W), chunk):
        sl = slice(s0, s0 + chunk)
        A = S.A[sl, None]; dLi = S.dL[sl, None]; w = W[sl, None]
        Pm_raw = S.P_det(A / dm[None, :], sl)
        Pm = Pm_raw * (dLi <= cf * dm[None, :])
        with np.errstate(divide='ignore', invalid='ignore'):
            Ps_raw = np.where(np.isfinite(ds)[None, :], S.P_det(A / ds[None, :], sl), 0.0)
        mask_s = dLi <= cf * ds[None, :]
        Ps = Ps_raw * mask_s
        with np.errstate(divide='ignore', invalid='ignore'):
            Ps2 = np.where(np.isfinite(ds)[None, :], S.P_det(A / ds[None, :], sl, second=True), 0.0)
        Pb = Pm_raw * Ps2 * mask_s                                          # independent noise for the two images           # fainter image sets completeness
        for k, P in (('m', Pm), ('s', Ps), ('both', Pb)):
            wP = w * P
            res[k] += wP.sum(0); res[k + '_sq'] += (wP**2).sum(0)
            nrm = norm_m if k == 'm' else norm_s
            tb[k][sl] = (wP / nrm[None, :]) @ coef[k][:, j]
    out = {}
    for k, nrm in (('m', norm_m), ('s', norm_s), ('both', norm_s)):
        out['P_' + k] = res[k] / nrm
        out['ess_' + k] = np.where(res[k + '_sq'] > 0, res[k]**2 / np.maximum(res[k + '_sq'], 1e-300), 0.0)
    return j, out, tb


def branch_pdet(S, y, zs_grid, coef, nproc=16):
    """P_b(y, z_s) for b in {m (minimum image), s (saddle image), both}, ESS, and time-in-band weights.

    coef[b]: (ny, nzs) weights of each (y, z_s) cell for the per-injection time-in-band accumulation.
    """
    from multiprocessing import Pool
    _G.update(S=S, y=y, zs=zs_grid, coef=coef)
    nz = len(zs_grid)
    out = {f'{p}_{k}': np.zeros((len(y), nz)) for p in ('P', 'ess') for k in ('m', 's', 'both')}
    tb = {k: np.zeros(len(S.A)) for k in ('m', 's', 'both')}
    with Pool(nproc) as p:
        for j, o, t in p.imap_unordered(_branch_worker, range(nz)):
            for k, v in o.items():
                out[k][:, j] = v
            for k in tb:
                tb[k] += t[k]
    return out, tb
