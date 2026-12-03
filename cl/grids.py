"""Numerical grids shared by all stages."""
import numpy as np


class Grids:
    def __init__(self, cfg):
        self.cfg = cfg
        y = np.geomspace(cfg.y_min, 1.0, cfg.n_y)
        cuts = [1 / (cfg.mu_cut - 1), 1 / (cfg.mu_cut + 1)]          # |mu| = 5 for the minimum / saddle
        cuts2 = [1 / (cfg.mu_cut2 - 1), 1 / (cfg.mu_cut2 + 1)]       # |mu| = 10
        self.y = np.unique(np.concatenate([y, cuts, cuts2]))
        self.y_cut_min, self.y_cut_sad = cuts
        self.y_cut_min2, self.y_cut_sad2 = cuts2
        zs = np.geomspace(0.05, cfg.zs_max, cfg.n_zs - 1)
        self.zs = np.unique(np.concatenate([zs, [cfg.zs_fixed]]))
        self.i_zs_fixed = int(np.argmin(np.abs(self.zs - cfg.zs_fixed)))
        t, wt = np.polynomial.legendre.leggauss(cfg.n_tl)
        self.t, self.wt = 0.5 * (t + 1), 0.5 * wt
        self.zl = self.t[:, None] * self.zs[None, :]                 # (n_tl, n_zs)
        self.lnm = np.linspace(np.log(cfg.m_min), np.log(cfg.m_max), cfg.n_m)
        self.m = np.exp(self.lnm)
        self.wlnm = np.full(cfg.n_m, self.lnm[1] - self.lnm[0]); self.wlnm[[0, -1]] *= 0.5
        self.sigma = np.geomspace(20.0, 600.0, cfg.n_sigma)
        lo, hi, n = cfg.mh_grid
        self.Mh = np.logspace(lo, hi, int(n))

    @staticmethod
    def trap_w(x):
        """Trapezoid weights on a nonuniform grid."""
        w = np.zeros_like(x)
        d = np.diff(x)
        w[:-1] += 0.5 * d; w[1:] += 0.5 * d
        return w
