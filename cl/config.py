"""All physical and numerical knobs of the pipeline, in one place.

Values follow the paper (main.tex and its wave-optics appendix).
`load(path)` overrides any of them (incl. the LVK file paths `inj_file`, `pop_file`, `md_pop_file`) from a TOML file with the same (lower-case) keys.
"""
from dataclasses import dataclass, field, asdict, replace
import tomllib

import numpy as np

LVK = '/scratch/gpfs/ANDREASB/LVK_DATA'
OTHER_FIGS = 'other_figures'           # figures that do not depend on the |mu_h| cut (paper_figures.ipynb, scripts/*.py)


@dataclass(frozen=True)
class Config:
    # ---- subhalo population (ssec:population) ----
    alpha: float = 1.9                  # SHMF slope
    m0: float = 1e8                     # SHMF pivot [Msun]
    k1: float = 0.55                    # G(M_h, z) host-mass exponent
    k2: float = 0.37                    # G(M_h, z) redshift exponent
    log10_sigma_sh: float = -0.57       # log10(Sigma_sh / kpc^-2)
    log10_sigma_sh_hi: float = 0.42     # +95% CI
    log10_sigma_sh_lo: float = 0.55     # -95% CI
    m_min: float = 1e6                  # SHMF support [Msun] (Gilman+25)
    m_max: float = 10**10.7
    sigma_log10c: float = 0.2           # concentration scatter [dex]
    dz_infall: float = 3.4              # z_infall = z_l + dz_infall
    k_gsis: float = 1.19                # collapsed-core slope
    f_zeta: float = 0.28                # zeta_c = f_zeta rho_s r_s^(k+1)
    f_coll: tuple = (0.0, 0.01, 0.2, 1.0)
    m_split: float = 1e9                # mass threshold [Msun] for the 'fraction of p(CL) from subhalos above m_split'

    # ---- wave optics (app:geo_vs_wave) ----
    f0: float = 90.0                    # reference frequency [Hz]
    rho_min: float = 12.0               # p(rho) = 3 rho_min^3 / rho^4
    rho_born: float = 18.0              # SNR at which the unresolved-NFW centre mismatch is tested
    nfw_mode: str = 'extent'            # fiducial NFW GO area: 'extent' (closed-form shape with exact axis extents, 'draft' = eq:sigma_NFW with the asymptotic ell), 'exact' (traced)
    a_unres_xiF2: float = 20.0          # WO area assigned to detectable unresolved NFW, in xi_F^2
    where_unres: bool = False           # where_from maps: attribute the unresolved-NFW WO term to masses (False: left out; tau unchanged)
    wo_nfw_ell: str = 'exact'           # WO (cl/xsec_wo.py): NFW crossing ell_c 'exact' or 'printed' (eq:ell_NFW asymptote)
    n_rho: int = 12                     # Gauss-Legendre nodes in (rho_min/rho)^3
    n_fail: float = 1.0                 # series fails where max(eta, g^2 eta) > 1/n_fail^2
    wf_mtot: float = 60.0               # fiducial binary (detector frame)
    wf_q: float = 1.25
    wf_flow: float = 20.0
    wf_fhigh: float = 512.0

    # ---- detection (sec:rates) ----
    rho_det: float = 12.0               # observed network SNR threshold
    noise_model: str = 'residual'       # 'residual' (eq:rescaled_obs_SNR: rho_obs = rescaled rho_opt + injection's own
                                        # rho_obs,i - rho_opt,i) or 'gauss' (rho_opt + shift + N(0,1))
    snr_noise_shift: float = 0.0        # 'gauss' only: rho_obs = rho_opt + shift + N(0,1); injections give shift ~0.17 at rho ~ 12
    complete_factor: float = 1.5        # use injections with d_L,i <= factor * d_L_eff (eq:pdet_estimator; storage cut snr_net >= 5)
    f_band: float = 20.0                # time in band from this frequency [Hz]

    # ---- astrophysical source population ----
    pop_file: str = (LVK + '/populations/o4b-astro/popsummary_files/gwtc5_updated_default_var_4_mass_'
                     'TwoPeakBrokenPowerLawSmoothedMassDistribution_redshift_PowerLawRedshift_magnitude_'
                     'iid_spin_magnitude_gaussian_tilt_iid_spin_orientation_popsummary_result.h5')
    inj_file: str = LVK + '/injections/19500064/samples-rpo4ab-1366933504-55469568-clipped.hdf'
    md_pop_file: str = (LVK + '/populations/o4b-astro/popsummary_files/gwtc5_updated_madau_dickinson_mmax_mass_'
                        'TwoPeakBrokenPowerLawSmoothedMassDistribution_redshift_MadauDickinsonRedshift_magnitude_'
                        'iid_spin_magnitude_gaussian_tilt_iid_spin_orientation_popsummary_result.h5')
    md_R0: float = 18.0                 # R(0) [Gpc^-3 yr^-1]: GWTC-5 Madau-Dickinson posterior median (17.997)
    md_gamma: float = 3.04              # GWTC-5 Madau-Dickinson posterior median (3.040)
    md_kappa: float = 3.6               # Madau & Fragos (2017) SFR (poorly constrained by GW data)
    md_zp: float = 2.2

    # ---- host lenses: VDF of Bernardi+10 'All' as used by Oguri 2018 ----
    vdf_phi_star: float = 2.099e-2      # (h/0.7)^3 Mpc^-3
    vdf_sigma_star: float = 113.78      # km/s
    vdf_alpha: float = 0.94
    vdf_beta: float = 1.85

    # ---- excision (eq:cut) ----
    mu_cut: float = 5.0                 # comparison cut; output key f'mu{mu_cut:g}' ('mu5')
    mu_cut2: float = 25.0               # FIDUCIAL cut; output key f'mu{mu_cut2:g}' ('mu25'); names the run (mu_25)

    # ---- fixed lens geometry for the intrinsic plots (Vujeva et al. comparison) ----
    zl_fixed: float = 0.5
    xiE_vujeva: float = 9.4             # kpc, host Einstein radius of Vujeva et al.
    p_vujeva: float = 3.1e-4            # their P(N_im > 5 | |mu_h| > 25), published (range 1.7e-4 - 3.1e-4); authors: ~3x low

    # ---- numerical grids ----
    n_y: int = 120                      # |u - 1| grid, log-spaced in [y_min, 1]
    y_min: float = 1e-5
    zs_max: float = 10.0
    n_zs: int = 48
    n_tl: int = 24                      # Gauss-Legendre nodes in t = z_l / z_s
    n_m: int = 110                      # subhalo mass nodes (log)
    n_c: int = 15                       # Gauss-Hermite nodes in log10 c
    n_sigma: int = 48                   # host velocity dispersion nodes
    mh_grid: tuple = (11.0, 14.0, 31)   # log10 M_h grid for p(CL | M_h)
    zs_fixed: float = 2.0

    # ---- run identity (main.py; the command-line --run / --tag override these) ----
    run: str = ''                       # output directory; '' -> run_name(cfg, tag), e.g. 'mu_25'
    tag: str = ''                       # suffix of the population-dependent caches (tau, tau_variants, tau_gt, tdelay)

    @property
    def cut_keys(self):
        """Output keys of the (comparison, fiducial) truncations |mu_h| < mu_cut, mu_cut2: ('mu5', 'mu25') by default."""
        return f'mu{self.mu_cut:g}', f'mu{self.mu_cut2:g}'

    @property
    def cut_fiducial(self):
        return self.cut_keys[1]

    @property
    def sigma_sh(self):
        return 10**self.log10_sigma_sh

    def asdict(self):
        return asdict(self)


def load(path=None, **overrides):
    cfg = Config()
    if path is not None:
        with open(path, 'rb') as fh:
            d = tomllib.load(fh)
        for k, v in d.items():
            if isinstance(getattr(cfg, k), tuple):
                v = tuple(v)
            cfg = replace(cfg, **{k: v})
    return replace(cfg, **overrides) if overrides else cfg


def run_name(cfg, tag=''):
    """Output directory of a run: 'mu_25' for the fiducial cut |mu_h| < 25, plus the population tag ('_vuj' -> 'mu_25_vuj').
    Every output of main.py goes there (figures of paper_figures.ipynb in <run>/figures/); caches stay in cache/."""
    return f'mu_{cfg.mu_cut2:g}' + (f"_{tag.lstrip('_')}" if tag else '')


# Config fields that change the subhalo optical depths I_b (cache/tau*, tau_variants*, tau_gt*, tdelay*), and those that
# change the selection cache (cache/selection*). Caches store them (cache_stamp) and are rebuilt when they differ.
POP_KEYS = ('alpha', 'm0', 'm_min', 'm_max', 'sigma_log10c', 'dz_infall', 'k_gsis', 'f_zeta', 'f0', 'rho_min',
            'a_unres_xiF2', 'n_rho', 'n_fail', 'n_m', 'n_c', 'n_tl', 'n_zs', 'zs_max')
SEL_KEYS = ('rho_det', 'snr_noise_shift', 'complete_factor', 'md_R0', 'md_gamma', 'md_kappa', 'md_zp', 'vdf_phi_star',
            'vdf_sigma_star', 'vdf_alpha', 'vdf_beta', 'n_tl', 'n_zs', 'zs_max')


def cache_stamp(cfg, g, keys=POP_KEYS):
    """Identity of a cache: the y grid (the |mu_h| cuts are grid nodes, so two cuts give different grids of the same
    size) and the config values in `keys`."""
    return {'stamp_y': np.asarray(g.y, float), 'stamp_cfg': np.array([float(getattr(cfg, k)) for k in keys])}


def stamp_ok(d, stamp):
    """True if the loaded cache `d` (dict or NpzFile) carries `stamp` (missing stamp -> False: rebuild)."""
    files = d.files if hasattr(d, 'files') else d
    return all(k in files and np.shape(d[k]) == np.shape(v) and np.array_equal(d[k], v) for k, v in stamp.items())

