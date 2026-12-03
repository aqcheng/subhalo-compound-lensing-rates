"""Optical depth per subhalo model and cross-section definition, tau / G(M_h, z_l) (used by cl/deliver.py, cl/timedelay.py).
The legacy fixed-M_h per-branch 'rates' stage was removed.

"""
import numpy as np


def mu_abs(y, branch):
    return (1 + y) / y if branch == 'm' else (1 - y) / y


def tau0(I, f, definition, branch, y, sigma_sh):
    """tau / G(M_h, z_l) on (y, t, z_s). Both branches have GO and WO terms (NFW saddle GO: the outer critical curve,
    nonzero only for |mu_h| > 21.8/kappa_s; 0 for caches from before it). definition: 'GO', 'WO', 'GO+WO', 'max'
    (per-subhalo max(A_GO, A_WO), the fiducial one), or 'wodom' (the 'max' optical depth of the subhalos with A_WO > A_GO)."""
    mu = mu_abs(y, branch)[:, None, None]
    sfx = '' if branch == 'm' else '_sad'
    mix = lambda c: (1 - f) * I.get(f'nfw_{c}{sfx}', 0.0) + f * I[f'gsis_{c}{sfx}']
    if definition == 'GO+WO':
        base = mix('go') + mix('wo')
    else:
        base = mix({'GO': 'go', 'WO': 'wo', 'max': 'max', 'wodom': 'wodom'}[definition])
    return mu * sigma_sh * base * np.ones_like(I['gsis_go'])
