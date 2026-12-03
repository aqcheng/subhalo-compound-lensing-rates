"""Critical curves and caustics of the compound (quadrupole) lens, coloured by the subhalo-induced magnification.

Figures (written to other_figures/; the lens maps and ray shooting are in cl/caustic_maps.py):
  compound_caustics.pdf         2 x 2 pairs: rows NFW (top) / gSIS k = 1.19 (bottom), columns minimum and saddle macro-image
                                at the same |mu_h|, each [image | source]; each row in units of the minimum-image ell_r of
                                its model, except the NFW saddle (units of sad-unit-nfw x ell_r^m, 1e-9); one |mu_sh| colour
                                bar; every panel has its own tick labels. Source panels: NFW minimum t-axis LIM x
                                src-t-nfw-min (0.05); NFW saddle r-axis LIM x src-r-sad-nfw (0.05), both NFW saddle
                                panels marked x10^-9 on their axes; gSIS t-axis LIM x 0.5.                               (7 in)
  compound_caustics_gsis.pdf    gSIS row of the above alone                                                          (7 in)
  compound_caustics_nfw_saddle.pdf  NFW saddle in units of ell_r^s, the r-axis crossing of its critical curve (the
                                isolated radial critical curve, 1 - 2 kappa + kbar = 0); the curve reaches x_T (kbar = 1,
                                the isolated tangential critical curve) on the t-axis; source r-axis zoomed by rscale-sad. (3.4 in)

Lens equation (eq:quadrupole_lens_eq), tangential axis t = x_1, radial axis r = x_2, SIS host:
    y = diag(a1, 1) x - kbar(|x|) x,    a1 = 1 - 1/u = 1/mu_h (signed),
    minimum: u = |mu_h|/(|mu_h| - 1), a1 = +1/|mu_h|;   saddle: u = |mu_h|/(|mu_h| + 1), a1 = -1/|mu_h|.
Jacobian  A = diag(a1, 1) - kbar I - 2 (kappa - kbar) n n^T,  n = x/|x|.
Image plane: |mu_sh| = |mu/mu_h| = |a1 / det A|.
Source plane: sum over images of |mu_i| / |mu_h| (adaptive inverse ray shooting); same quantity, one colour bar.

Subhalo: by default the mass is chosen so that the NFW has kappa_s = --ks (0.1) at the Diemer & Joyce median
concentration (frozen at z_infall = z_l + 3.4); the gSIS is the collapsed counterpart of the same subhalo (eq:zeta_c).
Dimensionless parameters: NFW (u, kappa_s) with x in units of r_s; gSIS (u, k) with x in units of xi_E. The host mass
enters only through the validity of the quadrupole expansion (eq:quad-cond2), printed below. Panels are in units of
ell_r, the radial half-width of the minimum-image induced critical curve of that model.

Run:  .venv/bin/python scripts/compound_caustics.py [--ks 0.1 | --m 1e8] [--mu-h 5 --Mh 1e12 --zl 0.5 --zs 2]
"""
import argparse
import time
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
import matplotlib.transforms as mtransforms
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from cl import config                                             # noqa: E402
from cl import caustic_maps as CM                                 # noqa: E402
from cl.caustic_maps import jac, caustic_lines, mu_image         # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--mu-h', type=float, default=5.0, help='|mu_h| of the macro-image')
p.add_argument('--m', type=float, default=1e9, help='subhalo M_200c [Msun]')
p.add_argument('--ks', type=float, default=None, help='NFW kappa_s; if set, picks the subhalo mass at the median concentration')
p.add_argument('--src-t-nfw-min', type=float, default=0.05, help='compound_caustics, NFW minimum source panel: t-axis LIM x this')
p.add_argument('--sad-unit-nfw', type=float, default=1e-9, help='compound_caustics, NFW saddle panels: unit [ell_r^m]')
p.add_argument('--src-r-sad-nfw', type=float, default=0.05, help='compound_caustics, NFW saddle source panel: r-axis LIM x this')
p.add_argument('--tscale-gsis', type=float, default=0.5, help='gSIS source panels: tangential axis is LIM x this')
p.add_argument('--lim-sad', type=float, default=3.5, help='NFW saddle figure: half-width [ell_r^s]')
p.add_argument('--rscale-sad', type=float, default=0.05, help='NFW saddle figure: source r-axis is lim-sad x this')
p.add_argument('--Mh', type=float, default=1e12, help='host M_200c [Msun] (quadrupole-validity check only)')
p.add_argument('--zl', type=float, default=0.5)
p.add_argument('--zs', type=float, default=2.0)
p.add_argument('--k', type=float, default=1.19)
p.add_argument('--vmin', type=float, default=0.1, help='colour-scale floor (log)')
p.add_argument('--vmax', type=float, default=100.0, help='colour-scale ceiling (log)')
p.add_argument('--lim', type=float, default=1.5, help='half-width of every panel [ell_r]')
p.add_argument('--inset-pad', type=float, default=4.0, help='saddle inset width / lobe (caustic) size')
p.add_argument('--outdir', default=os.path.join(ROOT, 'other_figures'))
a = p.parse_args()
T0 = time.time()

# ---------------- parameters ----------------
cfg = config.load()
P = CM.setup(cfg, mu_h=a.mu_h, m=a.m, ks=a.ks, Mh=a.Mh, zl=a.zl, zs=a.zs, k=a.k)
globals().update(P)                       # mu, u_min, u_sad, a1_min, a1_sad, m_sh, c, r_s, ks, xiE, xiE_h, k, ell_*, x_T_nfw
print(f'|mu_h| = {mu:g}: u_min = {u_min:.4f}, u_sad = {u_sad:.4f}')
print(f'M_sh = {m_sh:.3g} Msun (log10 {np.log10(m_sh):.3f}), c = {c:.3f}, r_s = {r_s:.3g} kpc, kappa_s = {ks:.4g}, '
      f'delta/kappa_s = {a1_min / ks:.3g}')
print(f'NFW saddle: ell_r^s = {ell_nfw_sad:.3g} r_s, x_T = {x_T_nfw:.3g} r_s')
print(f'gSIS saddle: outer lobe crossing x_t = {ell_gsis_sad:.3g} xi_E')
print(f'NFW ell_r = {ell_nfw:.3g} r_s;  gSIS xi_E = {xiE:.3g} kpc, ell_r = {ell_gsis:.3g} xi_E;  host xi_E = {xiE_h:.3g} kpc')
print(f"PHYS ell_NFW = {ell_nfw*r_s*1e3:.4g} pc ; ell_gSIS = {ell_gsis*xiE*1e3:.4g} pc ; xiE = {xiE*1e3:.4g} pc ; r_s = {r_s*1e3:.4g} pc")
print(f'quadrupole validity (eq:quad-cond2): xi_0 ell_r / xi_E,h = NFW {r_s * ell_nfw / xiE_h:.2g}, '
      f'gSIS {xiE * ell_gsis / xiE_h:.2g};  u|u-1| = {u_min * (u_min - 1):.3g} (min), {u_sad * (1 - u_sad):.3g} (saddle)')




lens_nfw, lens_gsis = CM.nfw_lens(ks), CM.gsis_lens(k)


def source_map(*args, **kw):
    return CM.source_map(*args, log=lambda s: print(f'  [{time.time() - T0:.0f}s]' + s), **kw)


# ---------------- style (paper_figures.ipynb) ----------------
import smplotlib  # noqa: F401,E402
plt.rcParams.update({"axes.linewidth": 0.4, "axes.labelsize": 9, "axes.titlesize": 10, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 8, "lines.linewidth": 0.8, "axes.grid": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight", "font.size": 9, "axes.labelpad": 1})
# blue at vmin, white at 1, dark red at vmax; log-spaced colour bar
_p1 = np.log(1 / a.vmin) / np.log(a.vmax / a.vmin)
CMAP = LinearSegmentedColormap.from_list('mu_sh', [
    (0.0, '#3b4cc0'), (0.5 * _p1, '#9bbcf7'), (_p1, '#ffffff'),
    (_p1 + 0.33 * (1 - _p1), '#f5a586'), (_p1 + 0.7 * (1 - _p1), '#c32b2f'), (1.0, '#5c0015')])
NORM = LogNorm(a.vmin, a.vmax)
LIM = a.lim
TICKS = [-1, 0, 1]


def corner(ax, s):
    ax.text(0.92, 0.92, s, transform=ax.transAxes, ha='right', va='top', fontsize=8)


def show(ax, x1, x2, Z, lines, **kw):
    ax.pcolormesh(x1, x2, np.clip(Z, 1e-3 * a.vmin, None), cmap=CMAP, norm=NORM, rasterized=True, **kw)
    for s_ in lines:
        ax.plot(s_[:, 0], s_[:, 1], c='k', lw=0.5)


def nice(h):
    """A round tick value below 0.8 h."""
    e = 10.0**np.floor(np.log10(0.8 * h))
    return max(f for f in (e, 2 * e, 5 * e) if f <= 0.8 * h)


def tick_fmt(ax_):
    ax_.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))


def draw_pair(axI, axS, lens, ell, a1, tag, lim=None, src=None, inset=False):
    """Image panel on c0 = 0 +- lim (units of ell) and source panel on +- src = (h_t, h_r) (default lim x lim)."""
    lim = LIM if lim is None else lim
    ht, hr = (lim, lim) if src is None else src
    print(f'[{time.time() - T0:.0f}s] {tag}')
    ccs, cas = caustic_lines(lens, ell, a1, (0.0, 0.0), 1.6 * lim)
    show(axI, *mu_image(lens, ell, a1, (0.0, 0.0), lim, 900), ccs, shading='auto')
    S = source_map(lens, ell, a1, (0.0, 0.0), (ht, hr))
    show(axS, np.linspace(-ht, ht, S.shape[1] + 1), np.linspace(-hr, hr, S.shape[0] + 1), S, cas)
    for ax_, (h1, h2) in ((axI, (lim, lim)), (axS, (ht, hr))):
        ax_.set_xlim(-h1, h1); ax_.set_ylim(-h2, h2)
        ax_.set_aspect('equal' if h1 == h2 else 'auto')
        t1, t2 = nice(h1), nice(h2)
        ax_.set_xticks([-t1, 0, t1]); ax_.set_yticks([-t2, 0, t2])
        tick_fmt(ax_.xaxis); tick_fmt(ax_.yaxis)
    corner(axI, 'image'); corner(axS, 'source')
    if not inset:
        return ccs, cas
    # zoom on the x_t > 0 lobe of the critical curve and on its caustic. Insets are drawn in coordinates relative to
    # the window centre: the caustic is ~1e-4 ell_r across at |y_t| ~ 0.3, below matplotlib's offset precision.
    lobe = np.concatenate([s_ for s_ in ccs if s_[:, 0].mean() > 0])
    c0 = 0.5 * (lobe.min(0) + lobe.max(0)); h0 = (lobe.max(0) - lobe.min(0)).max()
    lc, la = caustic_lines(lens, ell, a1, c0, 0.8 * h0, n=801)          # refined lobe and its caustic
    for ax, curves, plane in ((axI, lc, 'image'), (axS, la, 'source')):
        pts = np.concatenate(curves)
        cen = 0.5 * (pts.min(0) + pts.max(0))
        half = a.inset_pad * 0.5 * (pts.max(0) - pts.min(0)).max()
        if plane == 'image':
            x1, x2, Z = mu_image(lens, ell, a1, cen, half, 500)
            kw = dict(shading='auto')
        else:
            Z = source_map(lens, ell, a1, cen, half, nsrc=160)
            x1 = cen[0] + np.linspace(-half, half, Z.shape[1] + 1)
            x2 = cen[1] + np.linspace(-half, half, Z.shape[0] + 1)
            kw = {}
        axin = ax.inset_axes([0.55, 0.05, 0.4, 0.4])
        show(axin, x1 - cen[0], x2 - cen[1], Z, [c_ - cen for c_ in curves], **kw)
        axin.set_xlim(-half, half); axin.set_ylim(-half, half)
        axin.set_aspect('equal'); axin.set_xticks([]); axin.set_yticks([])
        axin.tick_params(which='both', left=False, right=False, top=False, bottom=False)
        for sp in axin.spines.values():
            sp.set_linewidth(0.6)
        ax.plot(*cen, 'o', ms=5, mfc='none', mec='k', mew=0.6)                     # marks the zoomed region
        axin.text(0.06, 0.94, rf'$\times{lim / half:.0f}$', transform=axin.transAxes, fontsize=6.5, va='top')


def panel_row(W, groups, L_=0.3, R_=0.4, B_=0.25, T_=0.08, G_IN=0.06, G_OUT=0.22, CG=0.08, CW=0.08):
    """`groups` pairs of square panels sharing y, plus a colour bar. Returns fig, axes, pair centres, header y."""
    n = 2 * groups
    side = (W - L_ - R_ - groups * G_IN - (groups - 1) * G_OUT - CG - CW) / n
    H = B_ + side + T_
    fig = plt.figure(figsize=(W, H))
    iax = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H])
    x0, x = [], L_
    for i in range(n):
        x0.append(x); x += side + (G_IN if i % 2 == 0 else G_OUT)
    axs = [iax(xx, B_, side, side) for xx in x0]
    for i, ax in enumerate(axs):
        ax.set_xlim(-LIM, LIM); ax.set_ylim(-LIM, LIM); ax.set_aspect('equal')
        ax.set_xticks(TICKS); ax.set_yticks(TICKS)
        if i:
            ax.tick_params(labelleft=False)
    cax = iax(x0[-1] + side + CG, B_, CW, side)
    cb = fig.colorbar(plt.cm.ScalarMappable(NORM, CMAP), cax=cax, extend='both')
    dec = 10.0**np.arange(np.ceil(np.log10(a.vmin) - 1e-9), np.floor(np.log10(a.vmax) + 1e-9) + 1)
    cb.ax.yaxis.set_major_locator(FixedLocator(dec))
    cb.ax.yaxis.set_minor_locator(NullLocator())
    cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    cb.ax.tick_params(which='both', direction='out', length=2, width=0.4, pad=1.5, left=False, right=True)
    cb.ax.minorticks_off()
    cb.set_label(r'$|\mu_{\rm sh}|$', fontsize=9)
    centres = [(x0[2 * j] + x0[2 * j + 1] + side) / 2 / W for j in range(groups)]
    return fig, axs, centres, (B_ + side + 0.07) / H


    return ccs, cas


def panel_grid(W, nrows, groups, L_=0.42, R_=0.4, B_=0.25, T_=0.08, G_IN=0.06, G_OUT=0.22, G_ROW=0.22, CG=0.08,
               CW=0.08, side=None, own_ticks=False, pad=1.5, HDR=0.07):
    """nrows x `groups` pairs of square panels (y shared along a row) and one colour bar spanning all rows.
    Returns fig, axs[row][col] (row 0 on top), pair centres, header y."""
    n = 2 * groups
    side = side or (W - L_ - R_ - groups * G_IN - (groups - 1) * G_OUT - CG - CW) / n
    H = B_ + nrows * side + (nrows - 1) * G_ROW + T_
    fig = plt.figure(figsize=(W, H))
    iax = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H])
    x0, x = [], L_
    for i in range(n):
        x0.append(x); x += side + (G_IN if i % 2 == 0 else G_OUT)
    ybot = [B_ + (nrows - 1 - r) * (side + G_ROW) for r in range(nrows)]
    axs = [[iax(xx, yb, side, side) for xx in x0] for yb in ybot]
    for row in axs:
        for i, ax in enumerate(row):
            if own_ticks:
                ax.tick_params(which='both', pad=pad)
            elif i:
                ax.tick_params(labelleft=False)
    top = ybot[0] + side
    cax = iax(x0[-1] + side + CG, B_, CW, top - B_)
    cb = fig.colorbar(plt.cm.ScalarMappable(NORM, CMAP), cax=cax, extend='both')
    dec = 10.0**np.arange(np.ceil(np.log10(a.vmin) - 1e-9), np.floor(np.log10(a.vmax) + 1e-9) + 1)
    cb.ax.yaxis.set_major_locator(FixedLocator(dec))
    cb.ax.yaxis.set_minor_locator(NullLocator())
    cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    cb.ax.tick_params(which='both', direction='out', length=2, width=0.4, pad=1.5, left=False, right=True)
    cb.ax.minorticks_off()
    cb.set_label(r'$|\mu_{\rm sh}|$', fontsize=9)
    centres = [(x0[2 * j] + x0[2 * j + 1] + side) / 2 / W for j in range(groups)]
    return fig, axs, centres, (top + HDR) / H


def panel_row(W, groups, **kw):
    fig, axs, c_, y_ = panel_grid(W, 1, groups, **kw)
    return fig, axs[0], c_, y_


def save(fig, name):
    os.makedirs(a.outdir, exist_ok=True)
    path = os.path.join(a.outdir, name)
    fig.savefig(path + '.pdf', bbox_inches='tight'); fig.savefig(path + '.png', dpi=250, bbox_inches='tight')
    print('wrote', path + '.pdf')


# (1) NFW (top) and gSIS (bottom): minimum and saddle at the same |mu_h|, each row in units of the minimum-image ell_r
#     of its model; source t-axis compressed (NFW: 1/tscale; gSIS: x0.5)
fig, axs, xc, yh = panel_grid(7.0, 2, 2, G_IN=0.30, G_OUT=0.55, G_ROW=0.30, CG=0.2, own_ticks=True, T_=0.42, HDR=0.2)
draw_pair(axs[0][0], axs[0][1], lens_nfw, ell_nfw, a1_min, 'NFW minimum', src=(LIM * a.src_t_nfw_min, LIM))
draw_pair(axs[0][2], axs[0][3], lens_nfw, a.sad_unit_nfw * ell_nfw, a1_sad, 'NFW saddle',
          src=(LIM, LIM * a.src_r_sad_nfw))
draw_pair(axs[1][0], axs[1][1], lens_gsis, ell_gsis, a1_min, 'gSIS minimum', src=(LIM * a.tscale_gsis, LIM))
draw_pair(axs[1][2], axs[1][3], lens_gsis, ell_gsis, a1_sad, 'gSIS saddle', src=(LIM, LIM))
_e = np.log10(a.sad_unit_nfw)
for ax_ in axs[0][2:]:                                    # axis multiplier, like matplotlib's offset text
    ax_.text(0.0, 1.02, rf'$\times10^{{{_e:.0f}}}$', transform=ax_.transAxes, ha='left', va='bottom', fontsize=7)
    _pad = ax_.xaxis.get_major_ticks()[0].get_pad()                 # level with the x tick labels (ticks point in)
    ax_.text(0.88, 0.0, rf'$\times10^{{{_e:.0f}}}$', ha='left', va='top', fontsize=7,
             transform=mtransforms.offset_copy(ax_.transAxes, fig=fig, x=3, y=-_pad - 3, units='points'))
YLAB_X, ROW_X = -0.17, -0.43          # [in from the panel's left edge] y-axis label and floating row name
U_ = {'NFW': r'[$\ell^m_{\rm NFW}$]', 'gSIS': r'[$\ell^m_{\rm gSIS}$]'}
for r_, (name, key) in enumerate([('NFW', 'NFW'), (rf'gSIS, $k={k:g}$', 'gSIS')]):
    ax_ = axs[r_][0]
    w_ = ax_.get_position().width * fig.get_figwidth()
    ax_.set_ylabel(r'$x_r$, $y_r$ ' + U_[key], fontsize=9); ax_.yaxis.set_label_coords(YLAB_X / w_, 0.5)
    ax_.text(ROW_X / w_, 0.5, name, transform=ax_.transAxes, rotation=90, ha='center', va='center', fontsize=10)
for ax_, v_ in zip(axs[1], ['x_t', 'y_t', 'x_t', 'y_t']):
    ax_.set_xlabel(rf'${v_}$ [$\ell^m$]', fontsize=9)
for x_, lab in zip(xc, [r'minimum macro-image ($u > 1$)', r'saddle macro-image ($u < 1$)']):
    fig.text(x_, yh, lab, ha='center', va='bottom', fontsize=10)
save(fig, 'compound_caustics')

# (2) gSIS only (previous layout), minimum and saddle in units of the minimum-image ell_r
fig, axs, xc, yh = panel_row(7.0, 2, T_=0.3)
draw_pair(axs[0], axs[1], lens_gsis, ell_gsis, a1_min, 'gSIS minimum', src=(LIM * a.tscale_gsis, LIM))
draw_pair(axs[2], axs[3], lens_gsis, ell_gsis, a1_sad, 'gSIS saddle', src=(LIM * a.tscale_gsis, LIM))
for x_, lab in zip(xc, [r'minimum macro-image ($u > 1$)', r'saddle macro-image ($u < 1$)']):
    fig.text(x_, yh, lab, ha='center', va='bottom', fontsize=10)
save(fig, 'compound_caustics_gsis')

# (3) NFW saddle in units of its own ell_r^s (radial-axis crossing of the saddle critical curve, the isolated radial
#     critical curve 1 - 2 kappa + kbar = 0); the curve reaches x_T (kbar = 1) on the t-axis. Source r-axis zoomed.
fig, axs, _, _ = panel_row(3.4, 1, L_=0.42, G_IN=0.42)
lim_s = a.lim_sad
axs[1].tick_params(labelleft=True)
ccs, cas = draw_pair(axs[0], axs[1], lens_nfw, ell_nfw_sad, a1_sad, 'NFW saddle (own scale)',
                     lim=lim_s, src=(lim_s, lim_s * a.rscale_sad))
axs[0].set_ylabel(r'NFW [$\ell_{{\rm NFW}, r}^s$]')
save(fig, 'compound_caustics_nfw_saddle')
cc_ext = np.abs(np.concatenate(ccs)).max(0); ca_ext = np.abs(np.concatenate(cas)).max(0)
pa = lambda p_: 0.5 * abs(np.dot(p_[:, 0], np.roll(p_[:, 1], 1)) - np.dot(p_[:, 1], np.roll(p_[:, 0], 1)))
A_s = max(pa(c_) for c_ in cas) * ell_nfw_sad**2
print(f'NFW saddle: ell_r^s = {ell_nfw_sad:.3g} r_s = {ell_nfw_sad * r_s:.3g} kpc, x_T = {x_T_nfw:.3g} r_s; '
      f'critical-curve half-extent (t, r) = {cc_ext.round(3)} ell_r^s, caustic (t, r) = {ca_ext.round(4)} ell_r^s; '
      f'caustic area = {A_s:.3g} r_s^2 = {A_s / (ks * x_T_nfw**2):.3g} kappa_s x_T^2')
