r"""LaTeX macros for every number quoted in the paper (<run>/macros.tex, e.g. mu_25/) and tables built from them
(<run>/CL.tex, CL_GO.tex, CL_WO.tex, SL.tex). All numbers: fiducial cut |mu_h| < 25 (cfg.mu_cut2), central Sigma_sh unless the macro name ends
in Lo / Hi (95% CI edges of Sigma_sh), and the fiducial cross section: per subhalo A = max(A_GO, A_WO).
Other cross-section definitions: the R_CL / pCL macros with the model name followed by GO (GO alone, e.g. \pCLOfourMinCDMGO),
WO (WO alone, e.g. \RCLthreeGSadCDMWOLo) or GOWO (A_GO + A_WO).
The CL table (<run>/CL.tex, tab:results) uses the fiducial macros for the minimum and saddle rows, plus a third row 'wave optics'
= the WO-only total over both branches (\pCL<scen>Tot<model>WO per event, \RCL<scen>Tot<model>WO). <run>/CL_GO.tex
(tab:results_go) and CL_WO.tex (tab:results_wo): minimum / saddle rows with the GO-only / WO-only macros, empty captions.

Scenarios: O4 = detection-weighted at O4a+O4b sensitivity ('det'); 3G = no selection effects ('intr').
Branches: Min (minimum image), Sad (saddle image), Tot.
  R_SL, R_CL [yr^-1]: Tot = Min + Sad (images). R_SL<scen>: at the cut; RSLall<scen> (SL.tex): no cut.
  R_CL^b = p^b(CL | cut) * R_SL^b(no cut) (the p at the cut extrapolated to all strongly lensed images), so
         R_CL = p x the SL.tex rate exactly; deliverables.json 'rates' R_CL_* are still normalized to the cut.
  WOperc<scen><model>: percent (includes the \% sign) of the total CL rate due to WO, both branches summed:
         R_WO / (R_WO + R_GO), with R_WO, R_GO the WO-only and GO-only rates (Min + Sad), 1 sig fig.
  p(CL): Min/Sad = per-image R_CL^b / R_SL^b; Tot = per event (eq:p_CL_add): probability that an image of the event is
         CL'd, for O4 given that at least one image is detected (cl/deliver.py, Deliver.event).
pCLratioAll<scen><Min|Sad|Tot><model>: p(CL) with no |mu_h| cut divided by p(CL) at the run's cut (fiducial cross section,
         central Sigma_sh; Tot per event), rounded to the nearest integer, e.g. \pCLratioAllthreeGTotCDM = how much larger the intrinsic p(CL) is without the cut.
fracMgtpCL<scen><Min|Sad|Tot><model>: percent of p(CL) (that branch / per event) from subhalos with m > m_split = 1e9 Msun.
fracWOdom<scen><Min|Sad|Tot><model>: percent of p(CL) and R_CL (that branch; Tot: p per event) from subhalos with A_WO > A_GO
         (tau-weighted attribution; per branch the same for p and R).
Every R*/pCL* macro has a twin with suffix Oom: nearest order of magnitude, 10^{n}.
Models: CDM (f_coll = 0), SIDMa (f_coll = 0.2), SIDMb (f_coll = 1).
"""
import numpy as np

MODELS = (('CDM', 0.0), ('SIDMa', 0.2), ('SIDMb', 1.0))
SCEN = (('Ofour', 'det'), ('threeG', 'intr'))
BR = (('Min', 'm'), ('Sad', 's'))
D = 'max'                                                       # fiducial cross section (cl.deliver.FID)
DEFS_MACRO = (('max', ''), ('GO', 'GO'), ('WO', 'WO'), ('GO+WO', 'GOWO'))   # (definition, macro suffix after the model name)
ROW_LABELS = {'Min': 'minimum', 'Sad': 'saddle', 'Tot': 'total', 'WO': 'wave optics'}  # CL / SL table row labels
CL_CAPTION = ('The primary results of this paper: compound lensing (CL, subhalo lensing given strong lensing by the host halo) '
              'probabilities and rates for our three \\acf{DM} scenarios: \\acf{CDM}, \\acf{SIDM} assuming that $f_{\\rm coll}=0.2$ '
              'of subhalos have gravothermally collapsed, and an extreme \\ac{SIDM} scenario in which all subhalos are collapsed. '
              'The cross-sections of subhalos near minimum macro-images (outside host critical curve) are generally much larger '
              'than those near saddle macro-images (inside host critical curve), and the rates and probabilities of detectable '
              'diffraction from wave optics is typically several orders of magnitude below the bulk of the contribution from '
              'geometric optics. Uncertainties in the subhalo surface density are the dominant source of error, introducing an '
              'uncertainty range spanning a factor of $\\approx 10$.')


def fmt(x, sig=2, dec_lo=-2):
    """Number as LaTeX math (no $): 2 significant figures, a \\cdot 10^n outside [10^dec_lo, 1000)."""
    x = float(x)
    if x == 0:
        return '0'
    e = int(np.floor(np.log10(abs(x))))
    m = round(x / 10**e, sig - 1)
    if abs(m) >= 10:
        m /= 10; e += 1
    if dec_lo <= e <= 2:
        return f'{x:.{max(sig - 1 - e, 0)}f}'
    ms = f'{m:.{sig - 1}f}'
    return f'{ms}\\cdot10^{{{e}}}'


def fmtr(x, sig, dec_lo=-1):
    """Table-entry number: rounded to `sig` significant figures first (148 -> 150 at sig=2), scientific below 10^dec_lo."""
    x = float(x)
    return '0' if x == 0 else fmt(float(f'{x:.{sig - 1}e}'), sig, dec_lo=dec_lo)


def oom(x):
    """Nearest order of magnitude (mantissa >= 5 rounds up) as LaTeX math: 10^{n}; zero -> 0."""
    x = float(x)
    if x == 0:
        return '0'
    e = int(np.floor(np.log10(abs(x))))
    n = e + 1 if abs(x) / 10.0**e >= 5 else e          # round up when the mantissa is >= 5
    return f'10^{{{n}}}'


def collect(summ, cfg, extra=None):
    """{macro name: value}. Numbers at the run's fiducial truncation |mu_h| < cfg.mu_cut2 (key cfg.cut_fiducial)."""
    CUT = cfg.cut_fiducial
    R, PB, PE = summ['rates'], summ['p_branch'], summ['p_event']
    out = {}
    O = lambda name, x: out.__setitem__(name + 'Oom', oom(x))        # every R/p macro also gets an order-of-magnitude twin
    # R_CL^b = p^b(CL | cut) * R_SL^b(no cut): p at the cut stands for the whole population, so the rate is normalized to all
    # strongly lensed images (the SL.tex rates), not only to those inside the cut (April, 2026-12-03)
    r_cl = lambda b, s_, d, f, sk: PB[f'p_{b}_{s_}_{d}_f{f:g}_{CUT}_{sk}'] * R[f'R_hL_{b}_{s_}_all']
    for sn, s_ in SCEN:
        tot = 0.0
        for bn, b in BR:
            v = R[f'R_hL_{b}_{s_}_{CUT}']
            out[f'RSL{sn}{bn}'] = fmtr(v, 1); O(f'RSL{sn}{bn}', v); tot += v
        out[f'RSL{sn}Tot'] = fmtr(tot, 1); O(f'RSL{sn}Tot', tot)
        tot = 0.0
        for bn, b in BR:                                  # all events, no |mu_h| cut (used by SL.tex)
            v = R[f'R_hL_{b}_{s_}_all']
            out[f'RSLall{sn}{bn}'] = fmtr(v, 2, dec_lo=-4); O(f'RSLall{sn}{bn}', v); tot += v   # table entry: 2 sig fig, decimal (0.065, not 6.5e-2)
        out[f'RSLall{sn}Tot'] = fmtr(tot, 2, dec_lo=-4); O(f'RSLall{sn}Tot', tot)
        for mn, f in MODELS:
            for d, dsuf in DEFS_MACRO:
                if d != D and f'p_m_{s_}_{d}_f{f:g}_{CUT}_mid' not in PB:          # deliverables from before 'max'
                    continue
                for sk, suf in (('mid', ''), ('lo', 'Lo'), ('hi', 'Hi')):
                    rt = 0.0
                    for bn, b in BR:
                        pv = PB[f'p_{b}_{s_}_{d}_f{f:g}_{CUT}_{sk}']
                        r = r_cl(b, s_, d, f, sk)
                        nm = f'{bn}{mn}{dsuf}{suf}'
                        rt += r; O(f'RCL{sn}{nm}', r); O(f'pCL{sn}{nm}', pv)
                        r, pv = (fmtr(x, 1) for x in (r, pv))      # every p / R macro (central, Lo, Hi): 1 sig fig, sci. below 0.1
                        out[f'RCL{sn}{nm}'] = r
                        out[f'pCL{sn}{nm}'] = pv
                    nm = f'Tot{mn}{dsuf}{suf}'
                    pt = PE[f'pev_{d}_f{f:g}_{s_}_{CUT}_{sk}']
                    O(f'RCL{sn}{nm}', rt); O(f'pCL{sn}{nm}', pt)
                    rt, pt = (fmtr(x, 1) for x in (rt, pt))
                    out[f'RCL{sn}{nm}'] = rt
                    out[f'pCL{sn}{nm}'] = pt
            for bn, b in BR:
                pw, pg = PB[f'p_{b}_{s_}_WO_f{f:g}_{CUT}_mid'], PB.get(f'p_{b}_{s_}_GO_f{f:g}_{CUT}_mid', 0.0)
                out[f'_dom{sn}{bn}{mn}'] = 'WO' if pw > pg else 'GO'          # internal (not written): which dominates
            # WO percentage of the total rate: R_WO / (R_WO + R_GO), branches summed
            rw = sum(r_cl(b, s_, 'WO', f, 'mid') for _, b in BR)
            rg = sum(r_cl(b, s_, 'GO', f, 'mid') for _, b in BR)
            out[f'WOperc{sn}{mn}'] = (fmt(100 * rw / (rw + rg), 1, dec_lo=-4) if rw + rg > 0 else '0') + '\\,\\%'
            # how much larger p(CL) is with no |mu_h| cut than at the run's cut: p_all / p_cut (fiducial A, central Sigma_sh)
            for bn, num, den in [(bn, PB[f'p_{b}_{s_}_{D}_f{f:g}_all_mid'], PB[f'p_{b}_{s_}_{D}_f{f:g}_{CUT}_mid'])
                                 for bn, b in BR] + [('Tot', PE[f'pev_{D}_f{f:g}_{s_}_all_mid'],
                                                      PE[f'pev_{D}_f{f:g}_{s_}_{CUT}_mid'])]:
                if den > 0:
                    out[f'pCLratioAll{sn}{bn}{mn}'] = f'{round(num / den):d}'      # nearest integer
    wd = summ.get('wo_dom')
    if wd:                                                # fraction of p(CL) / R_CL from subhalos with A_WO > A_GO
        for sn, s_ in SCEN:
            for mn, f in MODELS:
                for bn, b in BR + (('Tot', 'ev'),):
                    x = wd[f'frac_{b}_{s_}_f{f:g}_{CUT}']
                    out[f'fracWOdom{sn}{bn}{mn}'] = (fmt(100 * x, 1, dec_lo=-2) if x > 0 else '0') + '\\,\\%'
    ms_ = summ.get('mass_split')
    if ms_:                                               # fraction of p(CL) from subhalos with m > m_split (1e9 Msun)
        for sn, s_ in SCEN:
            for mn, f in MODELS:
                for bn, b in BR + (('Tot', 'ev'),):
                    x = ms_[f'frac_{b}_{s_}_f{f:g}_{CUT}']
                    out[f'fracMgtpCL{sn}{bn}{mn}'] = (fmt(100 * x, 2, dec_lo=-3) if x > 0 else '0') + '\\,\\%'   # percent
    for mn, f in MODELS:
        ms = summ['mu_stats'].get(f'CL_m_det_f{f:g}')
        if ms:
            out[f'muMedCLOfourMin{mn}'] = ms['median']           # all |mu_h| (no cut): where detected CL images sit
    ms = summ['mu_stats'].get('hL_m_det')
    if ms:
        out['muMedSLOfourMin'] = ms['median']
    # inputs
    out.update(RzeroMD=f'{cfg.md_R0:g}', gammaMD=f'{cfg.md_gamma:g}', kappaMD=f'{cfg.md_kappa:g}', zpMD=f'{cfg.md_zp:g}',
               SigmaSubLoFactor=10**cfg.log10_sigma_sh_lo, SigmaSubHiFactor=10**cfg.log10_sigma_sh_hi)
    if extra:
        out.update(extra)
    return out


def write_macros(vals, path):
    lines = ['% Generated by cl/macros.py (main.py deliver). Do not edit by hand.',
             '% fiducial |mu_h| cut of the run, per-subhalo max(A_GO, A_WO) (suffix GO / WO / GOWO: other cross sections), central Sigma_sh',
             '% (Lo/Hi: 95% CI edges). O4 = O4a+O4b detected, threeG = no selection.',
             '% Min/Sad/Tot: minimum image, saddle image, total (rates: Min + Sad; p: per event, eq:p_CL_add).',
             '% CDM: f_coll = 0; SIDMa: f_coll = 0.2; SIDMb: f_coll = 1.']
    for k, v in vals.items():
        if k.startswith('_'):
            continue
        lines.append(f'\\newcommand{{\\{k}}}{{\\ensuremath{{{v if isinstance(v, str) else fmt(v)}}}}}')
    with open(path, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')


def fmt0(x, sig, dec_lo=-1):
    """Table entry: dash for zero; decimals only for 0.1 <= |x| < 1000, else scientific."""
    x = float(x)
    if x == 0:
        return '---'
    x = float(f'{x:.{sig - 1}e}')                       # round to `sig` significant figures (148 -> 150 at sig=2)
    return '$' + fmt(x, sig, dec_lo=dec_lo) + '$'


def mcell(vals, name):
    """Table cell that references the macro `\\name` from macros.tex (dash if the value is exactly zero)."""
    return '---' if vals[name] in (0, '0') else f'\\{name}'


def cl_table(vals, dsuf, wo_row, caption, label):
    """CL table body (table* environment): columns = scenario | quantity | image | models; rows minimum and saddle, which reference
    \\{pCL,RCL}<scen><Min|Sad><model><dsuf>. wo_row: add a third row 'wave optics' with the WO-only total over both branches,
    \\{pCL,RCL}<scen>Tot<model>WO (p per event, R = minimum + saddle)."""
    mr = lambda n, t: f'\\multirow[c]{{{n}}}{{*}}{{{t}}}'
    scen = (('Ofour', 'O4'), ('threeG', '3G'))
    rows = [(b, ROW_LABELS[b], dsuf) for b in ('Min', 'Sad')] + ([('Tot', ROW_LABELS['WO'], 'WO')] if wo_row else [])
    vals = vals or {}
    t = ('\\begin{table*}[t]\n    \\centering\n    \\setlength{\\tabcolsep}{12pt}\n'
         '    \\begin{tabular}{c@{\\hspace{1em}}c@{\\hspace{1.5em}}cccc}\n'
         '    \\toprule\n     & & & \\acs{CDM} & \\acs{SIDM} ($f_{\\rm coll}=0.2$) & \\acs{SIDM} ($f_{\\rm coll}=1$) \\\\\n'
         '    \\midrule\n')
    lab = {('pCL', 'Ofour'): '$p({\\rm CL} | {\\rm det})$', ('pCL', 'threeG'): '$p({\\rm CL})$',
           ('RCL', 'Ofour'): '$R_{\\rm CL, det}$ [yr$^{-1}$]', ('RCL', 'threeG'): '$R_{\\rm CL}$ [yr$^{-1}$]'}
    blocks = [(q, lab[q, sn], sn, slab) for q in ('pCL', 'RCL') for sn, slab in scen]
    nr = len(rows)
    for n, (q, qn, sn, slab) in enumerate(blocks):
        for j, (bn, blab, ds) in enumerate(rows):
            cells = [mcell(vals, f'{q}{sn}{bn}{m}{ds}') for m, _ in MODELS]
            if bn == 'Tot' and ds == 'WO':                 # wave-optics row: upper limits
                cells = [c if c == '---' else f'$\\lesssim {c}$' for c in cells]
            t += f'    {mr(nr, slab) if j == 0 else ""} & {mr(nr, qn) if j == 0 else ""} & {blab} & ' + ' & '.join(cells) + ' \\\\\n'
        t += ('    \\midrule\n' * (2 if n == 1 else 1)) if n < len(blocks) - 1 else ''   # double rule between p and R
    t += '    \\bottomrule\n    \\end{tabular}\n'
    return t + f'    \\caption{{\\label{{{label}}}{caption}}}\n\\end{{table*}}\n'


def write_tables(path, vals=None):
    """<run>/CL.tex, CL_GO.tex, CL_WO.tex and SL.tex (next to `path`, tag preserved). every number is a macro from macros.tex
    (so the precision is that of the macros: 1 sig fig for p and R, 2 for the SL table; exact zeros print as a dash). SL rates include all events (no |mu_h| cut). Multirow cells are vertically centred."""
    import os
    d, base = os.path.dirname(path), os.path.basename(path)
    tag = base[len('tables'):-len('.tex')] if base.startswith('tables') else ''
    mr = lambda n, t: f'\\multirow[c]{{{n}}}{{*}}{{{t}}}'
    scen = (('Ofour', 'O4'), ('threeG', '3G'))
    brs = tuple((b, ROW_LABELS[b]) for b in ('Min', 'Sad', 'Tot'))
    hdr = '% Generated by cl/macros.py. Requires multirow, booktabs, and macros.tex (numbers are macros).\n'
    # ---- SL
    sl = hdr + ('\\begin{table}[t]\n    \\centering\n    \\setlength{\\tabcolsep}{7pt}\n    \\begin{tabular}{ccc}\n'
                '    \\toprule\n     & & $R_{\\rm SL}$ [yr$^{-1}$] \\\\\n    \\midrule\n')
    for k, (sn, slab) in enumerate(scen):
        for j, (bn, blab) in enumerate(brs):
            sl += f'    {mr(3, slab) if j == 0 else ""} & {blab} & {mcell(vals, f"RSLall{sn}{bn}")} \\\\\n'
        sl += '    \\midrule\n' if k == 0 else ''
    sl += ('    \\bottomrule\n    \\end{tabular}\n    \\caption{\\label{tab:R_SL}Rates of strongly lensed images.}\n'
           '\\end{table}\n')
    # ---- CL (tab:results: fiducial max(A_GO, A_WO) for minimum / saddle, plus the WO-only total row); CL_GO, CL_WO (one cross section
    # alone, empty captions)
    cl = hdr + cl_table(vals, '', wo_row=True, caption=CL_CAPTION, label='tab:results')
    open(f'{d}/CL{tag}.tex' if d else f'CL{tag}.tex', 'w').write(cl)
    for dsuf in ('GO', 'WO'):
        t_ = hdr + cl_table(vals, dsuf, wo_row=False, caption='', label=f'tab:results_{dsuf.lower()}')
        open(f'{d}/CL_{dsuf}{tag}.tex' if d else f'CL_{dsuf}{tag}.tex', 'w').write(t_)
    open(f'{d}/SL{tag}.tex' if d else f'SL{tag}.tex', 'w').write(sl)
