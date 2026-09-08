#!/usr/bin/env python
"""
fig_collapse_merged: replaces the eight-panel per-configuration collapse figure.

R7 asked what the four drive configurations are for, and noted they did not
connect to the model.  Overlaying them on shared axes answers that directly: if
the acceleration laws are configuration-independent, every configuration must
fall on the same universal curve.  Two panels instead of eight, and the claim is
read off one plot rather than compared across four.

Panels are generated at their display width (0.49\\textwidth) so the labels reach
the page at full size (R9/AE: figure readability).
"""
import os as _os
_ROOT = _os.environ.get('FISH_ROOT') or _os.path.dirname(_os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__))))
import os, sys, glob, pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import scienceplots          # noqa: F401
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = _ROOT
BURST = os.path.join(ROOT, 'experiment/burst_only/data')
MAN = os.path.join(BURST, 'manual_trial')
DATA = os.path.join(ROOT, 'experiment/data')
OUT = os.path.join(ROOT, 'experiment/outputs')
CACHE = os.path.join(OUT, '_collapse_cache.pkl')
sys.path.insert(0, BURST)
import fit_fish_data as ff

plt.style.use(['science', 'ieee'])
plt.rcParams['savefig.bbox'] = 'standard'
plt.rcParams['text.latex.preamble'] = \
    r'\usepackage{amsmath}\usepackage{newtxtext,newtxmath}'
PANEL_W = 3.44          # inches = 0.49 * IEEE text width (7.02 in)
plt.rcParams.update({
    'figure.figsize': (PANEL_W, PANEL_W * 0.60),
    'font.size': 8.0, 'axes.labelsize': 8.5, 'axes.titlesize': 8.0,
    'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.0,
    'axes.linewidth': 0.6, 'lines.linewidth': 1.1,
    'xtick.major.size': 2.6, 'ytick.major.size': 2.6,
    'legend.handlelength': 1.3, 'legend.handletextpad': 0.45,
    'legend.borderpad': 0.3, 'legend.labelspacing': 0.3,
})
R2_MIN = 0.90
FISH = [
    ('lyw3', sorted(glob.glob(os.path.join(MAN, 'trial_0000_*.h5'))), 'freq',
     '3-joint direct-drive', '#0072B2', 'o'),
    ('lyw4', sorted(glob.glob(os.path.join(DATA, 'trial_8000_*.h5'))), 'startup_freq',
     '4-joint direct-drive', '#009E73', 'D'),
    ('micro', sorted(glob.glob(os.path.join(DATA, 'trial_5000_*.h5'))), 'startup_freq',
     'cable, micro-servo', '#D55E00', 's'),
    ('yipin', sorted(glob.glob(os.path.join(MAN, 'trial_0001_*.h5'))), 'freq',
     'cable, Yipin-servo', '#CC79A7', '^'),
]


def fit_one(path):
    t, Vel, Trj, meta, tl = ff.load_file(path)
    tVc, Vc = ff.preprocess_signal(t, Vel, tl, kind='vel')
    tTc, Tc = ff.preprocess_signal(t, Trj, tl, kind='pos')
    tcom = np.intersect1d(tVc, tTc)
    if len(tcom) < 20:
        return None
    Vf, Tf = Vc[np.isin(tVc, tcom)], Tc[np.isin(tTc, tcom)]
    try:
        _, popt_v, _ = ff.fit_strategy_A(tcom, Vf, Tf)
        B_res, Bp = ff.fit_strategy_B(tcom, Vf, Tf, popt_v)
    except Exception:
        return None
    return tcom, Vf, Tf, Bp, (B_res['B_vel_R2'], B_res['B_pos_R2'])


if os.path.exists(CACHE):
    DAT = pickle.load(open(CACHE, 'rb'))
    print('loaded cache')
else:
    DAT = {}
    for key, files, fkey, lab, col, mk in FISH:
        rows, r2v, r2p = [], [], []
        for p in files:
            r = fit_one(p)
            if r is None:
                continue
            tcom, Vf, Tf, Bp, (Rv, Rp) = r
            if Rv < R2_MIN or Rp < R2_MIN:
                continue
            rows.append((tcom, Vf, Tf, Bp)); r2v.append(Rv); r2p.append(Rp)
        DAT[key] = dict(rows=rows, r2v=np.median(r2v) if r2v else np.nan,
                        r2p=np.median(r2p) if r2p else np.nan)
        print(f'  {key}: {len(rows)} trials, median R2 vel {DAT[key]["r2v"]:.3f}')
    pickle.dump(DAT, open(CACHE, 'wb'))

xx = np.linspace(-0.6, 4.2, 400)
for which, ystem, curve, ylab, ylim, loc in [
        ('vel', 'fig_collapse_vel', np.tanh(xx), r'$U/U_\infty$', (-0.05, 1.20), 'lower right'),
        ('pos', 'fig_collapse_pos', ff.logcosh_stable(xx), r'$(s-s_0)/(U_\infty\tau)$',
         (-0.15, 3.6), 'upper left')]:
    fig, ax = plt.subplots()
    for key, files, fkey, lab, col, mk in reversed(FISH):   # primary fish drawn last
        d = DAT[key]
        for tcom, Vf, Tf, Bp in d['rows']:
            U0, tao, t0, s0 = Bp
            y = Vf / U0 if which == 'vel' else (Tf - s0) / (U0 * tao)
            ax.scatter((tcom - t0) / tao, y, s=1.1, color=col, alpha=0.16, lw=0,
                       rasterized=True, zorder=2)
    ax.plot(xx, curve, 'k-', lw=1.5, zorder=6)
    ax.set_xlim(-0.6, 4.2); ax.set_ylim(*ylim)
    ax.set_xlabel(r'$(t-t_0)/\tau$'); ax.set_ylabel(ylab)
    h = [Line2D([], [], color='k', lw=1.5,
                label=r'$\tanh x$' if which == 'vel' else r'$\ln\cosh x$')]
    h += [Line2D([], [], ls='none', marker='o', color=c, ms=3.4,
                 label=f'{l} ($n={len(DAT[k]["rows"])}$)')
          for k, _, _, l, c, _ in FISH]
    ax.legend(handles=h, loc=loc, frameon=False)
    r2 = np.array([DAT[k]['r2v' if which == 'vel' else 'r2p'] for k, *_ in FISH])
    ax.text(0.985, 0.985 if loc == 'lower right' else 0.02,
            rf'median $R^2 = {np.nanmin(r2):.3f}$--${np.nanmax(r2):.3f}$',
            transform=ax.transAxes, ha='right',
            va='top' if loc == 'lower right' else 'bottom', fontsize=7.0)
    fig.subplots_adjust(left=0.125, right=0.985, top=0.97, bottom=0.185)
    fig.savefig(os.path.join(OUT, ystem + '.pdf'))
    fig.savefig(os.path.join(OUT, ystem + '.png'), dpi=500)
    plt.close(fig)
    print('wrote', ystem)
