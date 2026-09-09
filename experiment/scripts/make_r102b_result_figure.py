#!/usr/bin/env python
"""
R10-2B same-speed neighbourhood: RESULT figure for the author's response.

The rebuttal states this campaign in a 4-column table plus prose.  The table
cannot show the three things Reviewer 10 actually asked about, so this figure
does:

  (a) the speed neighbourhood itself -- every accepted repeat, so the reader can
      see how tightly the four gaits are matched and how much residual spread
      remains (this is what makes it a same-speed comparison at all);
  (b) measured CoT per repeat against the pre-registered model prediction --
      the model sits uniformly high by ~14.5%, and the ranking survives that
      offset;  significant Holm-corrected contrasts are annotated;
  (c) robustness: the group means under all four analysis cuts, showing that
      the predicted-optimal f = 2.4 Hz measures lowest in every one of them,
      which is the answer to "is it truly the most energy-efficient".

Outputs experiment/outputs/fig_r102b_result.{png,pdf}
"""
import os as _os
import sys
import csv
import glob
import warnings

import numpy as np

warnings.filterwarnings('ignore')
_ROOT = _os.environ.get('FISH_ROOT') or _os.path.dirname(_os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__))))
HERE = _os.path.dirname(_os.path.abspath(__file__))
sys.path.insert(0, HERE)

from unified_metrics import load, window, events, tail_off          # noqa: E402
from optimize_cot import PCOAST, load_freq_params, cot              # noqa: E402
import figstyle                                                     # noqa: E402
import matplotlib.pyplot as plt                                     # noqa: E402
from matplotlib.lines import Line2D                                 # noqa: E402

figstyle.apply_style(base=7.0)
C = figstyle.PALETTE
REV = _os.path.join(_ROOT, 'campaigns')
if not _os.path.isdir(REV):
    REV = _os.path.join(_ROOT, 'campaigns')
OUT = _os.path.join(_ROOT, 'experiment', 'outputs')
P = dict((f, (U, t)) for f, U, t in load_freq_params())

AB = _os.path.join(REV, 'R10-2B_time_switch_20260906_v2', 'experiments',
                   'r10_2b_time_switch_formal_20260906')
att = {r['raw_data_path'].split('\\')[-1][:-4]: r
       for r in csv.DictReader(open(_os.path.join(AB, 'analysis',
                                                  'formal_cycle2_attempts.csv')))}

runs = []
for fp in sorted(glob.glob(_os.path.join(AB, 'raw_data', '*.npz'))):
    lab = _os.path.basename(fp)[:-4]
    a = att.get(lab)
    if a is None:
        continue
    t, s, Pw, ok, d = load(fp)
    ev = events(d)
    if 2 not in ev.get('burst_start', {}) or 2 not in ev.get('coast_start', {}):
        continue
    t0, tsw = ev['burst_start'][2], ev['coast_start'][2]
    nxt = sorted(x for x in ev.get('cycle_boundary', {}).values() if x > t0 + 1e-6)
    if not nxt:
        continue
    w = window(t, s, Pw, ok, t0, nxt[0])
    if w is None:
        continue
    fd = np.abs(np.nan_to_num(np.asarray(d['fd_speed'], float)))
    toff = tail_off(t, np.asarray(d['pwm_cmd'], float), tsw, nxt[0])
    w.update(cand=str(d['candidate_id']), f=float(d['freq']),
             prim=a['primary_set'] == 'True', comp=a['complete'] == 'True',
             Ui=float(np.interp(t0, t, fd)), Uf=float(np.interp(toff, t, fd)),
             clo=100 * (np.interp(nxt[0], t, fd) / np.interp(t0, t, fd) - 1))
    runs.append(w)

K = ['F18', 'F21', 'F24', 'F30']
FREQ = {'F18': 1.8, 'F21': 2.1, 'F24': 2.4, 'F30': 3.0}
CUTS = [('accepted', lambda r: r['prim']),
        ('all complete', lambda r: r['comp']),
        (r'$|$clo$|\leq10\%$', lambda r: r['comp'] and abs(r['clo']) <= 10),
        (r'$|$clo$|\leq6\%$', lambda r: r['comp'] and abs(r['clo']) <= 6)]

prim = {k: [r for r in runs if r['cand'] == k and r['prim']] for k in K}
model = {}
for k in K:
    rs = prim[k]
    Uinf, tau = P[FREQ[k]]
    model[k] = cot(np.mean([r['Ui'] for r in rs]), np.mean([r['Uf'] for r in rs]),
                   Uinf, tau, FREQ[k], PCOAST)[0]

x = np.arange(len(K))
OPT = K.index('F24')                       # the predicted optimum
COL = [C['cloud'], C['cloud'], C['vermillion'], C['cloud']]
rng = np.random.default_rng(0)             # deterministic jitter

fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.05))

# ---- (a) the speed neighbourhood ------------------------------------------
a0 = ax[0]
allU = np.concatenate([[r['Ubar'] for r in prim[k]] for k in K])
gm = np.array([np.mean([r['Ubar'] for r in prim[k]]) for k in K])
a0.axhspan(gm.min(), gm.max(), color=C['sky'], alpha=0.16, lw=0, zorder=0)
for i, k in enumerate(K):
    u = np.array([r['Ubar'] for r in prim[k]])
    a0.scatter(i + rng.uniform(-.16, .16, len(u)), u, s=11, color=COL[i],
               edgecolors='white', linewidths=.3, zorder=3)
    a0.plot([i - .28, i + .28], [u.mean()] * 2, color=C['ink'], lw=1.3, zorder=4)
a0.set_xticks(x); a0.set_xticklabels([f'{FREQ[k]}' for k in K])
a0.set_xlabel(r'Tail-beat frequency $f$ (Hz)')
a0.set_ylabel(r'Mean speed $\bar U$ (m s$^{-1}$)')
a0.set_xlim(-.55, len(K) - .45)
a0.set_ylim(allU.min() - .0016, allU.max() + .0032)
a0.annotate(f'group means span {100 * (gm.max() / gm.min() - 1):.1f}%',
            xy=(0.03, 0.93), xycoords='axes fraction', ha='left', va='top',
            fontsize=5.8, color=C['ink'])
a0.set_title('(a) same-speed neighbourhood', fontsize=7, loc='left')

# ---- (b) measured CoT vs the pre-registered prediction ---------------------
a1 = ax[1]
for i, k in enumerate(K):
    c = np.array([r['cot'] for r in prim[k]])
    a1.scatter(i + rng.uniform(-.16, .16, len(c)), c, s=11, color=COL[i],
               edgecolors='white', linewidths=.3, zorder=3)
    m, sd = c.mean(), c.std(ddof=1)
    ci = 1.96 * sd / np.sqrt(len(c))
    a1.errorbar(i, m, yerr=ci, color=C['ink'], lw=1.1, capsize=2.2, zorder=4)
    a1.plot([i - .3, i + .3], [model[k]] * 2, color=C['blue'], lw=1.3,
            ls=(0, (4, 1.6)), zorder=5)
a1.set_xticks(x); a1.set_xticklabels([f'{FREQ[k]}' for k in K])
a1.set_xlabel(r'Tail-beat frequency $f$ (Hz)')
a1.set_ylabel(r'CoT (J kg$^{-1}$ m$^{-1}$)')
a1.set_xlim(-.55, len(K) - .45)
top = max(np.max([r['cot'] for r in prim[k]]) for k in K)
for j, (i0, i1, lab) in enumerate([(0, 2, '$p$=0.004'), (0, 1, '$p$=0.025')]):
    yy = top + 0.16 + 0.20 * j
    a1.plot([i0, i0, i1, i1], [yy - .05, yy, yy, yy - .05], lw=.7, color=C['ink'])
    a1.text((i0 + i1) / 2, yy + .02, lab, ha='center', fontsize=5.6)
a1.set_ylim(min(model.values()) - .40, top + 0.72)
a1.legend(handles=[Line2D([], [], color=C['blue'], lw=1.3, ls=(0, (4, 1.6)),
                          label='model prediction'),
                   Line2D([], [], color=C['ink'], lw=1.1, marker='',
                          label=r'measured mean $\pm$95% CI')],
          loc='lower left', frameon=False, fontsize=5.6, handlelength=1.8,
          borderpad=.1, labelspacing=.25)
a1.set_title('(b) predicted vs measured', fontsize=7, loc='left')

# ---- (c) the same ranking under every analysis cut -------------------------
a2 = ax[2]
mk = ['o', 's', '^', 'D']
for j, (lab, sel) in enumerate(CUTS):
    ys, xs = [], []
    for i, k in enumerate(K):
        rs = [r for r in runs if r['cand'] == k and sel(r)]
        if rs:
            xs.append(i); ys.append(np.mean([r['cot'] for r in rs]))
    a2.plot(xs, ys, marker=mk[j], ms=3.4, lw=.9, label=lab,
            color=plt.get_cmap('viridis')(j / 3.6), zorder=3)
a2.axvline(OPT, color=C['vermillion'], lw=1.0, ls=(0, (2, 1.6)), zorder=1)
a2.set_xticks(x); a2.set_xticklabels([f'{FREQ[k]}' for k in K])
a2.set_xlabel(r'Tail-beat frequency $f$ (Hz)')
a2.set_ylabel(r'Group mean CoT (J kg$^{-1}$ m$^{-1}$)')
a2.set_xlim(-.55, len(K) - .45)
a2.legend(loc='upper center', ncol=2, frameon=False, fontsize=5.4,
          handlelength=1.5, columnspacing=.9, borderpad=.1, labelspacing=.25)
yl = a2.get_ylim(); a2.set_ylim(yl[0] - .06 * (yl[1] - yl[0]),
                                yl[1] + .50 * (yl[1] - yl[0]))
yl2 = a2.get_ylim()
a2.annotate('predicted\noptimum', xy=(OPT + .12, yl2[0] + .46 * (yl2[1] - yl2[0])),
            ha='left', va='center', fontsize=5.6, color=C['vermillion'],
            linespacing=1.05)
a2.set_title('(c) lowest under every cut', fontsize=7, loc='left')

fig.subplots_adjust(left=0.062, right=0.995, top=0.90, bottom=0.185, wspace=0.34)
for ext in ('png', 'pdf'):
    p = _os.path.join(OUT, 'fig_r102b_result.' + ext)
    fig.savefig(p, dpi=300 if ext == 'png' else None)
    print('wrote', p)

print('\nspeed neighbourhood: %.4f .. %.4f m/s  (spread %.1f%%)'
      % (allU.min(), allU.max(), 100 * np.ptp(allU) / allU.mean()))
for j, (lab, sel) in enumerate(CUTS):
    means = {k: np.mean([r['cot'] for r in runs if r['cand'] == k and sel(r)] or [np.nan])
             for k in K}
    best = min((v, k) for k, v in means.items() if np.isfinite(v))[1]
    print(f'  cut {lab:22s} lowest = {best}')
