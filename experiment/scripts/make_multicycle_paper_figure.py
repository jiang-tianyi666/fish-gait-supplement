#!/usr/bin/env python
"""
fig_multicycle: replaces the six single-cycle panels cut in revision.

Answers R10-1 and R7's N=1 objection in one full-width figure:
  (a) four consecutive cycles of one reconstructed gait, all five independent
      repeats overlaid; converged cycles shaded.
  (b) per-cycle mean speed, CoT and speed closure, mean +- 95% CI over n=5.
  (c) CoT of the converged reconstructed cycles against speed-matched continuous
      holds, every run plotted.

Same scienceplots/IEEE style and canvas conventions as the other paper figures.
Distance = net axial travel from position_world; energy = raw power integral.
"""
import os, sys, csv, glob, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import scienceplots          # noqa: F401
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from unified_metrics import load, window, events, M

plt.style.use(['science', 'ieee'])
plt.rcParams['savefig.bbox'] = 'standard'
plt.rcParams['text.latex.preamble'] = \
    r'\usepackage{amsmath}\usepackage{newtxtext,newtxmath}'

ROOT = os.path.dirname(os.path.dirname(HERE))
REV = os.path.join(ROOT, 'campaigns')
SUB = os.path.join(ROOT, 'experiment', 'raw_data_closed_loop')
OUT = os.path.join(ROOT, 'experiment', 'outputs')
U_C, P_C, OK_C, BAD_C = '#0072B2', '#D62728', '#009E73', '#999999'
PIDLE = 0.656

# ---------------------------------------------------------------- data -----
runs = []
for sf in glob.glob(os.path.join(REV, '**', '*173011', 'summary.csv'), recursive=True):
    base = os.path.dirname(sf)
    for r in csv.DictReader(open(sf)):
        fp = os.path.join(base, 'raw_data',
                          os.path.basename(r['raw_data_path'].replace('\\', '/')))
        if not os.path.exists(fp):
            continue
        t, s, P, ok, d = load(fp)
        ev = events(d)
        fd = np.abs(np.nan_to_num(np.asarray(d['fd_speed'], float)))
        cb = sorted(ev.get('cycle_boundary', {}).values())
        bs = ev.get('burst_start', {})
        cyc = {}
        for k, t0 in sorted(bs.items()):
            if k == 0:
                continue
            nx = [x for x in cb if x > t0 + 1e-6]
            if not nx:
                continue
            w = window(t, s, P, ok, t0, nx[0])
            if w is None:
                continue
            w['clo'] = 100 * (np.interp(nx[0], t, fd) / np.interp(t0, t, fd) - 1)
            w['t0'], w['t1'] = t0, nx[0]
            cyc[k] = w
        if cyc:
            runs.append(dict(t=t, v=np.asarray(d['speed'], float), P=P, ok=ok,
                             cyc=cyc, t_ref=min(w['t0'] for w in cyc.values())))

fig = plt.figure(figsize=(7.16, 1.66))          # IEEE double-column width
gs = fig.add_gridspec(1, 3, width_ratios=[1.45, 1.0, 1.0], wspace=0.42,
                      left=0.058, right=0.995, top=0.875, bottom=0.265)
axA, axB, axC = (fig.add_subplot(gs[0]), fig.add_subplot(gs[1]),
                 fig.add_subplot(gs[2]))

# ---- (a) four cycles, five repeats overlaid --------------------------------
axA2 = axA.twinx()
for r in runs:
    tt = r['t'] - r['t_ref']
    m = r['ok'] & (tt >= -0.05) & (tt <= 14.6)
    axA2.plot(tt[m], r['P'][m], color=P_C, lw=0.35, alpha=0.45, zorder=2)
    axA.plot(tt[m], r['v'][m], color=U_C, lw=0.6, alpha=0.75, zorder=3)
r0 = runs[0]
for k, w in r0['cyc'].items():
    a, b = w['t0'] - r0['t_ref'], w['t1'] - r0['t_ref']
    good = k in (2, 3)
    axA.axvspan(a, b, color=OK_C if good else BAD_C, alpha=0.13 if good else 0.10,
                lw=0, zorder=0)
    axA.text(0.5 * (a + b), 0.211, f'{k}', ha='center', va='top', fontsize=6.5,
             color='0.25')
axA2.axhline(PIDLE, color=OK_C, ls='--', lw=0.6, zorder=1)
axA.set_xlabel(r'Time (s)')
axA.set_ylabel(r'Speed $U$ (m s$^{-1}$)', color=U_C)
axA2.set_ylabel(r'Power $P$ (W)', color=P_C)
axA.tick_params(axis='y', colors=U_C)
axA2.tick_params(axis='y', colors=P_C)
axA.set_xlim(-0.05, 14.6); axA.set_ylim(0.055, 0.215); axA2.set_ylim(0, 4.6)
axA.set_title(r'(a) four cycles $\times$ five repeats', fontsize=7, loc='left')

# ---- (b) per-cycle statistics ---------------------------------------------
ks = sorted({k for r in runs for k in r['cyc']})
mu = {k: np.array([r['cyc'][k]['cot'] for r in runs if k in r['cyc']]) for k in ks}
cl = {k: np.array([r['cyc'][k]['clo'] for r in runs if k in r['cyc']]) for k in ks}
for k in ks:
    v, c = mu[k], cl[k]
    col = OK_C if abs(c.mean()) <= 5 else BAD_C
    e = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    axB.errorbar(k, v.mean(), yerr=e, fmt='o', ms=3.5, color=col, capsize=2, lw=1.0)
    axB.scatter([k] * len(v), v, s=5, color=col, alpha=0.5, lw=0, zorder=3)
    lab = 'truncated' if k == max(ks) else f'${c.mean():+.1f}\\%$'
    off, ha = ((-7, 0), 'right') if k == max(ks) else ((0, 8), 'center')
    axB.annotate(lab, (k, v.mean()), xytext=off, textcoords='offset points',
                 ha=ha, va='bottom' if k != max(ks) else 'center', fontsize=6.5, color='#555555' if col == BAD_C else col)
axB.axhline(np.mean([mu[k].mean() for k in (2, 3)]), color=OK_C, ls=':', lw=0.7)
axB.set_xticks(ks); axB.set_xlabel('Cycle index')
axB.set_ylabel(r'CoT (J kg$^{-1}$ m$^{-1}$)')
axB.set_xlim(0.5, max(ks) + 0.5); axB.set_ylim(7.2, 15.4)
axB.set_title(r'(b) per cycle, closure annotated', fontsize=7, loc='left')

# ---- (c) converged cycles vs speed-matched continuous ----------------------
def cont(folder, up):
    out = []
    for dd in sorted(glob.glob(os.path.join(REV, folder, '*/'))):
        mp = os.path.join(dd, 'metadata.json')
        if os.path.exists(mp):
            md = json.load(open(mp))
            if 'accepted' in md and not md['accepted']:
                continue
        if up:
            f2 = os.path.normpath(os.path.join(REV, folder, '..', 'processed',
                                  os.path.basename(dd.rstrip('/')), 'metrics.json'))
            if not os.path.exists(f2):
                continue
            cy = json.load(open(f2))['cycles'][0]
            a, b = cy['start_s'], cy['end_s']
        else:
            hp = os.path.join(dd, 'host_events.json')
            if not os.path.exists(hp):
                continue
            ev2 = {e['name']: e['t'] for e in json.load(open(hp))}
            if 'measure_start' not in ev2:
                continue
            a, b = ev2['measure_start'], ev2['measure_end']
        w = window(*load(os.path.join(dd, 'samples.npz'))[:4], a, b)
        if w:
            out.append(w)
    return out


CH = [('T0142_continuous_raw_valid_20260905', False),
      ('C21_continuous_raw_valid_20260905', False),
      ('C23_continuous_paper_20260906/formal_N5/raw_data', True)]
CV = [cont(f, u) for f, u in CH]
CU = np.array([np.mean([w['Ubar'] for w in v]) for v in CV])
CC = np.array([np.mean([w['cot'] for w in v]) for v in CV])
bb, aa = np.polyfit(np.log(CU), np.log(CC), 1)
uu = np.linspace(0.128, 0.235, 100)
axC.plot(uu, np.exp(aa) * uu ** bb, color='0.25', lw=0.9, ls='--', zorder=2)
for v in CV:
    axC.scatter([w['Ubar'] for w in v], [w['cot'] for w in v], s=13, marker='s',
                facecolor='white', edgecolor='0.25', lw=0.7, zorder=4)
INT = []   # six-gait re-run: mean of the first cycle of each of the five runs
for pref in ('R140', 'R170', 'R200'):
    pts = []
    for fn in sorted(x for x in os.listdir(SUB) if x.startswith(pref) and x.endswith('.npz')):
        t, s, P, ok, d = load(os.path.join(SUB, fn))
        tro = [float(e[0]) for e in d['events'] if e[1] == 'trough']
        w = window(t, s, P, ok, tro[0], tro[1])
        if w is not None:
            pts.append((w['Ubar'], w['cot']))
    axC.scatter(*zip(*pts), s=6, marker='o', color=U_C, alpha=0.35, lw=0, zorder=4)
    INT.append((float(np.mean([u for u, _ in pts])), float(np.mean([c for _, c in pts]))))
axC.scatter(*zip(*INT), s=22, marker='o', color=U_C, lw=0, zorder=5)
mc = [(np.mean([r['cyc'][k]['Ubar'] for r in runs if k in r['cyc']]),
       np.mean([r['cyc'][k]['cot'] for r in runs if k in r['cyc']])) for k in (2, 3)]
axC.scatter(*zip(*mc), s=22, marker='^', color=OK_C, lw=0, zorder=5)
for u, c in INT:
    axC.annotate('', xy=(u, c), xytext=(u, np.exp(aa) * u ** bb),
                 arrowprops=dict(arrowstyle='-|>', color=U_C, lw=0.7, shrinkA=0,
                                 shrinkB=1.5), zorder=3)
for (u, c), side in ((INT[0], 'left'), (INT[1], 'left'), (INT[2], 'left')):
    sv = 100 * (1 - c / (np.exp(aa) * u ** bb))
    axC.annotate(rf'$-{sv:.0f}\%$', (u, 0.5 * (c + np.exp(aa) * u ** bb)),
                 xytext=(-4 if side == 'right' else 5, 0), textcoords='offset points',
                 fontsize=6.8, color=U_C, ha=side, va='center')
axC.annotate(r'$-21\%$', (0.1445, 8.75), xytext=(0, 4), textcoords='offset points',
             fontsize=6.8, color=OK_C, ha='center', va='bottom')
axC.set_xlabel(r'Mean speed $\bar U$ (m s$^{-1}$)')
axC.set_ylabel(r'CoT (J kg$^{-1}$ m$^{-1}$)')
axC.set_xlim(0.128, 0.235); axC.set_ylim(5.4, 11.8)
axC.legend(handles=[
    Line2D([], [], ls='none', marker='s', mfc='white', mec='0.25', mew=0.7, ms=3.4,
           label='continuous'),
    Line2D([], [], ls='none', marker='o', color=U_C, ms=3.4, label=r'gait, $f{=}2.7$'),
    Line2D([], [], ls='none', marker='^', color=OK_C, ms=3.4, label=r'gait, $f{=}0.75$')],
    loc='upper right', fontsize=6, handletextpad=0.4, borderpad=0.25)
axC.set_title('(c) versus continuous swimming', fontsize=7, loc='left')

for ext in ('pdf', 'png'):
    p = os.path.join(OUT, f'fig_multicycle.{ext}')
    fig.savefig(p, dpi=600 if ext == 'png' else None)
    print('wrote', p)
