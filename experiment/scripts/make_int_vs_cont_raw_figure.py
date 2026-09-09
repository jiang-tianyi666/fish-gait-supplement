#!/usr/bin/env python
"""
Intermittent vs continuous swimming: measured cost of transport.

Every point is a measurement.  Distance = net axial travel from position_world,
energy = integral of the raw power channel; CoT = E/(mD), m = 0.95716 kg.

Only CONVERGED cycles enter the intermittent side (start/end speed closing to
within 5%).  A whole multi-cycle window mixes the startup cycle with the final
cycle truncated by the end of the usable straight -- where the fish decelerates
to ~0.03 m/s and its instantaneous CoT reaches 130 J/kg/m -- and comparing that
against a clean continuous measurement window understates the intermittent gait
by 8-15 percentage points.

(a) raw CoT against mean speed, coloured by tail-beat frequency.
(b) saving against the speed-matched continuous baseline, with 95% CI where the
    measurement is replicated.  Shaded: the speed band in which the continuous
    baseline was actually measured; outside it the baseline is extrapolated.

Outputs experiment/outputs/fig_int_vs_cont_raw.{png,pdf}
"""
import os, sys, csv, glob, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figstyle
figstyle.apply_style(base=8.0)
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from unified_metrics import load, window, events, M
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(HERE))
REV = os.path.join(ROOT, 'campaigns')
SUB = os.path.join(ROOT, 'experiment', 'raw_data_closed_loop')
OUT = os.path.join(ROOT, 'experiment', 'outputs')
C = figstyle.PALETTE


def continuous(folder, up):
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
            ev = {e['name']: e['t'] for e in json.load(open(hp))}
            if 'measure_start' not in ev:
                continue
            a, b = ev['measure_start'], ev['measure_end']
        w = window(*load(os.path.join(dd, 'samples.npz'))[:4], a, b)
        if w:
            out.append(w)
    return out


CON = [('T0142_continuous_raw_valid_20260905', False, 0.51),
       ('C21_continuous_raw_valid_20260905', False, 0.84),
       ('C23_continuous_paper_20260906/formal_N5/raw_data', True, 0.98)]
CONR = [(fh, continuous(f, u)) for f, u, fh in CON]
CU = np.array([np.mean([w['Ubar'] for w in v]) for _, v in CONR])
CC = np.array([np.mean([w['cot'] for w in v]) for _, v in CONR])
bb, aa = np.polyfit(np.log(CU), np.log(CC), 1)
cont_at = lambda u: np.exp(aa) * np.asarray(u) ** bb

# ---- intermittent, converged cycles only ----------------------------------
INT = []
# every trough-to-trough cycle of every repeat run of each closed-loop gait
for g, f, pref in [('1', 2.7, 'R140'), ('2', 2.7, 'R170'), ('3', 2.7, 'R200'),
                   ('4', 2.4, 'R250'), ('5', 2.4, 'R285'), ('6', 2.4, 'R320')]:
    keep = []
    for fn in sorted(x for x in os.listdir(SUB)
                     if x.startswith(pref) and x.endswith('.npz')):
        t, s, P, ok, d = load(os.path.join(SUB, fn))
        v = np.asarray(d['speed'], float)
        tro = [float(e[0]) for e in d['events'] if e[1] == 'trough']
        for i in range(len(tro) - 1):
            w = window(t, s, P, ok, tro[i], tro[i + 1])
            if w is None:
                continue
            clo = 100 * (np.interp(tro[i + 1], t, v) / np.interp(tro[i], t, v) - 1)
            if abs(clo) <= 5:
                keep.append(w)
    if not keep:
        continue
    Cs = np.array([w['cot'] for w in keep])
    INT.append(dict(fam='closed-loop optimal gaits', f=f, n=len(keep),
                    U=float(np.mean([w['Ubar'] for w in keep])), C=float(Cs.mean()),
                    sd=float(Cs.std(ddof=1)) if len(Cs) > 1 else 0.0,
                    pts=[(w['Ubar'], w['cot']) for w in keep]))

for lab, pat in [('T0142', '*173011'), ('C21', '*161036'), ('C23', '*161459')]:
    keep, fq = [], None
    for sf in glob.glob(os.path.join(REV, '**', pat, 'summary.csv'), recursive=True):
        base = os.path.dirname(sf)
        for r in csv.DictReader(open(sf)):
            fp = os.path.join(base, 'raw_data',
                              os.path.basename(r['raw_data_path'].replace('\\', '/')))
            if not os.path.exists(fp):
                continue
            t, s, P, ok, d = load(fp)
            fq = float(d['freq'])
            ev = events(d)
            fd = np.abs(np.nan_to_num(np.asarray(d['fd_speed'], float)))
            cb = sorted(ev.get('cycle_boundary', {}).values())
            for k, t0 in sorted(ev.get('burst_start', {}).items()):
                if k == 0:
                    continue
                nx = [x for x in cb if x > t0 + 1e-6]
                if not nx:
                    continue
                w = window(t, s, P, ok, t0, nx[0])
                if w and abs(100 * (np.interp(nx[0], t, fd) / np.interp(t0, t, fd) - 1)) <= 5:
                    keep.append(w)
    if keep:
        INT.append(dict(fam='multi-cycle replays', f=fq, n=len(keep),
                        U=np.mean([w['Ubar'] for w in keep]),
                        C=np.mean([w['cot'] for w in keep]),
                        sd=np.std([w['cot'] for w in keep], ddof=1),
                        pts=[(w['Ubar'], w['cot']) for w in keep]))

AB = os.path.join(REV, 'R10-2B_time_switch_20260906_v2', 'experiments',
                  'r10_2b_time_switch_formal_20260906')
att = {r['raw_data_path'].split('\\')[-1][:-4]: r
       for r in csv.DictReader(open(os.path.join(AB, 'analysis', 'formal_cycle2_attempts.csv')))}
from collections import defaultdict
gg = defaultdict(list)
for fp in sorted(glob.glob(os.path.join(AB, 'raw_data', '*.npz'))):
    a = att.get(os.path.basename(fp)[:-4])
    if a is None or a['primary_set'] != 'True':
        continue
    t, s, P, ok, d = load(fp)
    ev = events(d)
    if 2 not in ev.get('burst_start', {}):
        continue
    t0 = ev['burst_start'][2]
    nx = sorted(x for x in ev.get('cycle_boundary', {}).values() if x > t0 + 1e-6)
    if not nx:
        continue
    w = window(t, s, P, ok, t0, nx[0])
    if w:
        gg[str(d['candidate_id'])].append((float(d['freq']), w))
for k, v in gg.items():
    INT.append(dict(fam='same-speed campaign', f=v[0][0], n=len(v),
                    U=np.mean([w['Ubar'] for _, w in v]),
                    C=np.mean([w['cot'] for _, w in v]),
                    sd=np.std([w['cot'] for _, w in v], ddof=1),
                    pts=[(w['Ubar'], w['cot']) for _, w in v]))

MK = {'closed-loop optimal gaits': 'o', 'multi-cycle replays': '^', 'same-speed campaign': 'D'}
cmap = plt.get_cmap('viridis')
nrm = plt.Normalize(0.5, 3.2)

fig, (axA, axB) = plt.subplots(1, 2, figsize=(10.4, 4.4),
                               gridspec_kw=dict(width_ratios=[1.2, 1]))

# ---- (a) raw CoT -----------------------------------------------------------
axA.axvspan(CU.min(), CU.max(), color=C['cloud'], alpha=0.30, lw=0, zorder=0)
axA.annotate('continuous baseline\nmeasured here', (0.5 * (CU.min() + CU.max()), 11.6),
             ha='center', fontsize=6.4, color=C['ink'])
uu = np.linspace(0.125, 0.345, 200)
axA.plot(uu, cont_at(uu), color=C['ink'], lw=1.3, ls='--', zorder=3)
axA.plot(uu[uu > CU.max()], cont_at(uu[uu > CU.max()]), color=C['ink'], lw=1.3,
         ls=':', zorder=3)
for fh, v in CONR:
    axA.scatter([w['Ubar'] for w in v], [w['cot'] for w in v], s=44, marker='s',
                facecolor='white', edgecolor=C['ink'], lw=1.3, zorder=5)
for r in INT:
    for u, c in r['pts']:
        axA.scatter(u, c, s=30, marker=MK[r['fam']], color=cmap(nrm(r['f'])),
                    lw=0.4, edgecolor='white', alpha=0.95, zorder=4)
axA.annotate('$f$ = 0.75 Hz\n(off-optimal)', (0.1441, 8.558), xytext=(24, 8),
             textcoords='offset points', fontsize=6.6, color=C['ink'],
             arrowprops=dict(arrowstyle='->', color=C['ink'], lw=0.8))
sm = plt.cm.ScalarMappable(cmap=cmap, norm=nrm); sm.set_array([])
cb = fig.colorbar(sm, ax=axA, pad=0.015, fraction=0.045)
cb.set_label('tail-beat frequency [Hz]', fontsize=7)
cb.ax.tick_params(labelsize=6.4)
h = [Line2D([], [], ls='none', marker='s', mfc='white', mec=C['ink'], mew=1.3, ms=6,
            label='continuous hold'),
     Line2D([], [], ls='--', color=C['ink'], lw=1.3, label='continuous baseline fit')]
h += [Line2D([], [], ls='none', marker=MK[k], color=C['ink'], ms=5, label=k) for k in MK]
axA.legend(handles=h, loc='upper right', frameon=False, fontsize=6.3, labelspacing=0.35)
axA.set_xlabel(r'mean speed $\bar U$ [m s$^{-1}$]')
axA.set_ylabel('CoT [J kg$^{-1}$ m$^{-1}$]')
axA.set_xlim(0.125, 0.345); axA.set_ylim(4.4, 12.0)
axA.set_title('(a) every converged measurement', loc='left', fontsize=8)

# ---- (b) saving ------------------------------------------------------------
axB.axvspan(CU.min(), CU.max(), color=C['cloud'], alpha=0.30, lw=0, zorder=0)
for r in sorted(INT, key=lambda r: r['U']):
    cu = cont_at(r['U']); sv = 100 * (1 - r['C'] / cu)
    col = cmap(nrm(r['f']))
    axB.scatter(r['U'], sv, s=52, marker=MK[r['fam']], color=col, lw=0.5,
                edgecolor='white', zorder=4)
    if r['n'] > 1:
        e = stats.t.ppf(0.975, r['n'] - 1) * r['sd'] / np.sqrt(r['n'])
        axB.plot([r['U']] * 2, [100 * (1 - (r['C'] + e) / cu), 100 * (1 - (r['C'] - e) / cu)],
                 color=col, lw=1.2, zorder=3)
inr = [r for r in INT if CU.min() <= r['U'] <= CU.max() and r['f'] >= 1.8]
sv = [100 * (1 - r['C'] / cont_at(r['U'])) for r in inr]
axB.axhspan(min(sv), max(sv), color=C['green'], alpha=0.16, lw=0, zorder=1)
axB.annotate(f'near-optimal $f$, inside the\nmeasured band: {min(sv):.0f}–{max(sv):.0f}%',
             (0.152, 0.5 * (min(sv) + max(sv))), fontsize=6.6, color=C['green'], va='center')
axB.annotate('$f$ = 0.75 Hz', (0.1441, 20.5), xytext=(6, -13),
             textcoords='offset points', fontsize=6.6, color=C['ink'],
             arrowprops=dict(arrowstyle='->', color=C['ink'], lw=0.8))
axB.annotate('baseline extrapolated $\\rightarrow$', (CU.max() + 0.004, 13.0),
             fontsize=6.4, color=C['ink'], alpha=0.8)
axB.set_xlabel(r'mean speed $\bar U$ [m s$^{-1}$]')
axB.set_ylabel('CoT saving vs continuous [%]')
axB.set_xlim(0.125, 0.345); axB.set_ylim(10, 42)
axB.set_title('(b) saving at speed-matched conditions', loc='left', fontsize=8)

fig.tight_layout(w_pad=1.4)
for ext in ('png', 'pdf'):
    p = os.path.join(OUT, f'fig_int_vs_cont_raw.{ext}')
    fig.savefig(p, dpi=210 if ext == 'png' else None, bbox_inches='tight')
    print('wrote', p)
