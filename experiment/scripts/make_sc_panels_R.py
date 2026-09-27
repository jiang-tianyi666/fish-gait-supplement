#!/usr/bin/env python
"""
Six combined single-cycle panels (fig_sc_R140..R320) for the closed-loop
validation gaits (Table, Gaits 1-6), assembled in LaTeX as fig:singlecycle.

Each panel overlays speed U (blue, left axis) and onboard power P (red, right
axis) over one measured trough-to-trough cycle (time normalized by the cycle
period T), with burst (orange) / coast (blue) shading, U_i / U_f set-point
lines (gray dashed / dotted) and idle power (green dashed).

Cycle bounds come from the recorded events: first 'trough' -> 'coast_start'
(burst end) -> second 'trough'.

Rebuilt with newtx (Times) math so the s^{-1} minus in the axis label survives
the IEEE PDF conversion (the previous Computer-Modern version dropped it).
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import scienceplots          # noqa: F401
import matplotlib.pyplot as plt

plt.style.use(['science', 'ieee'])
plt.rcParams['savefig.bbox'] = 'standard'
plt.rcParams['text.latex.preamble'] = r'\usepackage{amsmath}\usepackage{newtxtext,newtxmath}'

import os as _os
_ROOT = _os.environ.get('FISH_ROOT') or _os.path.dirname(_os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__))))
ROOT = _ROOT
SUB  = os.path.join(ROOT, 'experiment/raw_data_closed_loop')
OUT  = os.path.join(ROOT, 'experiment/outputs')
PIDLE = 0.656

U_COLOR = '#0072B2'   # blue  (speed, left axis)
P_COLOR = '#D62728'   # red   (power, right axis)
BURST   = '#E69F00'   # orange shading (burst)
COAST   = '#0072B2'   # blue shading   (coast)
IDLE_C  = '#1a7d3c'   # green (idle power line)

# one cycle per gait: the first cycle of the round-1 run of the 2026-09-26 re-run
import glob as _glob
# one cycle per gait: the run whose first-cycle CoT is closest to the gait median
from unified_metrics import load as _um_load, window as _um_window


def _median_run(prefix):
    rows = []
    for fp in sorted(_glob.glob(os.path.join(SUB, prefix + '_*.npz'))):
        t, s, P, ok, d = _um_load(fp)
        tro = [float(e[0]) for e in d['events'] if e[1] == 'trough']
        w = _um_window(t, s, P, ok, tro[0], tro[1])
        rows.append((w['cot'], os.path.basename(fp)))
    med = float(np.median([c for c, _ in rows]))
    return min(rows, key=lambda r: abs(r[0] - med))[1]


RUNS = [(p, _median_run(p)) for p in ('R140', 'R170', 'R200', 'R250', 'R285', 'R320')]


def cycle_bounds(d):
    """first trough -> coast_start (burst end) -> second trough."""
    ev = d['events']
    troughs = [float(e[0]) for e in ev if e[1] == 'trough']
    t1, t2 = troughs[0], troughs[1]
    cst = [float(e[0]) for e in ev if e[1] == 'coast_start' and t1 < float(e[0]) < t2]
    burst_end = cst[0] if cst else t1 + 0.5 * (t2 - t1)
    return t1, burst_end, t2


def panel(run, fn):
    d = np.load(os.path.join(SUB, fn), allow_pickle=True)
    t, spd, P = d['t'], d['speed'], d['power']
    t1, be, t2 = cycle_bounds(d)
    T = t2 - t1
    m = (t >= t1) & (t <= t2)
    tn = (t[m] - t1) / T
    bn = (be - t1) / T
    Ui = float(d['first_trough_speed_Ui'])
    Uf = float(d['burst_target_speed_Uf'])
    vmean = float(d['ref_vmean'])
    freq = float(d['freq'])

    fig, ax = plt.subplots(figsize=(3.2, 1.75))
    ax2 = ax.twinx()

    # burst / coast shading
    ax.axvspan(0.0, bn, color=BURST, alpha=0.22, lw=0)
    ax.axvspan(bn, 1.0, color=COAST, alpha=0.12, lw=0)

    # set-point guide lines
    ax.axhline(Ui, color='0.55', ls='--', lw=0.6)
    ax.axhline(Uf, color='0.55', ls=':',  lw=0.7)

    # power (right axis) drawn first, then speed on top
    ax2.plot(tn, P[m], color=P_COLOR, lw=0.8, ls='-')
    ax2.axhline(PIDLE, color=IDLE_C, ls='--', lw=0.7)
    # the controller detects troughs on fd_speed (grey); the Kalman-smoothed speed
    # (blue) lags it by ~0.2 s, so the cycle closes on the grey trace
    fd = np.abs(np.nan_to_num(np.asarray(d['fd_speed'], float)))
    ax.plot(tn, fd[m], color='0.6', lw=0.6, ls='-')
    ax.plot(tn, spd[m], color=U_COLOR, lw=1.3, ls='-')
    ax.plot([0.0, 1.0], [np.interp(t1, t, fd), np.interp(t2, t, fd)], 'v', color='k', ms=3.2)

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0, float(max(np.max(spd[m]), np.max(fd[m]))) * 1.12)
    ax2.set_ylim(0, max(5.0, float(np.max(P[m])) * 1.05))

    ax.set_xlabel(r'$t/T$', fontsize=7)
    ax.set_ylabel(r'$U$ (m\,s$^{-1}$)', color=U_COLOR, fontsize=7)
    ax2.set_ylabel(r'$P$ (W)', color=P_COLOR, fontsize=7)
    ax.tick_params(axis='y', colors=U_COLOR, labelsize=6)
    ax2.tick_params(axis='y', colors=P_COLOR, labelsize=6)
    ax.tick_params(axis='x', labelsize=6)
    ax.spines['left'].set_color(U_COLOR)
    ax2.spines['right'].set_color(P_COLOR)
    ax.set_title(rf"$\bar U$={vmean:.2f}, $f$={freq:.1f} Hz", fontsize=7, pad=2)

    fig.subplots_adjust(left=0.17, right=0.85, top=0.87, bottom=0.22)
    stem = f"fig_sc_{run}"
    fig.savefig(os.path.join(OUT, stem + '.pdf'))
    fig.savefig(os.path.join(OUT, stem + '.png'), dpi=600)
    plt.close(fig)
    print('wrote', stem, f'(Ubar={vmean:.2f}, f={freq:.1f}, Ui={Ui:.3f}, Uf={Uf:.3f}, burst_frac={bn:.2f})')


if __name__ == '__main__':
    for run, fn in RUNS:
        panel(run, fn)
