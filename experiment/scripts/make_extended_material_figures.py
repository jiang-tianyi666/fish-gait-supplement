#!/usr/bin/env python
"""
Figures for EXTENDED_MATERIAL.pdf: the worked examples that the letter had no
room for, from raw record to reconstructed gait to sustained execution to the
continuous-swimming comparison.  Everything here is computed from the archives
in this repository with the same conventions as the letter.

  fig_ext_trial            one acceleration trial as recorded (f = 2.4 Hz, N = 7
                           beats): track in the tank, axial position, speed,
                           onboard power, tail command
  fig_ext_reconstruction   the integer-beat windows cut from that trial, each
                           compared with the model cycle for the same
                           (f, U_i, U_f); the measured (U, CoT) points against
                           the analytic envelope
  fig_ext_design           designing a gait for a target speed (0.20 m/s):
                           per-frequency optima, the winning gait's parameters,
                           and the predicted periodic waveform against the
                           measured closed-loop cycles run at those set-points
  fig_ext_multicycle_full  the complete time histories of the five multi-cycle
                           repeats behind Fig. 7 (four consecutive cycles)
  fig_ext_closedloop_full  the complete time history of one run of each of the
                           six closed-loop gaits (the runs the single-cycle
                           panels of Fig. S8 are cut from)
  fig_ext_continuous       continuous swimming at the same mean speed: how the
                           hold is run, its time history next to the intermittent
                           gait, and the CoT comparison

Prints the tables used in the document.  Outputs to experiment/outputs/.
"""
import os as _os
import sys
import csv
import glob
import json
import warnings

import numpy as np

warnings.filterwarnings('ignore')
_ROOT = _os.environ.get('FISH_ROOT') or _os.path.dirname(_os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__))))
HERE = _os.path.dirname(_os.path.abspath(__file__))
sys.path.insert(0, HERE)

from optimize_cot import (M, PCOAST, KC, Pb, load_freq_params, burst_tD,   # noqa: E402
                          coast_tD, cot as model_cot, optimal_frontier, solve_Ui)
from unified_metrics import load, window, events                         # noqa: E402
from reconstruct_windows import first_return_time                        # noqa: E402
import figstyle                                                          # noqa: E402
import matplotlib.pyplot as plt                                          # noqa: E402
from matplotlib.lines import Line2D                                      # noqa: E402
from matplotlib.patches import Rectangle                                 # noqa: E402
from scipy.integrate import trapezoid as trap                            # noqa: E402

figstyle.apply_style(base=7.0)
C = figstyle.PALETTE
OUT = _os.path.join(_ROOT, 'experiment/outputs')
GRID = _os.path.join(_ROOT, 'experiment/burst_coast/phase_a_grid_20260420/raw_data')
CL = _os.path.join(_ROOT, 'experiment/raw_data_closed_loop')
MC = _os.path.join(_ROOT, 'campaigns/multicycle_strategy_compare_20260905_173011',
                   'multicycle_strategy_compare_20260905_173011')
CONT = _os.path.join(_ROOT, 'campaigns/C21_continuous_raw_valid_20260905')
WIN = _os.path.join(OUT, 'windows_trial0_integerbeat.npz')
FRONT = _os.path.join(OUT, 'cot_frontier_trial0.npz')

TRIAL = 'trial_0017.npz'          # f = 2.4 Hz, N = 7 beats, three admissible windows
TANK = (2.7, 1.5)                 # m, still-water tank
PARAMS = {f: (U, t) for f, U, t in load_freq_params()}
COL_B, COL_C = '#F2C06B', '#9DC3E6'   # burst / coast shading, as in Fig. 7


def save(fig, stem):
    for ext in ('png', 'pdf'):
        fig.savefig(_os.path.join(OUT, stem + '.' + ext), dpi=400 if ext == 'png' else None)
    plt.close(fig)
    print('wrote', stem)


def model_cycle(f, Ui, Uf, dt=0.01):
    """Predicted periodic cycle for gait (f, U_i, U_f): speed and power vs time."""
    Uinf, tau = PARAMS[f]
    tb, Db = burst_tD(Ui, Uf, Uinf, tau)
    tc, Dc = coast_tD(Ui, Uf)
    t1 = np.arange(0, tb, dt)
    u1 = Uinf * np.tanh(np.arctanh(Ui / Uinf) + t1 / tau)
    t2 = np.arange(0, tc, dt)
    u2 = Uf / (1 + Uf * t2 / KC)
    t = np.concatenate([t1, tb + t2]); u = np.concatenate([u1, u2])
    p = np.where(t < tb, Pb(f), PCOAST)
    return t, u, p, dict(tb=tb, tc=tc, Db=Db, Dc=Dc, T=tb + tc, D=Db + Dc,
                         Ubar=(Db + Dc) / (tb + tc), duty=tb / (tb + tc),
                         E=Pb(f) * tb + PCOAST * tc,
                         cot=(Pb(f) * tb + PCOAST * tc) / (M * (Db + Dc)), N=f * tb)


# ----------------------------------------------------------------------------
def grid_trial(fn):
    d = np.load(_os.path.join(GRID, fn), allow_pickle=True)
    t, vx, P, pwm = d['t'], d['vx'], d['P'], d['pwm_cmd']
    f, nb = float(d['freq']), int(d['n_burst'])
    # burst end exactly as reconstruct_windows.py defines it
    on = np.abs(pwm) > 0.02
    be_pwm = float(t[on][-1])
    mpk = (t >= be_pwm) & (t <= min(float(d['trial_end']), be_pwm + 1.5))
    t_pk = float(t[mpk][np.argmax(vx[mpk])])
    be = be_pwm + 0.5 * max(0.0, t_pk - be_pwm)
    return d, t, vx, P, pwm, f, nb, be, float(d['trial_end'])


def fig_trial():
    d, t, vx, P, pwm, f, nb, be, tend = grid_trial(TRIAL)
    xy = d['position_world']
    # envelope of every track, to place the tank outline
    xs, ys = [], []
    for fp in glob.glob(_os.path.join(GRID, '*.npz')):
        dd = np.load(fp, allow_pickle=True)
        if str(dd['final_status']) != 'success':
            continue
        p = dd['position_world']; xs += [p[:, 0].min(), p[:, 0].max()]; ys += [p[:, 1].min(), p[:, 1].max()]
    cx, cy = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))

    fig = plt.figure(figsize=(7.16, 7.4))
    gs0 = fig.add_gridspec(1, 1, left=0.09, right=0.98, bottom=0.70, top=0.965)
    gs = fig.add_gridspec(4, 1, height_ratios=[1, 1, 1, 0.7],
                          left=0.09, right=0.98, bottom=0.055, top=0.63, hspace=0.16)
    # (a) track in the tank
    ax = fig.add_subplot(gs0[0])
    ax.add_patch(Rectangle((cx - TANK[0] / 2, cy - TANK[1] / 2), TANK[0], TANK[1], fill=False,
                           lw=1.2, ec=C['ink'], ls='-', zorder=1))
    ax.add_patch(Rectangle((min(xs), min(ys)), max(xs) - min(xs), max(ys) - min(ys), fill=False,
                           lw=0.8, ec='0.55', ls='--', zorder=1))
    sc = ax.scatter(xy[:, 0], xy[:, 1], c=t, cmap='viridis', s=4, lw=0, zorder=3)
    ib = np.searchsorted(t, be)
    ax.plot(xy[0, 0], xy[0, 1], 'o', mfc='white', mec=C['ink'], ms=6, zorder=4)
    ax.plot(xy[ib, 0], xy[ib, 1], 's', mfc=COL_B, mec=C['ink'], ms=6, zorder=4)
    ax.plot(xy[-1, 0], xy[-1, 1], 'D', mfc=COL_C, mec=C['ink'], ms=6, zorder=4)
    ax.annotate('start (rest)', xy[0], xytext=(6, -12), textcoords='offset points', fontsize=6)
    ax.annotate('tail off', xy[ib], xytext=(6, 8), textcoords='offset points', fontsize=6)
    ax.annotate('end of record', xy[-1], xytext=(-40, 10), textcoords='offset points', fontsize=6)
    cb = fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.03)
    cb.set_label('time (s)', fontsize=6.5); cb.ax.tick_params(labelsize=6)
    ax.set_aspect('equal'); ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')
    ax.set_xlim(cx - TANK[0] / 2 - 0.1, cx + TANK[0] / 2 + 0.1)
    ax.set_ylim(cy - TANK[1] / 2 - 0.1, cy + TANK[1] / 2 + 0.1)
    ax.set_title(f'(a) track of the marker in the tank, {TRIAL[:-4]}; solid: 2.7 × 1.5 m tank to scale, '
                 'centred on the envelope of all 261 tracks (dashed)', loc='left', fontsize=6.8)

    # right column: time histories
    s = np.concatenate([[0], np.cumsum(0.5 * (vx[1:] + vx[:-1]) * np.diff(t))])
    beats = np.arange(nb + 1) / f
    panels = [('axial position $s$ (m)', s, C['ink']), (r'speed $U$ (m s$^{-1}$)', vx, C['blue']),
              ('power $P$ (W)', P, C['vermillion']), ('tail command', pwm, '0.3')]
    axs = []
    for i, (lab, y, col) in enumerate(panels):
        ax = fig.add_subplot(gs[i]); axs.append(ax)
        ax.axvspan(0, be, color=COL_B, alpha=0.45, lw=0)
        ax.axvspan(be, tend, color=COL_C, alpha=0.35, lw=0)
        ax.plot(t, y, '-', color=col, lw=0.9)
        for b in beats:
            ax.axvline(b, color='0.6', lw=0.4, ls=':')
        ax.set_ylabel(lab, fontsize=6.5)
        ax.set_xlim(0, tend)
        if i < 3:
            ax.tick_params(labelbottom=False)
    axs[1].axhline(PARAMS[f][0], color=C['blue'], lw=0.7, ls='--')
    axs[1].text(tend * 0.99, PARAMS[f][0], r'$U_\infty(f)$ fit', ha='right', va='top', fontsize=6, color=C['blue'])
    axs[2].axhline(Pb(f), color=C['vermillion'], lw=0.7, ls='--')
    axs[2].axhline(PCOAST, color=C['green'], lw=0.7, ls='--')
    axs[2].text(tend * 0.99, Pb(f), r'$\bar P_b(f)$', ha='right', va='bottom', fontsize=6, color=C['vermillion'])
    axs[2].text(tend * 0.99, PCOAST, r'$P_{idle}$', ha='right', va='bottom', fontsize=6, color=C['green'])
    axs[3].set_xlabel('time from burst start (s)')
    axs[0].set_title(f'(b) as recorded: f = {f:g} Hz, N = {nb} beats, amplitude 0.46; '
                     'dotted = beat boundaries k/f', loc='left', fontsize=6.8)
    save(fig, 'fig_ext_trial')
    print(f'  trial {TRIAL}: f={f}, N={nb}, tail off at {be:.2f} s (command {nb/f:.2f} s), '
          f'record {tend:.1f} s, distance {s[-1]:.2f} m, v_peak {vx.max():.3f}')


# ----------------------------------------------------------------------------
def fig_reconstruction():
    d, t, vx, P, pwm, f, nb, be, tend = grid_trial(TRIAL)
    Uinf, tau = PARAMS[f]
    v_peak = float(np.interp(be, t, vx))
    rows = []
    for k in range(nb):
        t1 = k / f
        Ui = float(np.interp(t1, t, vx))
        t2 = first_return_time(t, vx, be, Ui) if Ui < v_peak else None
        ok = t2 is not None and t2 <= tend
        r = dict(k=k, t1=t1, Ui=Ui, Uf=v_peak, t2=t2, ok=ok)
        if ok:
            mw = (t >= t1) & (t <= t2)
            tw = np.concatenate(([t1], t[mw], [t2])); vw = np.interp(tw, t, vx); pw = np.interp(tw, t, P)
            D, E = trap(vw, tw), trap(pw, tw)
            r.update(tb=be - t1, tc=t2 - be, D=D, E=E, Ubar=D / (t2 - t1), cot=E / (M * D))
            tb, Db = burst_tD(Ui, v_peak, Uinf, tau); tc, Dc = coast_tD(Ui, v_peak)
            r.update(tb_m=tb, tc_m=tc, D_m=Db + Dc, Ubar_m=(Db + Dc) / (tb + tc),
                     cot_m=model_cot(Ui, v_peak, Uinf, tau, f, PCOAST)[0])
        rows.append(r)

    fig = plt.figure(figsize=(7.16, 4.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], left=0.075, right=0.985, bottom=0.09, top=0.94,
                          hspace=0.42, wspace=0.26)
    # (a) the trial with every candidate window
    ax = fig.add_subplot(gs[0, :])
    ax.axvspan(0, be, color=COL_B, alpha=0.4, lw=0); ax.axvspan(be, tend, color=COL_C, alpha=0.3, lw=0)
    ax.plot(t, vx, '-', color=C['blue'], lw=1.1, zorder=3)
    cmap = plt.get_cmap('viridis')
    for r in rows:
        col = cmap(r['k'] / max(nb - 1, 1))
        ax.plot(r['t1'], r['Ui'], 'o', color=col, ms=4, zorder=4)
        if r['ok']:
            ax.plot([r['t1'], r['t2']], [r['Ui'], r['Ui']], '-', color=col, lw=1.0, zorder=2)
            ax.plot(r['t2'], r['Ui'], 's', color=col, ms=4, zorder=4)
            ax.annotate(f"k={r['k']}", (r['t2'], r['Ui']), xytext=(4, -2), textcoords='offset points',
                        fontsize=6, color=col)
        else:
            ax.plot([r['t1'], tend], [r['Ui'], r['Ui']], ':', color=col, lw=0.8, zorder=2)
            low = [q['k'] for q in rows if not q['ok'] and q['Ui'] < 0.02]
            if r['Ui'] < 0.02 and r['k'] != low[-1]:
                continue
            lab = (f"k={','.join(map(str, low))}: $U_i\\approx0$, no return before the record ends"
                   if r['Ui'] < 0.02 else f"k={r['k']}: no return before the record ends")
            ax.annotate(lab, (tend, r['Ui']), xytext=(-3, 2), textcoords='offset points',
                        ha='right', fontsize=5.4, color=col)
    ax.plot(be, v_peak, '^', color=C['ink'], ms=5, zorder=5)
    ax.annotate(r'$U_f = v_\mathrm{peak}$ at tail-off', (be, v_peak), xytext=(6, 4), textcoords='offset points', fontsize=6)
    ax.set_xlim(0, tend); ax.set_ylim(0, v_peak * 1.25)
    ax.set_xlabel('time from burst start (s)'); ax.set_ylabel(r'speed $U$ (m s$^{-1}$)')
    ax.set_title(f'(a) integer-beat windows on {TRIAL[:-4]} (f = {f:g} Hz, N = {nb}): '
                 'start at beat k/f with speed $U_i$ (circle), end where the coast returns to $U_i$ (square)',
                 loc='left', fontsize=6.6)
    # (b) measured vs model cycle for the middle admissible window
    ok = [r for r in rows if r['ok']]
    r = ok[len(ok) // 2]
    ax = fig.add_subplot(gs[1, 0])
    mw = (t >= r['t1']) & (t <= r['t2'])
    ax.plot(t[mw] - r['t1'], vx[mw], '-', color=C['blue'], lw=1.2, label='measured window')
    tm, um, pm, mm = model_cycle(f, r['Ui'], r['Uf'])
    ax.plot(tm, um, '--', color=C['vermillion'], lw=1.2, label=r'model cycle, same $(f,U_i,U_f)$')
    ax.axvline(r['tb'], color=C['blue'], lw=0.6, ls=':'); ax.axvline(mm['tb'], color=C['vermillion'], lw=0.6, ls=':')
    ax.set_xlabel('time from window start (s)'); ax.set_ylabel(r'speed $U$ (m s$^{-1}$)')
    ax.legend(loc='upper right', fontsize=6)
    ax.set_title(f"(b) window k={r['k']}: measured vs model", loc='left', fontsize=6.8)
    # (c) the windows in the (U, CoT) plane with the envelope and this trial's neighbours
    ax = fig.add_subplot(gs[1, 1])
    w = np.load(WIN, allow_pickle=True); fr = np.load(FRONT)
    ax.scatter(w['v_mean'], w['cot'], s=4, color=C['cloud'], lw=0, label='all 498 windows')
    ax.plot(fr['idle'][:, 0], fr['idle'][:, 1], '-', color=C['vermillion'], lw=1.6, label='analytic envelope')
    for rr in ok:
        col = cmap(rr['k'] / max(nb - 1, 1))
        ax.plot(rr['Ubar'], rr['cot'], 'o', color=col, ms=6, mec=C['ink'], mew=0.5, zorder=5)
        ax.plot(rr['Ubar_m'], rr['cot_m'], 'x', color=col, ms=6, mew=1.2, zorder=5)
        ax.annotate(f"k={rr['k']}", (rr['Ubar'], rr['cot']), xytext=(5, 3), textcoords='offset points', fontsize=6)
    h = [Line2D([], [], ls='none', marker='o', color='0.4', mec=C['ink'], ms=5, label='this trial, measured'),
         Line2D([], [], ls='none', marker='x', color='0.4', ms=6, mew=1.2, label='this trial, model'),
         Line2D([], [], color=C['vermillion'], lw=1.6, label='analytic envelope'),
         Line2D([], [], ls='none', marker='o', color=C['cloud'], ms=3, label='all 498 windows')]
    ax.legend(handles=h, loc='upper right', fontsize=5.8)
    ax.set_xlim(0, 0.46); ax.set_ylim(0, 18)
    ax.set_xlabel(r'mean speed $\bar U$ (m s$^{-1}$)'); ax.set_ylabel(r'CoT (J kg$^{-1}$ m$^{-1}$)')
    ax.set_title('(c) the three windows as operating points', loc='left', fontsize=6.8)
    save(fig, 'fig_ext_reconstruction')

    print('\n  windows of', TRIAL, f'(f={f}, N={nb}, U_f=v_peak={v_peak:.3f}, tail-off {be:.2f} s)')
    print(f"  {'k':>2} {'t1':>5} {'U_i':>6} | {'t_b meas':>8} {'model':>6} | {'t_c meas':>8} {'model':>6} | "
          f"{'D meas':>6} {'model':>6} | {'Ubar meas':>9} {'model':>6} | {'CoT meas':>8} {'model':>6}")
    for r in rows:
        if r['ok']:
            print(f"  {r['k']:>2} {r['t1']:5.2f} {r['Ui']:6.3f} | {r['tb']:8.2f} {r['tb_m']:6.2f} | {r['tc']:8.2f} {r['tc_m']:6.2f} | "
                  f"{r['D']:6.3f} {r['D_m']:6.3f} | {r['Ubar']:9.3f} {r['Ubar_m']:6.3f} | {r['cot']:8.2f} {r['cot_m']:6.2f}")
        else:
            print(f"  {r['k']:>2} {r['t1']:5.2f} {r['Ui']:6.3f} | coast never returns to U_i before the record ends -> discarded")


# ----------------------------------------------------------------------------
def closed_loop_cycles(prefix):
    """(t, speed, P, trough times) of every run of one gait."""
    out = []
    for fp in sorted(glob.glob(_os.path.join(CL, prefix + '_*.npz'))):
        d = np.load(fp, allow_pickle=True)
        tro = [float(e[0]) for e in d['events'] if e[1] == 'trough']
        cs = [float(e[0]) for e in d['events'] if e[1] == 'coast_start']
        out.append(dict(fp=fp, d=d, t=np.asarray(d['t'], float), U=np.asarray(d['speed'], float),
                        P=np.asarray(d['power'], float), troughs=tro, coasts=cs,
                        Ui=float(d['coast_trigger_speed_Ui']), Uf=float(d['burst_target_speed_Uf']),
                        f=float(d['freq'])))
    return out


def fig_design(Ubar_target=0.20):
    # per-frequency optimum at the target speed, and the overall optimum
    print(f'\n  gait design for Ubar = {Ubar_target} m/s: per-frequency optimum')
    print(f"  {'f':>4} {'U_inf':>6} {'tau':>5} | {'U_i':>6} {'U_f':>6} {'t_b':>6} {'N=f t_b':>7} {'t_c':>6} {'duty':>5} {'CoT':>6}")
    per = []
    for f, (U, tau) in PARAMS.items():
        r = optimal_frontier([Ubar_target], PCOAST, params=[(f, U, tau)])
        if not r:
            print(f'  {f:4.1f} {U:6.3f} {tau:5.2f} | infeasible (U_inf below target)'); continue
        _, c, _, Ui, Uf, _, duty = r[0]
        _, _, _, m = model_cycle(f, Ui, Uf)
        per.append((f, c, Ui, Uf, m))
        print(f"  {f:4.1f} {U:6.3f} {tau:5.2f} | {Ui:6.3f} {Uf:6.3f} {m['tb']:6.2f} {m['N']:7.2f} {m['tc']:6.2f} {duty:5.3f} {c:6.3f}")
    fs, cs, Uis, Ufs, ms = zip(*per)
    ib = int(np.argmin(cs)); f_star, Ui_s, Uf_s, m_s = fs[ib], Uis[ib], Ufs[ib], ms[ib]
    print(f"  -> optimum f*={f_star} Hz, U_i*={Ui_s:.3f}, U_f*={Uf_s:.3f}, t_b={m_s['tb']:.2f} s "
          f"({m_s['N']:.1f} beats), t_c={m_s['tc']:.2f} s, T={m_s['T']:.2f} s, duty={m_s['duty']:.3f}, "
          f"D={m_s['D']:.3f} m, E={m_s['E']:.2f} J, CoT={m_s['cot']:.3f}")

    # the closed-loop gait actually run nearest this target (gait 3)
    runs = closed_loop_cycles('R200')
    Ui_r, Uf_r, f_r = runs[0]['Ui'], runs[0]['Uf'], runs[0]['f']
    tm, um, pm, mm = model_cycle(f_r, Ui_r, Uf_r)
    print(f"  closed-loop gait 3 set-points: f={f_r}, U_i*={Ui_r}, U_f*={Uf_r} -> model t_b={mm['tb']:.2f} s "
          f"({mm['N']:.1f} beats), t_c={mm['tc']:.2f} s, T={mm['T']:.2f} s, Ubar={mm['Ubar']:.3f}, CoT={mm['cot']:.3f}")

    fig = plt.figure(figsize=(7.16, 4.4))
    gs = fig.add_gridspec(2, 2, left=0.075, right=0.985, bottom=0.10, top=0.93, hspace=0.45, wspace=0.26)
    # (a) per-frequency CoT at the target speed
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(fs, cs, 'o-', color=C['blue'], ms=4, lw=1)
    ax.plot(f_star, cs[ib], 'D', color=C['vermillion'], ms=7, mec=C['ink'], mew=0.5, zorder=5)
    ax.annotate(f'$f^*={f_star}$ Hz', (f_star, cs[ib]), xytext=(8, 6), textcoords='offset points', fontsize=6.5)
    ax.set_xlabel('tail-beat frequency $f$ (Hz)'); ax.set_ylabel(r'cheapest CoT at $\bar U=%.2f$' % Ubar_target)
    ax.set_title(f'(a) Algorithm 1 at $\\bar U={Ubar_target}$ m/s: one candidate per frequency', loc='left', fontsize=6.8)
    # (b) at f*, CoT and burst length against the width of the speed band U_f - U_i
    ax = fig.add_subplot(gs[0, 1])
    U, tau = PARAMS[f_star]
    from scipy.optimize import brentq
    dUs = np.linspace(0.004, 0.16, 60)
    band = []
    for dU in dUs:
        try:
            Ui = brentq(lambda ui: (burst_tD(ui, ui + dU, U, tau)[1] + coast_tD(ui, ui + dU)[1]) /
                        (burst_tD(ui, ui + dU, U, tau)[0] + coast_tD(ui, ui + dU)[0]) - Ubar_target,
                        1e-3, U - dU - 1e-3)
        except ValueError:
            continue
        _, _, _, m = model_cycle(f_star, Ui, Ui + dU)
        band.append((dU, Ui, m['cot'], m['N'], m['tc'], m['T']))
    band = np.array(band)
    ax.plot(band[:, 0], band[:, 2], '-', color=C['vermillion'], lw=1.4, label='CoT (left)')
    ax2 = ax.twinx()
    ax2.plot(band[:, 0], band[:, 3], '--', color=C['blue'], lw=1.2, label='burst length $N=f\\,t_b$ (right)')
    ax2.plot(band[:, 0], band[:, 5], ':', color=C['green'], lw=1.2, label='cycle period $T$ (s, right)')
    dU_run = Uf_r0 = None
    runs0 = closed_loop_cycles('R200')
    dU_run = runs0[0]['Uf'] - runs0[0]['Ui']
    ax.axvline(dU_run, color='0.4', lw=0.7, ls='--')
    ax.text(dU_run, ax.get_ylim()[1] if False else band[:, 2].max(), f'  band used\n  ({dU_run:.3f} m/s)', fontsize=6, va='top')
    ax.set_xlabel(r'speed band $U_f-U_i$ (m s$^{-1}$)'); ax.set_ylabel(r'CoT at $\bar U=%.2f$' % Ubar_target, color=C['vermillion'])
    ax2.set_ylabel('$N$ (beats), $T$ (s)', color=C['blue'])
    ax.set_ylim(band[:, 2].min() * 0.97, band[:, 2].min() * 1.10)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc='upper left', fontsize=5.8)
    ax.set_title(f'(b) at $f^*={f_star}$ Hz: CoT is flat in the band width; the band sets $N$ and $T$', loc='left', fontsize=6.8)
    print('  band width vs CoT / beats / period at f*:')
    for dU in (0.01, 0.02, 0.04, 0.08, 0.12, 0.16):
        i = np.argmin(abs(band[:, 0] - dU))
        print(f"    dU={band[i,0]:.3f}: U_i={band[i,1]:.3f} U_f={band[i,1]+band[i,0]:.3f} CoT={band[i,2]:.3f} "
              f"(+{100*(band[i,2]/band[:,2].min()-1):.1f}%) N={band[i,3]:.2f} beats t_c={band[i,4]:.2f} s T={band[i,5]:.2f} s")

    # (c,d) predicted waveform vs measured closed-loop cycles at the run set-points
    for j, (lab, key, ym, col) in enumerate([(r'speed $U$ (m s$^{-1}$)', 'U', um, C['blue']),
                                              ('power $P$ (W)', 'P', pm, C['vermillion'])]):
        ax = fig.add_subplot(gs[1, j])
        n = 0
        for r in runs:
            for a, b in zip(r['troughs'][:-1], r['troughs'][1:]):
                m = (r['t'] >= a) & (r['t'] <= b)
                ax.plot(r['t'][m] - a, r[key][m], '-', color=col, lw=0.8, alpha=0.55, label='measured cycle' if n == 0 else None)
                n += 1
        # two model periods
        ax.plot(np.concatenate([tm, tm + mm['T']]), np.concatenate([ym, ym]), '--', color=C['ink'], lw=1.2,
                label='model, same set-points')
        ax.axvspan(0, mm['tb'], color=COL_B, alpha=0.35, lw=0)
        if key == 'U':
            ax.axhline(Ui_r, color='0.5', lw=0.6, ls='--'); ax.axhline(Uf_r, color='0.5', lw=0.6, ls=':')
            ax.text(0.02, Uf_r, r'$U_f^*$', fontsize=6, va='bottom'); ax.text(0.02, Ui_r, r'$U_i^*$', fontsize=6, va='top')
        ax.set_xlim(0, mm['T'] * 1.25)
        ax.set_xlabel('time from cycle start (s)'); ax.set_ylabel(lab)
        ax.legend(loc='upper right', fontsize=6)
        ax.set_title(f"({'cd'[j]}) gait 3 ($f={f_r}$ Hz, $U_i^*={Ui_r}$, $U_f^*={Uf_r}$): "
                     f"{n} measured cycles vs model", loc='left', fontsize=6.8)
    save(fig, 'fig_ext_design')


# ----------------------------------------------------------------------------
def fig_multicycle_full():
    rows = list(csv.DictReader(open(_os.path.join(MC, 'summary.csv'))))
    fig, axs = plt.subplots(3, 1, figsize=(7.16, 5.0), sharex=True)
    plt.subplots_adjust(left=0.08, right=0.985, bottom=0.08, top=0.95, hspace=0.12)
    cmap = plt.get_cmap('viridis')
    per_cycle = {k: [] for k in range(1, 5)}
    for i, r in enumerate(rows):
        fp = _os.path.join(MC, 'raw_data', _os.path.basename(r['raw_data_path'].replace('\\', '/')))
        t, s, P, ok, d = load(fp)
        ev = events(d)
        cb = sorted(ev['cycle_boundary'].values())
        col = cmap(i / 4)
        U = np.asarray(d['speed'], float)
        axs[0].plot(t[ok], s[ok], '-', color=col, lw=0.9, label=f'repeat {i+1}')
        axs[1].plot(t, U, '-', color=col, lw=0.9)
        axs[2].plot(t, P, '-', color=col, lw=0.7, alpha=0.9)
        # per-cycle metrics on the letter's convention (as rebuttal_tables.py and
        # make_multicycle_paper_figure.py): a cycle runs from its burst start to
        # the next cycle boundary, and closure is read on fd_speed, the signal
        # the controller switches on.
        fd = np.abs(np.nan_to_num(np.asarray(d['fd_speed'], float)))
        for k, t0 in sorted(ev['burst_start'].items()):
            if k == 0:
                continue
            nx = [x for x in cb if x > t0 + 1e-6]
            if not nx:
                continue
            w = window(t, s, P, ok, t0, nx[0])
            if w is None:
                continue
            clo = 100 * (np.interp(nx[0], t, fd) / np.interp(t0, t, fd) - 1)
            per_cycle.setdefault(k, []).append((w['Ubar'], w['cot'], clo))
        if i == 0:
            for a in cb:
                for ax in axs:
                    ax.axvline(a, color='0.5', lw=0.6, ls=':')
            for k, (a, b) in enumerate(zip(cb[:-1], cb[1:]), start=1):
                axs[1].text(0.5 * (a + b), 0.01, f'cycle {k}', ha='center', fontsize=6.2)
            bs = sorted(ev['burst_start'].values()); cs = sorted(ev['coast_start'].values())
            for a, b in zip(bs, cs):
                for ax in axs:
                    ax.axvspan(a, b, color=COL_B, alpha=0.3, lw=0)
            st = list(ev['startup_start'].values())[0]
            axs[1].text(0.5 * (st + cb[0]), 0.01, 'start-up\n(2.4 Hz)', ha='center', fontsize=5.6)
    axs[2].axhline(PCOAST, color=C['green'], lw=0.8, ls='--')
    axs[0].set_ylabel('axial position $s$ (m)'); axs[1].set_ylabel(r'speed $U$ (m s$^{-1}$)'); axs[2].set_ylabel('power $P$ (W)')
    axs[2].set_xlabel('time (s)'); axs[0].legend(loc='upper left', fontsize=6, ncol=5)
    axs[0].set_title('four consecutive cycles of the f = 0.75 Hz gait, five repeats overlaid; shaded = burst, dotted = cycle boundaries',
                     loc='left', fontsize=6.8)
    save(fig, 'fig_ext_multicycle_full')
    print('\n  multi-cycle replay, per cycle over five repeats (mean +- s.d.):')
    for k, v in sorted(per_cycle.items()):
        if not v:
            continue
        v = np.array(v)
        print(f"   cycle {k}: Ubar {v[:,0].mean():.4f}+-{v[:,0].std(ddof=1):.4f}  CoT {v[:,1].mean():.3f}+-{v[:,1].std(ddof=1):.3f}  "
              f"closure {v[:,2].mean():+.1f}%")


# ----------------------------------------------------------------------------
# one complete run per gait: the run whose first-cycle CoT is closest to the gait median
def _median_run(prefix):
    rows = []
    for fp in sorted(glob.glob(_os.path.join(CL, prefix + '_*.npz'))):
        t, s, P, ok, d = load(fp)
        tro = [float(e[0]) for e in d['events'] if e[1] == 'trough']
        w = window(t, s, P, ok, tro[0], tro[1])
        rows.append((w['cot'], _os.path.basename(fp)))
    med = float(np.median([c for c, _ in rows]))
    return min(rows, key=lambda r: abs(r[0] - med))[1]


SC_RUNS = [(str(i + 1), _median_run(p))
           for i, p in enumerate(('R140', 'R170', 'R200', 'R250', 'R285', 'R320'))]


def fig_closedloop_full():
    """One complete run per gait: the run whose first-cycle CoT is closest to the
    gait median; all five runs of every gait enter Table I of the letter."""
    fig, axs = plt.subplots(6, 2, figsize=(7.16, 8.6), sharex='col')
    plt.subplots_adjust(left=0.075, right=0.985, bottom=0.05, top=0.965, hspace=0.18, wspace=0.2)
    for i, (g, fn) in enumerate(SC_RUNS):
        d = np.load(_os.path.join(CL, fn), allow_pickle=True)
        t, U, P = np.asarray(d['t'], float), np.asarray(d['speed'], float), np.asarray(d['power'], float)
        tro = [float(e[0]) for e in d['events'] if e[1] == 'trough']
        Ui, Uf, f = float(d['coast_trigger_speed_Ui']), float(d['burst_target_speed_Uf']), float(d['freq'])
        for ax in axs[i]:
            ax.axvspan(tro[0], tro[1], color='0.85', alpha=0.7, lw=0, zorder=0)
        fd = np.abs(np.nan_to_num(np.asarray(d['fd_speed'], float)))
        axs[i, 0].plot(t, fd, '-', color='0.6', lw=0.5)      # controller signal (troughs detected on it)
        axs[i, 0].plot(t, U, '-', color=C['blue'], lw=0.9)    # Kalman-smoothed speed, lags by ~0.2 s
        axs[i, 1].plot(t, P, '-', color=C['vermillion'], lw=0.7)
        for a in tro:
            axs[i, 0].plot(a, np.interp(a, t, fd), 'v', color=C['ink'], ms=3.5)
        axs[i, 0].axhline(Ui, color='0.5', lw=0.6, ls='--'); axs[i, 0].axhline(Uf, color='0.5', lw=0.6, ls=':')
        axs[i, 1].axhline(PCOAST, color=C['green'], lw=0.6, ls='--')
        axs[i, 0].set_ylabel(r'$U$ (m s$^{-1}$)', fontsize=6.5); axs[i, 1].set_ylabel('$P$ (W)', fontsize=6.5)
        axs[i, 0].set_title(f"gait {g}: f = {f} Hz, $U_i^*$ = {Ui}, $U_f^*$ = {Uf} m/s; "
                            "shaded = the cycle of Fig. S8", loc='left', fontsize=6.4)
    axs[-1, 0].set_xlabel('time (s)'); axs[-1, 1].set_xlabel('time (s)')
    save(fig, 'fig_ext_closedloop_full')


# ----------------------------------------------------------------------------
def fig_continuous():
    # continuous holds at ~0.20 m/s (C21): accepted runs, measurement window from host events
    runs = []
    for dd in sorted(glob.glob(_os.path.join(CONT, '*/'))):
        md = json.load(open(_os.path.join(dd, 'metadata.json')))
        if not md.get('accepted', True):
            continue
        ev = {e['name']: e['t'] for e in json.load(open(_os.path.join(dd, 'host_events.json')))}
        if 'measure_start' not in ev:
            continue
        t, s, P, ok, d = load(_os.path.join(dd, 'samples.npz'))
        U = np.hypot(np.asarray(d['vx_body'], float), np.asarray(d['vy_body'], float))
        w = window(t, s, P, ok, ev['measure_start'], ev['measure_end'])
        runs.append(dict(t=t, s=s, P=P, U=U, ev=ev, w=w, md=md['parameters'], pwm=np.asarray(d['pwm_cmd'], float)))
    p = runs[0]['md']
    Cc = np.array([r['w']['cot'] for r in runs]); Uc = np.array([r['w']['Ubar'] for r in runs])
    print(f"\n  continuous hold C21: start-up {p['freq']} Hz to {p['continuous_switch_speed']} m/s, then hold at "
          f"{p['continuous_freq']} Hz; n={len(runs)} accepted; window Ubar {Uc.mean():.4f}+-{Uc.std(ddof=1):.4f}, "
          f"CoT {Cc.mean():.3f}+-{Cc.std(ddof=1):.3f}")
    # model estimate of the continuous gait at this speed: invert U_inf(f) on its rising branch
    fs = np.array(sorted(PARAMS)); Us = np.array([PARAMS[f][0] for f in fs])
    rising = fs <= 1.0
    f_model = float(np.interp(Uc.mean(), Us[rising], fs[rising]))
    cot_model = Pb(f_model) / (M * Uc.mean())
    print(f"  U_inf(f) inversion at Ubar={Uc.mean():.3f}: f={f_model:.2f} Hz, CoT=Pb/(M Ubar)={cot_model:.2f} "
          f"(the hold actually needed {p['continuous_freq']} Hz)")
    # gait 3: the first trough-to-trough cycle of each of the five runs
    g3 = closed_loop_cycles('R200')
    cyc = []
    for r in g3:
        t, s, P, ok, d = load(r['fp'])
        if len(r['troughs']) >= 2:
            w = window(t, s, P, ok, r['troughs'][0], r['troughs'][1])
            if w is not None:
                cyc.append(w)
    Ci = np.array([c['cot'] for c in cyc]); Uii = np.array([c['Ubar'] for c in cyc])
    print(f"  gait 3 runs (first cycle): n={len(cyc)}, Ubar {Uii.mean():.4f}, CoT {Ci.mean():.3f}+-{Ci.std(ddof=1) if len(Ci)>1 else 0:.3f}")

    fig = plt.figure(figsize=(7.16, 4.6))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.3, 1.3, 0.8], left=0.07, right=0.985, bottom=0.09, top=0.93,
                          hspace=0.4, wspace=0.3)
    cmap = plt.get_cmap('viridis')
    # (a) continuous hold time histories
    r0 = runs[0]
    for j, (lab, key) in enumerate([(r'speed $U$ (m s$^{-1}$)', 'U'), ('power $P$ (W)', 'P')]):
        ax = fig.add_subplot(gs[j, 0])
        for i, r in enumerate(runs):
            ax.plot(r['t'], r[key], '-', color=cmap(i / max(len(runs) - 1, 1) * 0.8), lw=0.7, alpha=0.9)
        ax.axvspan(r0['ev']['measure_start'], r0['ev']['measure_end'], color='0.8', alpha=0.6, lw=0)
        ax.axvline(r0['ev']['entry_confirmed'], color='0.4', lw=0.6, ls=':')
        if key == 'U':
            ax.text(r0['ev']['entry_confirmed'], 0.10, f" switch to\n {p['continuous_freq']} Hz hold", fontsize=5.8, va='top')
            ax.text(0.5 * (r0['ev']['measure_start'] + r0['ev']['measure_end']), 0.02, 'measured window\n(run 1)', ha='center', fontsize=5.8)
            ax.set_title(f"(a) continuous: start-up {p['freq']} Hz, hold {p['continuous_freq']} Hz, {len(runs)} runs",
                         loc='left', fontsize=6.8)
        else:
            ax.axhline(PCOAST, color=C['green'], lw=0.6, ls='--')
        ax.set_ylabel(lab)
        ax.set_xlim(0, max(r['t'][-1] for r in runs))
        if j == 1:
            ax.set_xlabel('time (s)')
    # (b) intermittent gait 3: the measured (first trough-to-trough) cycle of each
    # run, time measured from that run's opening trough
    g3c = [r for r in g3 if len(r['troughs']) >= 2]
    for j, (lab, key) in enumerate([(r'speed $U$ (m s$^{-1}$)', 'U'), ('power $P$ (W)', 'P')]):
        ax = fig.add_subplot(gs[j, 1])
        for i, r in enumerate(g3c):
            t0, t1 = r['troughs'][0], r['troughs'][1]
            m = (r['t'] >= t0) & (r['t'] <= t1)
            ax.plot(r['t'][m] - t0, r[key][m], '-', color=cmap(i / max(len(g3c) - 1, 1) * 0.8), lw=0.7, alpha=0.9)
        r = g3c[-1]
        if key == 'U':
            ax.axhline(r['Ui'], color='0.5', lw=0.6, ls='--'); ax.axhline(r['Uf'], color='0.5', lw=0.6, ls=':')
            ax.set_title(f"(b) intermittent gait 3 ($f$ = {r['f']} Hz): first cycle of {len(g3c)} runs",
                         loc='left', fontsize=6.8)
        else:
            ax.axhline(PCOAST, color=C['green'], lw=0.6, ls='--')
        ax.set_ylabel(lab); ax.set_xlim(0, max(rr['troughs'][1] - rr['troughs'][0] for rr in g3c))
        if j == 1:
            ax.set_xlabel('time from the opening trough (s)')
    # (c) CoT comparison
    ax = fig.add_subplot(gs[:, 2])
    x = [0, 1]
    ax.bar(x, [Cc.mean(), Ci.mean()], 0.6, color=['0.6', C['vermillion']],
           yerr=[Cc.std(ddof=1), Ci.std(ddof=1) if len(Ci) > 1 else 0], capsize=3, lw=0)
    ax.plot(np.zeros(len(Cc)), Cc, 'o', color=C['ink'], ms=3); ax.plot(np.ones(len(Ci)), Ci, 'o', color=C['ink'], ms=3)
    ax.set_xticks(x); ax.set_xticklabels([f'continuous\n{p["continuous_freq"]} Hz\n$\\bar U$={Uc.mean():.3f}',
                                          f'intermittent\ngait 3\n$\\bar U$={Uii.mean():.3f}'], fontsize=6.2)
    ax.set_ylabel(r'CoT (J kg$^{-1}$ m$^{-1}$)')
    ax.set_ylim(0, max(Cc.max(), Ci.max()) * 1.25)
    ax.text(0.5, max(Cc.mean(), Ci.mean()) * 1.12, f'$-{100*(1-Ci.mean()/Cc.mean()):.0f}\\%$', ha='center', fontsize=8, color=C['vermillion'])
    ax.set_title('(c) CoT, matched speed', loc='left', fontsize=6.8)
    save(fig, 'fig_ext_continuous')


if __name__ == '__main__':
    fig_trial()
    fig_reconstruction()
    fig_design()
    fig_multicycle_full()
    fig_closedloop_full()
    fig_continuous()
