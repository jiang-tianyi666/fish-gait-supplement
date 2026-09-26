#!/usr/bin/env python
"""
Three figures (scienceplots IEEE style):

  fig_pburst_freq : burst average power vs freq  (main fish, amp 0.46)
                    P_mean from burst_only fit_parameters.csv; linear fit.
  fig_pcoast_freq : steady coast/idle power vs freq (main fish, phase_a_grid)
                    per-trial median of coast P after a 1.0 s settle; ~const.
  fig_cd_re       : drag coefficient vs Reynolds number, 4 comparison fish
                    C_D = 2 m /(rho A U_inf tau),  Re = U_inf L / nu.
"""
import os
import os as _os
_ROOT = _os.environ.get('FISH_ROOT') or _os.path.dirname(_os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__))))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import scienceplots          # noqa: F401
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unified_metrics import load as um_load, window as um_window

plt.style.use(['science', 'ieee'])
plt.rcParams['savefig.bbox'] = 'standard'   # keep fixed canvas size (override scienceplots 'tight')
plt.rcParams['text.latex.preamble'] = r'\usepackage{amsmath}\usepackage{newtxtext,newtxmath}'  # Times math: robust minus glyph survives IEEE PDF conversion
# ---------------------------------------------------------------------------
# R9 / AE (figure readability).  Panels are generated at the scienceplots default
# 3.3 in but placed at 0.49\columnwidth (=1.71 in), a 0.52 scale that renders an
# 8 pt label at ~4 pt.  Generate at the display width instead, so every label
# reaches the page at its true size.
PANEL_W = 1.71          # inches, = 0.49 * IEEE column width
plt.rcParams.update({
    'figure.figsize': (PANEL_W, PANEL_W * 0.76),
    'font.size': 7.0, 'axes.labelsize': 7.0, 'axes.titlesize': 7.0,
    'xtick.labelsize': 6.2, 'ytick.labelsize': 6.2, 'legend.fontsize': 5.6,
    'axes.linewidth': 0.5, 'lines.linewidth': 0.9, 'lines.markersize': 2.6,
    'xtick.major.size': 2.0, 'ytick.major.size': 2.0,
    'xtick.minor.size': 1.2, 'ytick.minor.size': 1.2,
    'xtick.major.width': 0.45, 'ytick.major.width': 0.45,
    'legend.handlelength': 1.1, 'legend.handletextpad': 0.4,
    'legend.borderpad': 0.25, 'legend.labelspacing': 0.25,
})

ROOT = _ROOT
CSV  = os.path.join(ROOT, 'experiment/burst_only/data/results/fit_parameters.csv')
GRID = os.path.join(ROOT, 'experiment/burst_coast/phase_a_grid_20260420/raw_data')
TIAN = os.path.join(ROOT, 'tau_re_data/tau_data.npz')
OUT  = os.path.join(ROOT, 'experiment/outputs')
WIN  = os.path.join(OUT, 'windows_trial0_integerbeat.npz')
FRONT = os.path.join(OUT, 'cot_frontier_trial0.npz')
# Measured real-robot validation runs: SIX closed-loop gaits, five independent
# runs each (re-run 2026-09-26, one session, interleaved; accepted on acquisition
# quality only).  Each run contributes its FIRST trough-to-trough cycle (the second
# is cut by the end of the tank).  Speed closure is measured on fd_speed, the signal
# the controller detects troughs on, as in the other closed-loop campaigns; the
# +-5% closure criterion is a sensitivity cut, not an exclusion rule.
MEAS_DIR = 'experiment/raw_data_closed_loop'
MEAS_GAITS = [('1', 2.7, 'R140'), ('2', 2.7, 'R170'), ('3', 2.7, 'R200'),
              ('4', 2.4, 'R250'), ('5', 2.4, 'R285'), ('6', 2.4, 'R320')]
CLOSURE_TOL = 5.0                 # percent, as in Sec. III-D


def _Ui(d):
    for k in ('coast_trigger_speed_Ui', 'burst_trigger_speed', 'startup_to_Ui'):
        if k in d.files:
            return float(d[k])
    return np.nan


def _troughs(d):
    """Two trough times: 'trough' events if present, else downward U_i crossings."""
    ev = [float(e[0]) for e in d['events'] if e[1] == 'trough']
    if len(ev) >= 2:
        return ev[0], ev[1]
    t, spd, Ui = d['t'], d['speed'], _Ui(d)
    cr, armed = [], True
    for i in range(1, len(spd)):
        if armed and spd[i - 1] > Ui and spd[i] <= Ui:
            cr.append(t[i]); armed = False
        if not armed and spd[i] > Ui + 0.012:
            armed = True
    return (cr[0], cr[1]) if len(cr) >= 2 else (None, None)


def gait_cycles(prefix):
    """The first trough-to-trough cycle of every run of one gait.

    Returns a list of dicts on the unified convention of unified_metrics.py
    (the same one rebuttal_tables.py uses): distance is the net travel along
    the run's principal axis from position_world, energy the integral of the
    raw power channel; U_i and U_f are the cycle's minimum and maximum speed."""
    out = []
    d0 = os.path.join(ROOT, MEAS_DIR)
    for fn in sorted(f for f in os.listdir(d0) if f.startswith(prefix)
                     and f.endswith('.npz')):
        t, s, P, ok, d = um_load(os.path.join(d0, fn))
        v = np.asarray(d['speed'], float)
        fd = np.abs(np.nan_to_num(np.asarray(d['fd_speed'], float)))
        tro = [float(e[0]) for e in d['events'] if e[1] == 'trough']
        if len(tro) < 2:
            continue
        t1, t2 = tro[0], tro[1]
        w = um_window(t, s, P, ok, t1, t2)
        if w is None:
            continue
        m = (t >= t1) & (t <= t2)
        out.append(dict(run=fn, Ui=float(np.nanmin(v[m])), Uf=float(np.nanmax(v[m])),
                        Ubar=w['Ubar'], cot=w['cot'],
                        clo=100 * (np.interp(t2, t, fd) / np.interp(t1, t, fd) - 1)))
    return out


def measured_points(converged_only=False):
    """All measured cycles as (Ubar, CoT), plus the per-gait means."""
    every, means = [], []
    for _, _, pref in MEAS_GAITS:
        cs = gait_cycles(pref)
        keep = [c for c in cs if abs(c['clo']) <= CLOSURE_TOL] if converged_only else cs
        if not keep:
            continue
        every += [(c['Ubar'], c['cot']) for c in keep]
        means.append((float(np.mean([c['Ubar'] for c in keep])),
                      float(np.mean([c['cot'] for c in keep]))))
    return np.array(every), np.array(means)

RHO, NU, SETTLE = 1000.0, 1e-6, 1.0
RE_C = 1.5e5                      # tentative critical Reynolds number

PB_COLOR = '#0072B2'             # blue   (P_burst)
PC_COLOR = '#009E73'             # green  (P_coast)
FIT_COLOR = '#333333'            # dark grey for fit lines/annotations
ENV_IDLE = '#D55E00'             # vermillion (envelope with P_idle)
ENV_NOID = '#0072B2'             # blue       (idealized P_idle=0)


def save(fig, stem):
    fig.subplots_adjust(left=0.205, right=0.965, top=0.945, bottom=0.255)
    fig.savefig(os.path.join(OUT, stem + '.pdf'))
    fig.savefig(os.path.join(OUT, stem + '.png'), dpi=600)
    plt.close(fig)
    print('wrote', stem + '.{pdf,png}')


def fig_pburst():
    df = pd.read_csv(CSV)
    g = df[df['trial_id'] == 0].dropna(subset=['freq', 'P_mean'])   # main fish, amp 0.46
    f, P = g['freq'].to_numpy(float), g['P_mean'].to_numpy(float)
    m, b = np.polyfit(f, P, 1)
    xx = np.linspace(0, f.max() * 1.05, 100)

    fig, ax = plt.subplots()  # scienceplots default 3.3x2.5, matches fig:char panels
    ax.plot(f, P, 'o', ms=3.5, mfc='none', mec=PB_COLOR, mew=0.8, ls='none',
            label='trials')
    ax.plot(xx, m * xx + b, '-', color=FIT_COLOR, lw=1.2,
            label=rf'$\bar P_b = {b:.3f} + {m:.3f}\,f$')
    ax.set_xlabel(r'Tail-beat frequency $f$ (Hz)')
    ax.set_ylabel(r'$\bar P_b$ (W)')
    ax.legend(loc='upper left')
    save(fig, 'fig_pburst_freq')


def fig_pcoast():
    rows = []
    for fn in sorted(os.listdir(GRID)):
        if not fn.endswith('.npz'):
            continue
        d = np.load(os.path.join(GRID, fn), allow_pickle=True)
        if str(d['final_status']) != 'success':
            continue
        t, P = d['t'], d['P']
        be, te = float(d['burst_end_timestamp']), float(d['trial_end'])
        m = (t >= be) & (t <= te)
        if m.sum() < 15:
            continue
        tc, pc = t[m] - be, P[m]
        s = pc[tc >= SETTLE]
        if len(s) > 3:
            rows.append((float(d['freq']), np.median(s)))
    rows = np.array(rows)
    f, P = rows[:, 0], rows[:, 1]
    med = np.median(P)

    fig, ax = plt.subplots()  # scienceplots default 3.3x2.5, matches fig:char panels
    ax.plot(f, P, 'o', ms=3.5, mfc='none', mec=PC_COLOR, mew=0.8, ls='none',
            label='trials')
    ax.axhline(med, color=FIT_COLOR, lw=1.2, label=rf'median $= {med:.3f}$ W')
    ax.set_xlabel(r'Tail-beat frequency $f$ (Hz)')
    ax.set_ylabel(r'$P_{\mathrm{coast}}$ (W)')
    ax.set_ylim(0, max(1.0, P.max() * 1.1))
    ax.legend(loc='upper right')
    save(fig, 'fig_pcoast_freq')


def fig_cdre():
    # (npz prefix, L, mass m, wetted area A, marker, label)  -- 4 fish, drop 2G
    PLAT = {0.38: (0.78958, 0.0644992), 0.41: (0.95716, 0.0690513)}
    SETS = [
        ('fitparameters',   0.38, 'o', 'cable, micro-servo'),
        ('fitparameters1',  0.38, 's', 'cable, Yipin-servo'),
        ('fitparameters0',  0.41, '^', '3-joint direct-drive'),
        ('fitparameters1G', 0.41, 'D', '4-joint direct-drive'),
    ]
    d = np.load(TIAN)
    fig, ax = plt.subplots()  # scienceplots default 3.3x2.5, matches fig:char panels
    allRe, allCd = [], []
    for pre, L, mk, lab in SETS:
        m, A = PLAT[L]
        U, tau = d[pre + '__B_Uinf'], d[pre + '__B_tao']
        Re = U * L / NU
        Cd = 2.0 * m / (RHO * A * U * tau)
        ax.plot(Re, Cd, mk, ms=4.0, mfc='none', mew=0.8, ls='none',
                alpha=0.7, label=lab)
        allRe.append(Re); allCd.append(Cd)
    allRe = np.concatenate(allRe); allCd = np.concatenate(allCd)

    # two-segment power-law fit, split at Re_c (slope steepening)
    for i, mlo in enumerate((allRe < RE_C, allRe >= RE_C)):
        p = np.polyfit(np.log10(allRe[mlo]), np.log10(allCd[mlo]), 1)
        xx = np.array([allRe[mlo].min(), allRe[mlo].max()])
        ax.plot(xx, 10 ** p[1] * xx ** p[0], '-', color=FIT_COLOR, lw=1.5, zorder=5)
        # slope labels in the two empty corners (bottom-left for the low-Re
        # segment, top-right for the high-Re one), off the cloud (AE)
        ax.text(*((0.03, 0.04) if i == 0 else (0.97, 0.95)),
                rf'$\propto Re^{{{p[0]:.1f}}}$', transform=ax.transAxes,
                fontsize=6.5, ha='left' if i == 0 else 'right',
                va='bottom' if i == 0 else 'top', color=FIT_COLOR)

    ax.set_xscale('log'); ax.set_yscale('log')

    # critical-Re band + line; the value is given in the caption -- at this
    # panel size a text label ran off the frame or sat on the data
    ax.axvspan(RE_C * 0.85, RE_C * 1.15, color='0.8', alpha=0.4, lw=0)
    ax.axvline(RE_C, color=FIT_COLOR, lw=0.7, ls=':')

    ax.set_xlabel(r'Reynolds number $Re = U_\infty L/\nu$')
    ax.set_ylabel(r'$C_D$')
    # no key: symbols are those of Fig. 3 (fig_char_legend); a four-entry legend
    # at this panel size covered the data (AE)
    save(fig, 'fig_cd_re')

    for lab, mlo in [('Re<Re_c ', allRe < RE_C), ('Re>=Re_c', allRe >= RE_C)]:
        p = np.polyfit(np.log10(allRe[mlo]), np.log10(allCd[mlo]), 1)
        print(f'  {lab}: C_D ~ Re^{p[0]:+.2f}  (n={mlo.sum()})')


def fig_envelope():
    """Analytic optimal envelope vs the 498 reconstructed windows.

    Same default canvas (3.3x2.5) and scienceplots style as the other panels;
    the only difference is a slim frequency colorbar, kept inside the fixed
    canvas so the plotting box height matches panels (a)-(c) at the same width.
    """
    # Fig. 6 is placed at 0.85\columnwidth, not 0.49 -- generate at ITS display
    # width so its labels also reach the page at true size.
    ENV_W = 2.97        # inches = 0.85 * IEEE column width
    with plt.rc_context({'figure.figsize': (ENV_W, ENV_W * 0.74),
                         'font.size': 7.4, 'axes.labelsize': 7.4,
                         'xtick.labelsize': 6.6, 'ytick.labelsize': 6.6,
                         'legend.fontsize': 6.0}):
        _fig_envelope_body()


def _fig_envelope_body():
    w = np.load(WIN)
    v, cot, freq = w['v_mean'], w['cot'], w['freq']
    fr = np.load(FRONT)
    Ub_i, CoT_i = fr['idle'][:, 0], fr['idle'][:, 1]
    Ub_n, CoT_n = fr['noidle'][:, 0], fr['noidle'][:, 1]

    fig, ax = plt.subplots()  # scienceplots default 3.3x2.5, matches fig:char panels
    # inter-trial band: interquartile spread of the calibration inputs, dominated
    # by the trial-to-trial burst power (see optimize_cot.optimal_frontier pb_scale)
    bp = os.path.join(OUT, 'cot_frontier_band.npz')
    if os.path.exists(bp):
        bd = np.load(bp)
        ax.fill_between(bd['Ubar'], bd['lo'], bd['hi'], color=ENV_IDLE, alpha=0.18,
                        lw=0, zorder=1)
    sc = ax.scatter(v, cot, c=freq, cmap='viridis', s=8, alpha=0.85,
                    linewidths=0.15, edgecolors='white', vmin=0.5, vmax=4.0,
                    zorder=2, rasterized=True)
    ax.plot(Ub_n, CoT_n, color=ENV_NOID, lw=1.2, ls=(0, (5, 2)), zorder=4)
    ax.plot(Ub_i, CoT_i, color=ENV_IDLE, lw=1.8, zorder=5)

    # every measured trough-to-trough cycle of the six closed-loop gaits, with
    # the per-gait mean drawn on top
    mp, mm = measured_points()
    ax.scatter(mp[:, 0], mp[:, 1], s=26, marker='*', c='#f08a7a',
               edgecolors='#cc2222', linewidths=0.35, zorder=6)
    ax.scatter(mm[:, 0], mm[:, 1], s=52, marker='*', c='#cc2222',
               edgecolors='k', linewidths=0.5, zorder=7)

    ax.set_xlabel(r'Mean speed $\bar U$ (m s$^{-1}$)')
    ax.set_ylabel(r'Cost of transport (J kg$^{-1}$ m$^{-1}$)')
    ax.set_xlim(0, 0.34)
    ax.set_ylim(0, 18)

    proxy = Line2D([], [], marker='o', ls='none', mfc='0.6', mec='white',
                   mew=0.2, ms=3.5, label='Reconstructed gaits (n=498)')
    h_idle = Line2D([], [], color=ENV_IDLE, lw=1.8,
                    label=r'Optimal, with $P_{\mathrm{idle}}$')
    h_noid = Line2D([], [], color=ENV_NOID, lw=1.2, ls=(0, (5, 2)),
                    label=r'Optimal, $P_{\mathrm{idle}}=0$')
    h_cyc = Line2D([], [], marker='*', ls='none', mfc='#f08a7a', mec='#cc2222',
                   mew=0.35, ms=5.5, label='Measured runs (n=30)')
    h_meas = Line2D([], [], marker='*', ls='none', mfc='#cc2222', mec='k',
                    mew=0.5, ms=7, label='Per-gait mean (6 gaits)')
    from matplotlib.patches import Patch
    h_band = Patch(facecolor=ENV_IDLE, alpha=0.18,
                   label='Inter-trial IQR band')
    ax.legend(handles=[proxy, h_idle, h_band, h_noid, h_cyc, h_meas], loc='upper right',
              fontsize=5.6)

    # fixed geometry: same box top/bottom as save(); narrower right for colorbar
    fig.subplots_adjust(left=0.155, right=0.80, top=0.95, bottom=0.16)
    cax = fig.add_axes([0.835, 0.16, 0.03, 0.79])
    cb = fig.colorbar(sc, cax=cax)
    cb.set_label('Tail-beat freq. (Hz)', labelpad=2)

    fig.savefig(os.path.join(OUT, 'fig_envelope.pdf'))
    fig.savefig(os.path.join(OUT, 'fig_envelope.png'), dpi=600)
    plt.close(fig)
    print('wrote fig_envelope.{pdf,png}')


def fig_duty():
    """Analytic optimal duty cycle d* vs mean speed (prediction P2).

    Same default canvas and scienceplots style as the other Fig. 5 panels.
    Data: cot_frontier_trial0.npz idle cols [Ubar,CoT,f,U_i,U_f,Uinf,duty].
    """
    fr = np.load(FRONT)
    Ub, duty = fr['idle'][:, 0], fr['idle'][:, 6]
    order = np.argsort(Ub)
    Ub, duty = Ub[order], duty[order]

    fig, ax = plt.subplots()  # scienceplots default 3.3x2.5, matches panels (a)-(c)
    ax.plot(Ub, duty, '-', color=PC_COLOR, lw=1.4, zorder=2)
    ax.plot(Ub, duty, 'D', mfc=PC_COLOR, mec='0.2', mew=0.4, ms=3.5, ls='none',
            zorder=3)
    ax.set_xlabel(r'Mean speed $\bar U$ (m s$^{-1}$)')
    ax.set_ylabel(r'Optimal duty cycle $d^{*}$')
    ax.set_xlim(0, 0.46)
    ax.set_ylim(0, 0.6)
    save(fig, 'fig_duty')


def main():
    fig_pburst()
    fig_pcoast()
    fig_cdre()
    fig_envelope()
    fig_duty()


if __name__ == '__main__':
    main()
