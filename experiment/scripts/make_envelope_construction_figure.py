#!/usr/bin/env python
"""
How the analytic optimal envelope of Fig. 6 is built -- figure for the author's
response (Reviewer 7: "what defines the optimal envelope?" and "what causes the
reconstructed gaits to be lower CoT than the hypothetical lower bound?").

Three panels, all from the five calibrated constants only (no measured window
enters panels a-b):

  (a) ONE frequency.  Every admissible gait (U_i, U_f) at f = 2.4 Hz is a point
      in the (mean speed, CoT) plane; the set has a lower edge, which is the
      per-frequency curve CoT_f(U): the cheapest gait at that frequency and that
      mean speed.  Its minimum is the cheapest gait of that frequency at all.
  (b) ALL frequencies.  The twelve per-frequency curves CoT_f(U) (same amplitude,
      one curve per commanded frequency), each with its own minimum marked.  The
      optimal envelope is their LOWER ENVELOPE: at every speed, the smallest CoT
      any admissible gait attains, with the tangent frequency changing along it.
  (c) Why measured windows can fall below it.  The envelope in (b) is the optimum
      for the MEDIAN calibration constants.  A trial whose burst power is below
      the median law Pbar_b(f) has its whole family of curves shifted down.
      Propagating the interquartile spread of the measured per-window burst
      power (0.844-1.040 x Pbar_b) gives the shaded band; the 498 measured
      windows are overlaid with the 40 that fall below the median curve marked.

Also prints the table behind panel (b): per-frequency minimum CoT, the speed at
which it occurs, and the speed interval over which each frequency is tangent to
the envelope.

Outputs experiment/outputs/fig_envelope_construction.{png,pdf}
"""
import os as _os
import sys
import warnings

import numpy as np

warnings.filterwarnings('ignore')
_ROOT = _os.environ.get('FISH_ROOT') or _os.path.dirname(_os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__))))
HERE = _os.path.dirname(_os.path.abspath(__file__))
sys.path.insert(0, HERE)

from optimize_cot import (PCOAST, load_freq_params, cot, umean,      # noqa: E402
                          solve_Ui, optimal_frontier)
import figstyle                                                     # noqa: E402
import matplotlib.pyplot as plt                                     # noqa: E402
from matplotlib.lines import Line2D                                 # noqa: E402

figstyle.apply_style(base=7.0)
C = figstyle.PALETTE
OUT = _os.path.join(_ROOT, 'experiment/outputs')
WIN = _os.path.join(OUT, 'windows_trial0_integerbeat.npz')
BAND = _os.path.join(OUT, 'cot_frontier_band.npz')

PARAMS = load_freq_params()                 # (f, U_inf, tau) medians, 12 freqs
F_SHOW = 2.4                                # panel (a): the frequency the envelope selects
UBARS = np.linspace(0.06, 0.44, 77)         # speed grid for the curves (0.005 step)
YMAX = 18.0


def per_freq_curve(f, Uinf, tau, Ubars, pb_scale=1.0):
    """CoT_f(U): cheapest gait at frequency f for each mean speed."""
    rows = optimal_frontier(Ubars, PCOAST, params=[(f, Uinf, tau)], pb_scale=pb_scale)
    return np.array([[r[0], r[1]] for r in rows]) if rows else np.empty((0, 2))


def all_gaits(f, Uinf, tau, n=60):
    """Every admissible (U_i, U_f) at frequency f -> (mean speed, CoT, duty)."""
    pts = []
    for Uf in np.linspace(0.02, Uinf * 0.995, n):
        for Ui in np.linspace(0.01, Uf * 0.98, n):
            if Ui <= 0 or Ui >= Uf:
                continue
            c, duty, um = cot(Ui, Uf, Uinf, tau, f, PCOAST)
            if np.isfinite(c) and 0.05 <= um <= 0.46 and c <= YMAX:
                pts.append((um, c, duty))
    return np.array(pts)


def main():
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.35))
    plt.subplots_adjust(left=0.065, right=0.99, bottom=0.19, top=0.91, wspace=0.28)

    # ---------------- (a) one frequency, every admissible gait ------------------
    ax = axs[0]
    f0, U0, t0 = [p for p in PARAMS if abs(p[0] - F_SHOW) < 1e-9][0]
    G = all_gaits(f0, U0, t0)
    sc = ax.scatter(G[:, 0], G[:, 1], c=G[:, 2], cmap='cividis', s=2.5, lw=0,
                    alpha=0.55, vmin=0, vmax=1, rasterized=True, zorder=1)
    cb = fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.05)
    cb.set_label('duty cycle $d$', fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    cv = per_freq_curve(f0, U0, t0, UBARS)
    ax.plot(cv[:, 0], cv[:, 1], '-', color=C['blue'], lw=1.8, zorder=3,
            label=rf'$\mathrm{{CoT}}_f(\bar U)$, $f={f0}$ Hz')
    k = np.argmin(cv[:, 1])
    ax.plot(cv[k, 0], cv[k, 1], 'D', mfc='white', mec=C['blue'], mew=1.2, ms=5,
            zorder=4, label='minimum of this frequency')
    ax.set_xlim(0, 0.46); ax.set_ylim(0, YMAX)
    ax.set_xlabel(r'Mean speed $\bar U$ (m s$^{-1}$)')
    ax.set_ylabel(r'CoT (J kg$^{-1}$ m$^{-1}$)')
    ax.legend(loc='lower left', fontsize=6)
    ax.set_title(rf'(a) $f={f0}$ Hz: every admissible $(U_i,U_f)$',
                 loc='left', fontsize=6.8)

    # ---------------- (b) all frequencies -> lower envelope ---------------------
    ax = axs[1]
    cmap = plt.get_cmap('viridis')
    fmin, fmax = PARAMS[0][0], PARAMS[-1][0]
    curves = {}
    for f, U, t in PARAMS:
        cv = per_freq_curve(f, U, t, UBARS)
        if len(cv) == 0:
            continue
        curves[f] = cv
        col = cmap((f - fmin) / (fmax - fmin))
        ax.plot(cv[:, 0], cv[:, 1], '-', color=col, lw=0.9, alpha=0.9, zorder=2)
        k = np.argmin(cv[:, 1])
        ax.plot(cv[k, 0], cv[k, 1], 'D', mfc='white', mec=col, mew=1.0, ms=3.6, zorder=4)
    env = np.array([[r[0], r[1], r[2]] for r in optimal_frontier(UBARS, PCOAST)])
    ax.plot(env[:, 0], env[:, 1], '-', color=C['vermillion'], lw=2.4, alpha=0.85,
            zorder=3, label='lower envelope = optimal envelope (Fig. 6)')
    # tangent-frequency segments along the envelope
    segs = []
    for u, c_, f in env:
        if segs and segs[-1][0] == f:
            segs[-1][2] = u
        else:
            segs.append([f, u, u])
    for f, ua, ub in segs:
        if ub - ua < 0.02:
            continue
        um = 0.5 * (ua + ub)
        cm = np.interp(um, env[:, 0], env[:, 1])
        ax.annotate(f'{f:g} Hz', (um, cm), xytext=(0, -9), textcoords='offset points',
                    ha='center', va='top', fontsize=6, color=C['vermillion'])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(fmin, fmax))
    cb = fig.colorbar(sm, ax=ax, pad=0.02, fraction=0.05)
    cb.set_label('tail-beat frequency $f$ (Hz)', fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    ax.set_xlim(0, 0.46); ax.set_ylim(0, YMAX)
    ax.set_xlabel(r'Mean speed $\bar U$ (m s$^{-1}$)')
    h = [Line2D([], [], color='0.4', lw=0.9, label=r'$\mathrm{CoT}_f(\bar U)$, one per $f$'),
         Line2D([], [], ls='none', marker='D', mfc='white', mec='0.4', ms=3.6,
                label='minimum of each frequency'),
         Line2D([], [], color=C['vermillion'], lw=2.4, label='lower envelope (Fig. 6)')]
    ax.legend(handles=h, loc='lower left', fontsize=6)
    ax.set_title('(b) all twelve frequencies, same amplitude', loc='left', fontsize=6.8)

    # ---------------- (c) median parameters vs. trial spread --------------------
    ax = axs[2]
    w = np.load(WIN, allow_pickle=True)
    v, ct = w['v_mean'], w['cot']
    bd = np.load(BAND)
    ax.fill_between(bd['Ubar'], bd['lo'], bd['hi'], color=C['vermillion'], alpha=0.18,
                    lw=0, zorder=1,
                    label=rf'burst-power IQR band ({bd["q_lo"]:.2f}–{bd["q_hi"]:.2f}$\times\bar P_b$)')
    ax.plot(env[:, 0], env[:, 1], '-', color=C['vermillion'], lw=2.0, zorder=3,
            label='envelope, median calibration')
    med_at = np.interp(v, env[:, 0], env[:, 1])
    lo_at = np.interp(v, bd['Ubar'], bd['lo'])
    below = ct < med_at
    inband = below & (ct >= lo_at)
    ax.scatter(v[~below], ct[~below], s=5, color=C['cloud'], lw=0, alpha=0.9, zorder=2,
               label=f'reconstructed windows ($n={len(v)}$)')
    ax.scatter(v[inband], ct[inband], s=9, color=C['orange'], lw=0, zorder=4,
               label=f'below median, inside band ({inband.sum()})')
    ax.scatter(v[below & ~inband], ct[below & ~inband], s=9, color=C['ink'], lw=0,
               zorder=4, label=f'below median, outside band ({(below & ~inband).sum()})')
    ax.set_xlim(0, 0.46); ax.set_ylim(0, YMAX)
    ax.set_xlabel(r'Mean speed $\bar U$ (m s$^{-1}$)')
    ax.legend(loc='upper right', fontsize=5.8)
    ax.set_title('(c) median calibration vs. trial-to-trial spread', loc='left', fontsize=6.8)

    for ext in ('png', 'pdf'):
        fig.savefig(_os.path.join(OUT, f'fig_envelope_construction.{ext}'),
                    dpi=400 if ext == 'png' else None)
    print('wrote fig_envelope_construction.{png,pdf}')

    # ---------------- table behind panel (b) -----------------------------------
    print('\nper-frequency minimum (median calibration):')
    print(f"{'f (Hz)':>7}{'U_inf':>7}{'min CoT':>9}{'at Ubar':>9}{'duty':>7}"
          f"{'tangent to envelope over Ubar':>32}")
    for f, U, t in PARAMS:
        if f not in curves:
            print(f'{f:7.2f}{U:7.3f}   (no admissible gait in 0.06-0.44)')
            continue
        cv = curves[f]
        k = np.argmin(cv[:, 1])
        seg = [s for s in segs if s[0] == f]
        tan = ', '.join(f'{a:.3f}–{b:.3f}' for _, a, b in seg) if seg else '—'
        rows = optimal_frontier([cv[k, 0]], PCOAST, params=[(f, U, t)])
        duty = rows[0][6] if rows else np.nan
        print(f'{f:7.2f}{U:7.3f}{cv[k,1]:9.3f}{cv[k,0]:9.3f}{duty:7.3f}{tan:>32}')
    print(f'\nwindows below median envelope: {below.sum()} of {len(v)} '
          f'({100*below.mean():.1f}%); inside the IQR band: {inband.sum()}')


if __name__ == '__main__':
    main()
