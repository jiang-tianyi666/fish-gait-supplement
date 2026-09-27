#!/usr/bin/env python
"""
Quantifying "CoT is governed by actuator efficiency" (Reviewer 9, point 2) --
figure and table for the author's response.

Two independent quantifications, both from the calibrated model of Sec. III
(and one from the raw records):

  1. Elasticity of the optimal envelope to each calibrated input.  With every
     other input held at its calibrated value, one input is scaled by (1 + eps)
     and the envelope re-optimised; the elasticity is
         e_X = d ln CoT* / d ln X   at fixed mean speed.
     The two electrical inputs (burst power Pbar_b, idle power P_idle) are what
     "actuator efficiency" means here: less electrical power for the same
     kinematics.  Because the cycle energy is linear in the two powers and the
     kinematics do not depend on them, CoT* is homogeneous of degree one in
     (Pbar_b, P_idle): e_Pb + e_Pidle = 1 exactly, so a 10% change in actuator
     efficiency moves CoT by 10% at every speed.  The hydrodynamic inputs
     (C_dc, U_inf, tau) enter only through the kinematics and their elasticities
     are what the figure compares against.

  2. Energy accounting.  The hydrodynamic work actually delivered per unit
     distance -- the drag work, (1/2) rho C_D A U^2 -- against the electrical
     energy per unit distance, m CoT.  Their ratio is the overall efficiency
     from battery to water.  It is a few percent at most, which is the direct
     statement that the cost is set by the actuator chain, not by the water.

  3. Measured cross-check (from the 498 windows): the per-window burst power
     scatters about the fitted law with IQR 0.844-1.040 x Pbar_b, and that
     scatter correlates with the window's position relative to the envelope.

Outputs experiment/outputs/fig_cot_sensitivity.{png,pdf} and prints the table.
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

import optimize_cot as oc                                           # noqa: E402
from optimize_cot import (PCOAST, M, RHO, A_WET, CDC, Pb,           # noqa: E402
                          load_freq_params, optimal_frontier, burst_tD, coast_tD)
import figstyle                                                     # noqa: E402
import matplotlib.pyplot as plt                                     # noqa: E402

figstyle.apply_style(base=7.0)
C = figstyle.PALETTE
OUT = _os.path.join(_ROOT, 'experiment/outputs')
WIN = _os.path.join(OUT, 'windows_trial0_integerbeat.npz')

PARAMS = load_freq_params()
UBARS = np.linspace(0.08, 0.42, 18)
EPS = 0.10                                   # +10% perturbation


def envelope(pcoast=PCOAST, pb_scale=1.0, params=PARAMS, kc_scale=1.0):
    """Envelope CoT on UBARS with one input perturbed; restores KC afterwards."""
    kc0 = oc.KC
    oc.KC = kc0 * kc_scale                   # KC = 2m/(rho C_dc A): C_dc x s -> KC / s
    try:
        rows = optimal_frontier(UBARS, pcoast, params=params, pb_scale=pb_scale)
    finally:
        oc.KC = kc0
    return np.array([[r[0], r[1], r[2], r[3], r[4], r[5], r[6]] for r in rows])


def elasticity(base, pert):
    """d ln CoT / d ln X for a +EPS change, on the common speed grid."""
    u = base[:, 0]
    c1 = np.interp(u, pert[:, 0], pert[:, 1])
    return np.log(c1 / base[:, 1]) / np.log(1 + EPS)


def main():
    base = envelope()
    cases = {
        r'burst power $\bar P_b$':  envelope(pb_scale=1 + EPS),
        r'idle power $P_{idle}$':   envelope(pcoast=PCOAST * (1 + EPS)),
        r'coast drag $C_{d,c}$':    envelope(kc_scale=1 / (1 + EPS)),
        r'terminal speed $U_\infty(f)$':
            envelope(params=[(f, U * (1 + EPS), t) for f, U, t in PARAMS]),
        r'time constant $\tau(f)$':
            envelope(params=[(f, U, t * (1 + EPS)) for f, U, t in PARAMS]),
    }
    el = {k: elasticity(base, v) for k, v in cases.items()}

    # energy share of the burst along the envelope (the rest is idle energy)
    share_b = []
    for u, c, f, Ui, Uf, Uinf, duty in base:
        tau = [t for ff, _, t in PARAMS if ff == f][0]
        tb, Db = burst_tD(Ui, Uf, Uinf, tau)
        tc, Dc = coast_tD(Ui, Uf)
        Eb, Ec = Pb(f) * tb, PCOAST * tc
        share_b.append(Eb / (Eb + Ec))
    share_b = np.array(share_b)

    # hydrodynamic CoT: drag work per metre at the mean speed, per kg
    cot_hydro_coast = 0.5 * RHO * CDC * A_WET * base[:, 0] ** 2 / M
    # burst-phase effective C_D from Fig. 5c is 2-5 x C_dc at these Re; take 4x as
    # an upper estimate of the thrust-on drag
    cot_hydro_burst = 4.0 * cot_hydro_coast

    # ---------------- figure -------------------------------------------------
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.3))
    plt.subplots_adjust(left=0.08, right=0.99, bottom=0.19, top=0.90, wspace=0.28)
    cols = {r'burst power $\bar P_b$': C['vermillion'], r'idle power $P_{idle}$': C['orange'],
            r'coast drag $C_{d,c}$': C['blue'], r'terminal speed $U_\infty(f)$': C['green'],
            r'time constant $\tau(f)$': C['purple']}
    ax = axs[0]
    for k, e in el.items():
        ls = '-' if 'power' in k else '--'
        lab = k
        if 'tau' in k:      # identical to the C_dc curve: scaling tau and 1/C_dc
            ls, lab = ':', k + r' (coincides with $C_{d,c}$)'   # together leaves CoT unchanged
        ax.plot(base[:, 0], e, ls, color=cols[k], lw=1.4 if ls != '--' else 2.4,
                alpha=1.0 if ls != '--' or 'coast' not in k else 0.55, label=lab)
    ax.plot(base[:, 0], el[r'burst power $\bar P_b$'] + el[r'idle power $P_{idle}$'],
            ':', color=C['ink'], lw=1.0, label=r'$e_{\bar P_b}+e_{P_{idle}}$ (electrical total)')
    ax.axhline(0, color='0.6', lw=0.6)
    ax.set_xlim(0.05, 0.45); ax.set_ylim(-0.8, 1.7)
    ax.set_xlabel(r'Mean speed $\bar U$ (m s$^{-1}$)')
    ax.set_ylabel(r'elasticity  $\partial\ln\mathrm{CoT}^*/\partial\ln X$')
    ax.legend(loc='upper left', fontsize=5.6, ncol=2, columnspacing=1.0)
    ax.set_title('(a) sensitivity of the optimal envelope to each calibrated input',
                 loc='left', fontsize=6.8)

    ax = axs[1]
    ax.plot(base[:, 0], base[:, 1], '-', color=C['vermillion'], lw=1.8,
            label=r'electrical CoT$^*$ (envelope)')
    ax.fill_between(base[:, 0], cot_hydro_coast, cot_hydro_burst, color=C['blue'],
                    alpha=0.25, lw=0, label=r'hydrodynamic CoT, $C_D$ = 1–4 $\times C_{d,c}$')
    ax.plot(base[:, 0], cot_hydro_coast, '-', color=C['blue'], lw=1.0)
    ax.set_yscale('log')
    ax.set_xlim(0.05, 0.45); ax.set_ylim(1e-3, 30)
    ax.set_xlabel(r'Mean speed $\bar U$ (m s$^{-1}$)')
    ax.set_ylabel(r'CoT (J kg$^{-1}$ m$^{-1}$)')
    ax.legend(loc='lower right', fontsize=5.8)
    ax.set_title('(b) energy per metre: delivered to the water vs. drawn from the battery',
                 loc='left', fontsize=6.8)
    # annotate the ratio at two speeds
    for u0 in (0.10, 0.40):   # the two speeds quoted in Extended Material Sec. S11
        c0 = np.interp(u0, base[:, 0], base[:, 1])
        h0 = 0.5 * RHO * CDC * A_WET * u0 ** 2 / M
        lo, hi = 100 * h0 / c0, 400 * h0 / c0
        fmt = (lambda v: f'{v:.2f}') if hi < 1 else (lambda v: f'{v:.1f}')
        ax.annotate(rf'$\eta$ = {fmt(lo)}–{fmt(hi)}%', (u0, np.sqrt(c0 * h0)),
                    ha='center', fontsize=6, color=C['ink'])

    for ext in ('png', 'pdf'):
        fig.savefig(_os.path.join(OUT, f'fig_cot_sensitivity.{ext}'),
                    dpi=400 if ext == 'png' else None)
    print('wrote fig_cot_sensitivity.{png,pdf}')

    # ---------------- table ---------------------------------------------------
    print(f'\nelasticity of envelope CoT to a +{100*EPS:.0f}% change of each input')
    pick = [0.10, 0.20, 0.30, 0.40]
    hdr = f"{'Ubar':>6}{'CoT*':>7}{'f*':>5}{'d*':>6}{'E_b share':>10}" + ''.join(
        f'{k.split("$")[0].strip()[:12]:>14}' for k in el)
    print(hdr)
    for u0 in pick:
        i = np.argmin(abs(base[:, 0] - u0))
        row = f'{base[i,0]:6.2f}{base[i,1]:7.3f}{base[i,2]:5.1f}{base[i,6]:6.3f}{share_b[i]:10.3f}'
        row += ''.join(f'{el[k][i]:14.3f}' for k in el)
        print(row)
    print('\nhydrodynamic (drag) work per metre vs electrical energy per metre:')
    for u0 in pick:
        i = np.argmin(abs(base[:, 0] - u0))
        h = cot_hydro_coast[i]
        print(f'  Ubar={base[i,0]:.2f}: CoT*={base[i,1]:.3f}  CoT_hydro(C_dc)={h:.4f} '
              f'-> eta = {100*h/base[i,1]:.2f}% (C_dc) .. {400*h/base[i,1]:.2f}% (4 C_dc)')

    # measured cross-check from the windows
    w = np.load(WIN, allow_pickle=True)
    ratio = ((w['energy'] - PCOAST * w['t_coast']) / w['t_burst']) / Pb(w['freq'])
    env_at = np.interp(w['v_mean'], base[:, 0], base[:, 1])
    pos = w['cot'] / env_at
    r = np.corrcoef(np.log(ratio), np.log(pos))[0, 1]
    q = np.percentile(ratio, [25, 50, 75])
    print(f'\nmeasured per-window burst power / Pbar_b(f): quartiles {q[0]:.3f} {q[1]:.3f} {q[2]:.3f}')
    print(f'corr(log burst-power ratio, log CoT/envelope) over {len(pos)} windows: r = {r:+.2f}')
    # slope of log(CoT/env) on log(power ratio) = measured elasticity
    b = np.polyfit(np.log(ratio), np.log(pos), 1)[0]
    print(f'measured slope d ln(CoT/env) / d ln(Pb ratio) = {b:.2f}')


if __name__ == '__main__':
    main()
