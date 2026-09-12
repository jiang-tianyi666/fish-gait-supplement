#!/usr/bin/env python
"""
Contribution (3): drag-coefficient vs Reynolds-number transition.

Why C_D-Re and not tau directly
-------------------------------
The startup acceleration follows U = U_inf * tanh(t/tau) (thrust vs quadratic
drag), which gives the closed form

    tau = 2 m / (rho * C_D * A * U_inf)      =>     C_D = 2 m / (rho * A * U_inf * tau).

So tau alone is contaminated by the swimming speed U_inf (which itself rises then
falls with frequency): a change in tau may merely reflect U_inf, not the drag
physics. Dividing U_inf out isolates the drag law, and Re = U_inf * L / nu is the
parameter that actually governs boundary-layer transition. Hence we replot in
(C_D, Re) space.

Calibration
-----------
tau_re_data/tau_data.npz holds startup fits (B_Uinf [m/s], B_tao [s]) for five
configurations of two physical platforms (one body length each); same L shares
the same mass m and wetted area A:
    L = 0.38 m : m = 0.78958 kg, A = 0.0644992 m^2   (cable platform: 2 servos)
    L = 0.41 m : m = 0.95716 kg, A = 0.0690513 m^2   (LYW platform: 3-/4-joint, large-amp;
                                                       same hull as the 957 g main fish)
giving ABSOLUTE C_D = 2 m / (rho * A * U_inf * tau),  rho = 1000, nu = 1e-6.
"""
import os as _os
_ROOT = _os.environ.get('FISH_ROOT') or _os.path.dirname(_os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__))))
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from figstyle import apply_style, save, panel_label, PALETTE
import matplotlib.pyplot as plt

TAU_NPZ = _os.path.join(_ROOT, 'tau_re_data/tau_data.npz')
OUT    = _os.path.join(_ROOT, 'experiment/outputs')
RHO    = 1000.0        # kg/m^3, water
NU     = 1e-6          # m^2/s, kinematic viscosity of water
RE_C   = 1.5e5         # tentative critical Reynolds number
C_DC   = 0.0114        # main-fish steady coast drag coefficient (reference)

# body length L [m] -> (mass m [kg], wetted area A [m^2]); same L shares m, A
PLAT = {
    0.38: (0.78958, 0.0644992),
    0.41: (0.95716, 0.0690513),
}

# (npz prefix, body length L [m], marker, label)
SETS = [
    ('fitparameters',  0.38, 'o', 'cable, micro-servo'),
    ('fitparameters1', 0.38, 's', 'cable, Yipin-servo'),
    ('fitparameters0', 0.41, '^', '3-joint LYW'),
    ('fitparameters1G',0.41, 'D', '4-joint LYW'),
    ('fitparameters2G',0.41, 'v', '4-joint LYW, large amp'),
]
COLORS = [PALETTE['blue'], PALETTE['vermillion'], PALETTE['green'],
          PALETTE['purple'], PALETTE['orange']]


def load(d):
    out = []
    for (pre, L, mk, lab), c in zip(SETS, COLORS):
        m, A = PLAT[L]
        U   = d[pre + '__B_Uinf']
        tau = d[pre + '__B_tao']
        Re  = U * L / NU
        Cd  = 2.0 * m / (RHO * A * U * tau)        # absolute drag coefficient
        out.append((Re, Cd, mk, lab, c))
    return out


def main():
    apply_style(base=8.0)
    d = np.load(TAU_NPZ, allow_pickle=True)
    series = load(d)
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.0, 3.1))

    # ----- Panel A: raw observable tau vs Re (contaminated by U_inf) -----
    for (pre, L, mk, lab), c in zip(SETS, COLORS):
        U = d[pre + '__B_Uinf']; tau = d[pre + '__B_tao']; Re = U * L / NU
        axA.plot(Re, tau, mk, ms=4.5, mfc='none', mec=c, mew=0.9, ls='none', label=lab)
    axA.axvspan(RE_C * 0.85, RE_C * 1.15, color=PALETTE['cloud'], alpha=0.35, lw=0)
    axA.set_xscale('log')
    axA.set_xlabel(r'Reynolds number  $Re = U_\infty L/\nu$')
    axA.set_ylabel(r'Acceleration time constant  $\tau$ (s)')
    panel_label(axA, 'A', dx=-0.20)

    # ----- Panel B: absolute C_D vs Re (de-kinematicised, drag transition) -----
    allRe, allCd = [], []
    for Re, Cd, mk, lab, c in series:
        axB.plot(Re, Cd, mk, ms=4.5, mfc='none', mec=c, mew=0.9, ls='none',
                 alpha=0.6, label=lab)
        allRe.append(Re); allCd.append(Cd)
    allRe = np.concatenate(allRe); allCd = np.concatenate(allCd)

    # two-segment power-law fits, split at Re_c (highlight slope steepening)
    for mlo, style in [(allRe < RE_C, dict(label=None)), (allRe >= RE_C, dict(label=None))]:
        p = np.polyfit(np.log10(allRe[mlo]), np.log10(allCd[mlo]), 1)
        xx = np.array([allRe[mlo].min(), allRe[mlo].max()])
        axB.plot(xx, 10 ** (p[1]) * xx ** p[0], '-', color=PALETTE['ink'], lw=1.6, zorder=5)
        xm = np.sqrt(xx[0] * xx[1])
        axB.text(xm, 10 ** (p[1]) * xm ** p[0] * 1.35,
                 rf'$\propto Re^{{{p[0]:.1f}}}$', fontsize=6.5, ha='center',
                 color=PALETTE['ink'])

    axB.axhline(C_DC, color=PALETTE['sky'], lw=0.8, ls='--')
    axB.text(allRe.min() * 1.05, C_DC * 1.06, r'main-fish coast $C_{dc}=0.0114$',
             fontsize=6.0, va='bottom', ha='left', color=PALETTE['sky'])
    axB.axvspan(RE_C * 0.85, RE_C * 1.15, color=PALETTE['cloud'], alpha=0.35, lw=0)
    axB.axvline(RE_C, color=PALETTE['ink'], lw=0.7, ls=':')
    axB.text(RE_C * 1.05, axB.get_ylim()[1] * 0.92, r'$Re_c\!\approx\!1.5\times10^5$',
             fontsize=6.5, va='top', ha='left', color=PALETTE['ink'])

    axB.set_xscale('log'); axB.set_yscale('log')
    axB.set_xlabel(r'Reynolds number  $Re = U_\infty L/\nu$')
    axB.set_ylabel(r'Drag coefficient  $C_D = 2m/(\rho A U_\infty\tau)$')
    axB.legend(fontsize=5.6, loc='lower left', ncol=1)
    panel_label(axB, 'B', dx=-0.20)

    fig.tight_layout(w_pad=2.0)
    save(fig, 'figure_cd_re', OUT)
    print('wrote figure_cd_re.{pdf,png} to', OUT)

    for lab, m in [('Re<Re_c ', allRe < RE_C), ('Re>=Re_c', allRe >= RE_C)]:
        p = np.polyfit(np.log10(allRe[m]), np.log10(allCd[m]), 1)
        print(f'  {lab}: C_D ~ Re^{p[0]:+.2f}   (n={m.sum()})')


if __name__ == '__main__':
    main()
