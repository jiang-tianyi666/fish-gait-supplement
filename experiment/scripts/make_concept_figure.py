#!/usr/bin/env python
"""
BARE concept-figure subplots: only the curves + axis labels + box, drawn in the
same scienceplots ['science','ieee'] style (Computer Modern, base 8 pt) as the
data figures. All guide lines, beat dividers, arrows and annotation text are
left OUT — to be added by hand in PowerPoint.

  fig_concept_accel : one acceleration trial (burst tanh accel -> coast glide).
  fig_concept_speed : periodic burst-coast cycle (speed).
  fig_concept_pwm   : motor PWM (tail beating / parked).
  fig_concept_power : power (burst high / coast low).
"""
import os as _os
_ROOT = _os.environ.get('FISH_ROOT') or _os.path.dirname(_os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__))))
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import scienceplots          # noqa: F401
import matplotlib.pyplot as plt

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
    'figure.figsize': (PANEL_W, PANEL_W * 0.80),
    'font.size': 7.6, 'axes.labelsize': 7.6, 'axes.titlesize': 7.6,
    'xtick.labelsize': 6.2, 'ytick.labelsize': 6.2, 'legend.fontsize': 5.6,
    'axes.linewidth': 0.5, 'lines.linewidth': 0.9, 'lines.markersize': 2.6,
    'xtick.major.size': 2.0, 'ytick.major.size': 2.0,
    'xtick.minor.size': 1.2, 'ytick.minor.size': 1.2,
    'xtick.major.width': 0.45, 'ytick.major.width': 0.45,
    'legend.handlelength': 1.1, 'legend.handletextpad': 0.4,
    'legend.borderpad': 0.25, 'legend.labelspacing': 0.25,
})
BLUE, GREEN, ORANGE = '#1f77b4', '#1aa179', '#e07b1a'
OUT = _os.path.join(_ROOT, 'experiment/outputs')

Uf, Ui = 1.0, 0.35
TB, TC, N = 1.3, 1.7, 2          # speed/motor/power show two burst-coast periods


FIGSIZE = (PANEL_W, PANEL_W * 0.571)   # display size (0.49 columnwidth), same aspect

def save(fig, stem):
    # fixed margins (no tight crop) so every exported panel is exactly FIGSIZE
    fig.subplots_adjust(left=0.16, right=0.965, top=0.95, bottom=0.17)
    fig.savefig(os.path.join(OUT, stem + '.pdf'))
    fig.savefig(os.path.join(OUT, stem + '.png'), dpi=600)
    plt.close(fig)
    print('wrote', stem + '.{pdf,png}')


def fig_accel():
    """Acceleration trial with integer-beat windows shaded as nested regions.

    Curve shape is deliberately gentle (mild tanh, not yet saturated at burst
    end) so successive window-start beats land at well-separated speeds and every
    window's region stays visible.
    """
    fig, ax = plt.subplots(figsize=FIGSIZE)
    tau, tbe, kc = 1.8, 3.5, 0.7                 # rise that rounds toward a
    npk = np.tanh(tbe / tau)                     # plateau near Uf, then coast

    def Uburst(t):  return np.tanh(t / tau) / npk * Uf      # 0 -> Uf over [0,tbe]
    def Ucoast(t):  return Uf / (1 + kc * (t - tbe))        # decay after tbe

    tb = np.linspace(0, tbe, 350)
    tc = np.linspace(tbe, 10.0, 500)

    # window-start beats (equal spacing) -> nested regions, diagonal hatching.
    # Light opaque fill + same-direction hatch; drawn LARGEST first so the inner
    # (smaller) windows paint over and each window reads as one clean colour.
    matplotlib.rcParams['hatch.linewidth'] = 0.6
    beats = [0.40, 0.85, 1.30, 1.75]
    face  = ['#ffd6ab', '#aedcae', '#f4a8a8', '#d3c2e3']   # light orange/green/red/purple
    hatch = ['#ff7f0e', '#2ca02c', '#d62728', '#9467bd']   # saturated hatch lines
    for bt, fc, hc in zip(beats, face, hatch):
        U_i = Uburst(bt)
        t_ret = tbe + (Uf / U_i - 1) / kc            # coast returns to U_i here
        tb_seg = tb[tb >= bt]
        tc_seg = tc[tc <= t_ret]
        xs = np.concatenate([tb_seg, tc_seg])
        ys = np.concatenate([Uburst(tb_seg), Ucoast(tc_seg)])
        ax.fill_between(xs, U_i, ys, facecolor=fc, edgecolor=hc, hatch='////',
                        lw=0, zorder=2)
        ax.plot([bt, bt], [0, U_i], ls=':', color='0.4', lw=0.9, zorder=3)
        ax.plot([bt, t_ret], [U_i, U_i], ls='--', color=hc, lw=1.0, zorder=3)

    ax.plot(tb, Uburst(tb), color=BLUE, lw=2.0, ls='-', zorder=4)
    ax.plot(tc, Ucoast(tc), color=BLUE, lw=2.0, ls='-', zorder=4)
    ax.set_xlabel('Time'); ax.set_ylabel(r'Speed $U$')
    ax.set_xlim(-0.05, 9.6); ax.set_ylim(0, 1.1)
    ax.set_xticks([]); ax.set_yticks([])
    save(fig, 'fig_concept_accel')


def speed_cycles():
    T, U, base = [], [], 0.0
    for _ in range(N):
        t1 = np.linspace(0, TB, 60); u1 = Ui + (Uf - Ui) * np.tanh(t1 / 0.45)
        t2 = np.linspace(0, TC, 60); u2 = Uf / (1 + (Uf / Ui - 1) / TC * t2)
        T += list(base + t1); U += list(u1); base += TB
        T += list(base + t2); U += list(u2); base += TC
    return np.array(T), np.array(U)


def fig_speed():
    fig, ax = plt.subplots(figsize=FIGSIZE)
    T, U = speed_cycles()
    total = N * (TB + TC)

    # U_i / U_f level lines (no side labels), full-height dotted boundaries
    ax.axhline(Ui, color='0.6', ls='--', lw=0.7, zorder=1)
    ax.axhline(Uf, color='0.6', ls='--', lw=0.7, zorder=1)
    for xb in [TB, TB + TC, 2 * TB + TC]:
        ax.axvline(xb, ls=':', color='0.55', lw=0.8, zorder=1)

    ax.plot(T, U, color=BLUE, lw=2.0, ls='-', zorder=4)

    # labels ONLY for the first period (no repetition)
    ax.text(TB / 2, Uf + 0.05, 'burst', color=BLUE, ha='center', va='bottom', fontsize=8)
    ax.text(TB + TC / 2, Uf + 0.05, 'coast', color=BLUE, ha='center', va='bottom', fontsize=8)
    yb = 0.15
    ax.annotate('', xy=(TB, yb), xytext=(0, yb),
                arrowprops=dict(arrowstyle='<->', color='k', lw=0.9))
    ax.text(TB / 2, yb - 0.08, r'$t_b$', ha='center', va='top', fontsize=8)
    ax.annotate('', xy=(TB + TC, yb), xytext=(TB, yb),
                arrowprops=dict(arrowstyle='<->', color='k', lw=0.9))
    ax.text(TB + TC / 2, yb - 0.08, r'$t_c$', ha='center', va='top', fontsize=8)

    ax.set_ylabel(r'Speed $U$')
    ax.set_xlim(-0.05, total); ax.set_ylim(-0.05, 1.18)
    ax.set_xticks([]); ax.set_yticks([])
    save(fig, 'fig_concept_speed')


def fig_pwm():
    fig, ax = plt.subplots(figsize=FIGSIZE)
    base = 0.0
    for _ in range(N):
        tt = np.linspace(0, TB, 240)
        ax.plot(base + tt, 0.85 * np.sin(2 * np.pi * 4 * tt / TB), color=GREEN, lw=1.0, ls='-')
        base += TB
        ax.plot([base, base + TC], [0, 0], color=GREEN, lw=1.0, ls='-')
        base += TC
    ax.set_xlabel('Time'); ax.set_ylabel('Motor (PWM)')
    ax.set_ylim(-1.3, 1.3); ax.set_xlim(0, N * (TB + TC))
    ax.set_xticks([]); ax.set_yticks([])
    save(fig, 'fig_concept_pwm')


def fig_power():
    fig, ax = plt.subplots(figsize=FIGSIZE)
    base, Pb, Pc = 0.0, 1.0, 0.18
    for i in range(N):
        ax.fill_between([base, base + TB], [Pb, Pb], color=ORANGE, alpha=0.25)
        ax.plot([base, base + TB], [Pb, Pb], color=ORANGE, lw=1.6, ls='-')
        ax.plot([base + TB, base + TB], [Pb, Pc], color=ORANGE, lw=1.6, ls='-')
        ax.plot([base + TB, base + TB + TC], [Pc, Pc], color=ORANGE, lw=1.6, ls='-')
        if i < N - 1:
            ax.plot([base + TB + TC] * 2, [Pc, Pb], color=ORANGE, lw=1.6, ls='-')
        base += TB + TC
    # label the first burst / coast level only
    ax.text(TB / 2, Pb + 0.06, r'$\bar{P}_b$', color=ORANGE,
            ha='center', va='bottom', fontsize=8)
    ax.text(TB + TC / 2, Pc + 0.06, r'$P_{idle}$', color=ORANGE,
            ha='center', va='bottom', fontsize=8)
    ax.set_xlabel('Time'); ax.set_ylabel(r'Power $P$')
    ax.set_ylim(0, 1.25); ax.set_xlim(0, N * (TB + TC))
    ax.set_xticks([]); ax.set_yticks([])
    save(fig, 'fig_concept_power')


def main():
    fig_accel(); fig_speed(); fig_pwm(); fig_power()


if __name__ == '__main__':
    main()
