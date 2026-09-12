#!/usr/bin/env python
"""
Four per-fish scatter figures (scienceplots IEEE style), drawn separately so
they can be stitched later.

Data: tau_re_data/tau_data.npz, startup tanh fits per platform configuration.
Four fish kept (the "large-amp" config fitparameters2G is dropped on request):
    fitparameters   L=0.38  o   cable, micro-servo
    fitparameters1  L=0.38  s   cable, Yipin-servo
    fitparameters0  L=0.41  ^   3-joint direct-drive
    fitparameters1G L=0.41  D   4-joint direct-drive

Panels (each saved on its own):
    (1) speed  U_inf      vs  freq
    (2) stride U_inf/f    vs  freq      (distance swum per tail-beat cycle)
    (3) tau               vs  Re        (Re = U_inf * L / nu)
    (4) CoT               vs  freq
"""
import os
import os as _os
_ROOT = _os.environ.get('FISH_ROOT') or _os.path.dirname(_os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__))))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import scienceplots          # noqa: F401  registers the 'science'/'ieee' styles
import matplotlib.pyplot as plt

plt.style.use(['science', 'ieee'])
plt.rcParams['savefig.bbox'] = 'standard'   # keep fixed canvas size (override scienceplots 'tight')
plt.rcParams['text.latex.preamble'] = r'\usepackage{amsmath}\usepackage{newtxtext,newtxmath}'  # Times math: robust minus glyph survives IEEE PDF conversion

# ---------------------------------------------------------------------------
# R9 / AE (figure readability).  These panels are generated at the scienceplots
# default 3.3 in but placed at 0.49\columnwidth (=1.71 in) in the paper, a 0.52
# scale that renders an 8 pt label at ~4 pt.  Generate at the display width so
# every label reaches the page at its true size.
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

TAU_NPZ = _os.path.join(_ROOT, 'tau_re_data/tau_data.npz')
OUT    = _os.path.join(_ROOT, 'experiment/outputs')
NU     = 1e-6            # m^2/s, kinematic viscosity of water

# (npz prefix, body length L [m], marker, label)  -- large-amp 2G dropped
SETS = [
    ('fitparameters',   0.38, 'o', 'cable, micro-servo'),
    ('fitparameters1',  0.38, 's', 'cable, Yipin-servo'),
    ('fitparameters0',  0.41, '^', '3-joint direct-drive'),
    ('fitparameters1G', 0.41, 'D', '4-joint direct-drive'),
]


def load():
    d = np.load(TAU_NPZ, allow_pickle=True)
    out = []
    for pre, L, mk, lab in SETS:
        fk = pre + '__freq' if (pre + '__freq') in d.files else pre + '__startup_freq'
        f   = np.asarray(d[fk], float)
        U   = np.asarray(d[pre + '__B_Uinf'], float)
        tau = np.asarray(d[pre + '__B_tao'], float)
        cot = np.asarray(d[pre + '__cot'], float)
        out.append(dict(f=f, U=U, tau=tau, cot=cot, L=L, mk=mk, lab=lab))
    return out


def scatter_fig(series, xkey, ykey, xlabel, ylabel, fname,
                xlog=False, ylog=False):
    fig, ax = plt.subplots()
    for s in series:
        ax.plot(s[xkey], s[ykey], s['mk'], ms=4.0, mfc='none', mew=0.8,
                ls='none', label=s['lab'])
    if xlog:
        ax.set_xscale('log')
    if ylog:
        ax.set_yscale('log')
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    # no per-panel key: at 1.71 in a four-entry legend covers ~40% of the axes
    # and sat on the data (AE).  One shared strip (fig_char_legend) goes above
    # the 2x2 grid in the paper instead.
    fig.subplots_adjust(left=0.205, right=0.97, top=0.945, bottom=0.255)
    p = os.path.join(OUT, fname)
    fig.savefig(p + '.pdf')
    fig.savefig(p + '.png', dpi=600)
    plt.close(fig)
    print('wrote', fname + '.{pdf,png}')


def legend_strip(series, fname='fig_char_legend'):
    """Shared key for the 2x2 grid: one row, column width, no axes."""
    from matplotlib.lines import Line2D
    fig = plt.figure(figsize=(3.43, 0.16))
    h = [Line2D([], [], marker=s['mk'], ms=4.0, mfc='none', mew=0.8, ls='none',
                color=f'C{i}', label=s['lab']) for i, s in enumerate(series)]
    fig.legend(handles=h, loc='center', ncol=4, fontsize=5.6, frameon=False,
               columnspacing=1.2, handletextpad=0.4, borderaxespad=0)
    p = os.path.join(OUT, fname)
    fig.savefig(p + '.pdf')
    fig.savefig(p + '.png', dpi=600)
    plt.close(fig)
    print('wrote', fname + '.{pdf,png}')


def main():
    series = load()
    legend_strip(series)
    # derived quantities
    for s in series:
        s['stride'] = s['U'] / s['f']
        s['Re']     = s['U'] * s['L'] / NU

    scatter_fig(series, 'f', 'U',
                r'Tail-beat frequency $f$ (Hz)',
                r'$U_\infty$ (m s$^{-1}$)',
                'fig_speed_freq')

    scatter_fig(series, 'f', 'stride',
                r'Tail-beat frequency $f$ (Hz)',
                r'$U_\infty/f$ (m)',
                'fig_stride_freq')

    scatter_fig(series, 'Re', 'tau',
                r'Reynolds number $Re = U_\infty L/\nu$',
                r'$\tau$ (s)',
                'fig_tau_re', xlog=True)

    scatter_fig(series, 'f', 'cot',
                r'Tail-beat frequency $f$ (Hz)',
                r'CoT (J\,kg$^{-1}$\,m$^{-1}$)',
                'fig_cot_freq')


if __name__ == '__main__':
    main()
