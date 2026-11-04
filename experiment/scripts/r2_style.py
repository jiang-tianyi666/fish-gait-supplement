"""Shared figure style for the second RA-L revision (26-6088).

One style for every figure: Times (newtx) text and math to match the IEEE body,
sizes chosen at the printed size (figures are drawn at their final width and
included without scaling), open L-shaped axes, Okabe-Ito colours, and the same
colour for the same quantity in every figure.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

COL_W, TEXT_W = 3.5, 7.16          # IEEE column and text width (in)

# quantities
SPEED = '#0072B2'                  # speed traces
POWER = '#D55E00'                  # power traces
BURST = '#E69F00'                  # burst phase (shading)
COAST = '#56B4E9'                  # coast phase (shading)
PERIODIC = '#009E73'               # periodic (repeating) cycles
MODEL = 'black'                    # optimal envelope with idle power
NOIDLE = '0.45'                    # envelope with P_idle = 0
MEAS = '#C0392B'                   # closed-loop measurements

# drive configurations: key -> (colour, marker, label); primary build first
CFG = {
    'micro': ('k', 'o', 'cable, micro-servo'),
    'yipin': ('r', 's', 'cable, Yipin-servo'),
    'lyw3': ('b', '^', '3-joint direct-drive'),
    'lyw4': ('g', 'D', '4-joint direct-drive'),
}
# tau_re_data/tau_data.npz prefixes of the same builds, with body length L (m)
TAU_SETS = [('fitparameters', 0.38, 'micro'), ('fitparameters1', 0.38, 'yipin'),
            ('fitparameters0', 0.41, 'lyw3'), ('fitparameters1G', 0.41, 'lyw4')]


def apply():
    """Boxed axes with inward ticks on all sides (the submitted figures), set in
    Arial for text and math, as the paper B figures: Times digits read thin and
    uneven at figure sizes.  No usetex, so no Computer Modern can leak in."""
    import scienceplots  # noqa: F401
    from cycler import cycler
    from matplotlib import font_manager
    import matplotlib._mathtext as mt
    plt.rcdefaults()
    plt.style.use(['science', 'ieee'])
    have = {f.name for f in font_manager.fontManager.ttflist}
    fam = next((n for n in ('Arial', 'Helvetica') if n in have), 'DejaVu Sans')
    class ArialConstants(mt.FontConstantsBase):   # superscripts close to the base, as in print
        script_space, subdrop, sup1, sub1, sub2, delta, delta_slanted = 0.02, 0.3, 0.38, 0.2, 0.3, 0.01, 0.05
    mt._font_constant_mapping[fam] = ArialConstants
    plt.rcParams.update({
        'text.usetex': False, 'font.family': fam,
        'mathtext.fontset': 'custom', 'mathtext.rm': fam, 'mathtext.it': fam + ':italic',
        'mathtext.bf': fam + ':bold', 'mathtext.fallback': 'stixsans', 'axes.unicode_minus': True,
        'savefig.bbox': 'standard', 'savefig.dpi': 600, 'figure.dpi': 100,
        'pdf.fonttype': 42, 'ps.fonttype': 42,
        'axes.prop_cycle': cycler(color=['k', 'r', 'b', 'g']),
        'font.size': 7.0, 'axes.labelsize': 7.0, 'axes.titlesize': 7.0,
        'xtick.labelsize': 6.2, 'ytick.labelsize': 6.2, 'legend.fontsize': 5.6,
        'axes.linewidth': 0.5, 'lines.linewidth': 0.9, 'lines.markersize': 2.6,
        'xtick.major.size': 2.0, 'ytick.major.size': 2.0,
        'xtick.minor.size': 1.2, 'ytick.minor.size': 1.2,
        'xtick.major.width': 0.45, 'ytick.major.width': 0.45,
        'legend.handlelength': 1.1, 'legend.handletextpad': 0.4,
        'legend.borderpad': 0.25, 'legend.labelspacing': 0.25,
    })


def letter(ax, s, x=-0.24, y=1.05):
    """Panel letter at the top-left corner, outside the axes."""
    ax.text(x, y, f'({s})', transform=ax.transAxes, fontsize=7.5,
            ha='left', va='bottom')


def save(fig, out_dir, stem):
    import os
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(out_dir, f'{stem}.{ext}'))
    plt.close(fig)
    print('wrote', stem)
