#!/usr/bin/env python
"""
Validate the acceleration laws by data collapse, one figure per fish:

    speed        U/U_inf            vs  (t - t0)/tau  ->  tanh(x)
    displacement (s - s0)/(U_inf*tau) vs (t - t0)/tau ->  log cosh(x)

Each trial is normalised by its OWN joint-fit (Strategy B: shared U_inf, tau),
so all trials collapse onto one universal curve if the laws hold.

Four fish, raw time-series located in this repo (the frequency key in the HDF5
metadata differs by acquisition batch):
    cable micro-servo  : experiment/data/trial_5000_*.h5   key 'startup_freq' amp0.25
    cable Yipin-servo  : burst_only/.../manual_trial/trial_0001_*.h5  key 'freq' amp1.0
    3-joint direct-drive        : burst_only/.../manual_trial/trial_0000_*.h5  key 'freq' amp0.46
    4-joint direct-drive        : experiment/data/trial_8000_*.h5   key 'startup_freq' amp1.0

Trials are fitted on the fly with the same fit_fish_data pipeline.
"""
import os, sys, glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import scienceplots          # noqa: F401
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import Normalize

plt.style.use(['science', 'ieee'])
plt.rcParams['savefig.bbox'] = 'standard'   # keep fixed canvas size (override scienceplots 'tight')
plt.rcParams['text.latex.preamble'] = r'\usepackage{amsmath}\usepackage{newtxtext,newtxmath}'  # Times math: robust minus glyph survives IEEE PDF conversion

import os as _os
_ROOT = _os.environ.get('FISH_ROOT') or _os.path.dirname(_os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__))))
ROOT  = _ROOT
BURST = os.path.join(ROOT, 'experiment/burst_only/data')
MAN   = os.path.join(BURST, 'manual_trial')
DATA  = os.path.join(ROOT, 'experiment/data')
OUT   = os.path.join(ROOT, 'experiment/outputs')

sys.path.insert(0, BURST)
import fit_fish_data as ff   # reuse load + preprocess + fit pipeline

R2_MIN = 0.90

# (key, files, metadata-freq-key, title, output stem)
FISH = [
    ('micro', sorted(glob.glob(os.path.join(DATA, 'trial_5000_*.h5'))),
     'startup_freq', 'cable, micro-servo (L=0.38 m)', 'fig_collapse_micro'),
    ('yipin', sorted(glob.glob(os.path.join(MAN, 'trial_0001_*.h5'))),
     'freq', 'cable, Yipin-servo (L=0.38 m)', 'fig_collapse_yipin'),
    ('lyw3', sorted(glob.glob(os.path.join(MAN, 'trial_0000_*.h5'))),
     'freq', '3-joint direct-drive (L=0.41 m)', 'fig_collapse_lyw3'),
    ('lyw4', sorted(glob.glob(os.path.join(DATA, 'trial_8000_*.h5'))),
     'startup_freq', '4-joint direct-drive (L=0.41 m)', 'fig_collapse_lyw4'),
]


def fit_one(path):
    """Load, preprocess and joint-fit a single trial. Returns (tf,Vf,Tf,B,R2) or None."""
    t, Vel, Trj, meta, tl = ff.load_file(path)
    tVc, Vc = ff.preprocess_signal(t, Vel, tl, kind='vel')
    tTc, Tc = ff.preprocess_signal(t, Trj, tl, kind='pos')
    tcom = np.intersect1d(tVc, tTc)
    if len(tcom) < 20:
        return None
    Vf = Vc[np.isin(tVc, tcom)]
    Tf = Tc[np.isin(tTc, tcom)]
    try:
        _, popt_v, _ = ff.fit_strategy_A(tcom, Vf, Tf)
        B_res, Bp = ff.fit_strategy_B(tcom, Vf, Tf, popt_v)
    except Exception:
        return None
    return tcom, Vf, Tf, Bp, (B_res['B_vel_R2'], B_res['B_pos_R2']), meta


def collapse_fish(files, fkey, title, stem):
    # first pass: collect frequencies for the colormap range
    rows = []
    for p in files:
        r = fit_one(p)
        if r is None:
            continue
        tcom, Vf, Tf, Bp, (R2v, R2p), meta = r
        if R2v < R2_MIN or R2p < R2_MIN:
            continue
        freq = float(meta.get(fkey, np.nan))
        rows.append((tcom, Vf, Tf, Bp, freq))
    if not rows:
        print(f'  {stem}: no usable trials'); return

    freqs = np.array([r[4] for r in rows])
    norm = Normalize(vmin=np.nanmin(freqs), vmax=np.nanmax(freqs))
    cmap = cm.viridis
    xx = np.linspace(-1.0, 8.0, 400)

    # ----- velocity collapse -> tanh (own figure) -----
    fig, ax = plt.subplots()
    for tcom, Vf, Tf, Bp, freq in rows:
        U0, tao, t0, s0 = Bp
        ax.scatter((tcom - t0) / tao, Vf / U0, s=1.5, color=cmap(norm(freq)),
                   alpha=0.35, lw=0, rasterized=True)
    ax.plot(xx, np.tanh(xx), 'k-', lw=1.3, zorder=5, label=r'$\tanh(x)$')
    ax.set_xlim(-1, 8); ax.set_ylim(-0.1, 1.15)
    ax.set_xlabel(r'$(t-t_0)/\tau$'); ax.set_ylabel(r'$U/U_\infty$')
    ax.legend(loc='lower right')
    sm = cm.ScalarMappable(norm=norm, cmap=cmap); sm.set_array([])
    fig.subplots_adjust(left=0.14, right=0.82, top=0.90, bottom=0.16)
    cax = fig.add_axes([0.85, 0.16, 0.03, 0.74])
    fig.colorbar(sm, cax=cax).set_label('freq (Hz)')
    fig.suptitle(title, fontsize=7)
    fig.savefig(os.path.join(OUT, stem + '_vel.pdf'))
    fig.savefig(os.path.join(OUT, stem + '_vel.png'), dpi=600)
    plt.close(fig)

    # ----- displacement collapse -> log cosh (own figure) -----
    fig, ax = plt.subplots()
    for tcom, Vf, Tf, Bp, freq in rows:
        U0, tao, t0, s0 = Bp
        ax.scatter((tcom - t0) / tao, (Tf - s0) / (U0 * tao), s=1.5,
                   color=cmap(norm(freq)), alpha=0.35, lw=0, rasterized=True)
    ax.plot(xx, ff.logcosh_stable(xx), 'k-', lw=1.3, zorder=5, label=r'$\ln\cosh(x)$')
    ax.set_xlim(-1, 8); ax.set_ylim(-0.5, 8)
    ax.set_xlabel(r'$(t-t_0)/\tau$'); ax.set_ylabel(r'$(s-s_0)/(U_\infty\tau)$')
    ax.legend(loc='upper left')
    sm = cm.ScalarMappable(norm=norm, cmap=cmap); sm.set_array([])
    fig.subplots_adjust(left=0.14, right=0.82, top=0.90, bottom=0.16)
    cax = fig.add_axes([0.85, 0.16, 0.03, 0.74])
    fig.colorbar(sm, cax=cax).set_label('freq (Hz)')
    fig.suptitle(title, fontsize=7)
    fig.savefig(os.path.join(OUT, stem + '_pos.pdf'))
    fig.savefig(os.path.join(OUT, stem + '_pos.png'), dpi=600)
    plt.close(fig)
    print(f'  wrote {stem}_{{vel,pos}}.{{pdf,png}}  ({len(rows)} trials)')


def main():
    for key, files, fkey, title, stem in FISH:
        print(f'{key}: {len(files)} raw files')
        collapse_fish(files, fkey, title, stem)


if __name__ == '__main__':
    main()
