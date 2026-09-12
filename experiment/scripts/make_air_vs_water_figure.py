#!/usr/bin/env python
"""
Same burst command in air and in water: the direct test of "CoT is governed by
actuator efficiency" (Reviewer 9, point 2) -- figure and table for the author's
response.

Protocol (30 June 2026, campaigns/air_vs_water_20260630/{air,water}): the primary
robot is driven with the SAME command -- tail amplitude 0.46, frequencies 1.0,
1.5, 2.0, 2.4, 3.0 Hz, an 8 s burst preceded and followed by a static hold --
once held in air with the tail free, once held stationary in the water.  Onboard voltage and
current are logged as in every swimming trial.  Files whose metadata mark them
rejected (UDP time-outs) are excluded, as in servo_efficiency_routeA.py.

Quantities per file:
    P_hold      median power during the post-burst hold (after a 0.3 s settle)
    P_burst     mean electrical power over the burst window
    P_motion    P_burst - P_hold : power spent moving the tail
Per frequency, mean +/- s.d. over repeats, air and water separately, and the
ratios air/water.  The paper's calibrated law Pbar_b(f) = 1.116 + 0.822 f is
overlaid for reference.

Outputs experiment/outputs/fig_air_vs_water.{png,pdf} and prints the table.
"""
import os as _os
import sys
import glob
import warnings

import numpy as np

warnings.filterwarnings('ignore')
_ROOT = _os.environ.get('FISH_ROOT') or _os.path.dirname(_os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__))))
HERE = _os.path.dirname(_os.path.abspath(__file__))
sys.path.insert(0, HERE)

from servo_efficiency_routeA import load_log, is_accepted, burst_window   # noqa: E402
import figstyle                                                          # noqa: E402
import matplotlib.pyplot as plt                                          # noqa: E402

figstyle.apply_style(base=7.0)
C = figstyle.PALETTE
OUT = _os.path.join(_ROOT, 'experiment/outputs')
for cand in ('campaigns/air_vs_water_20260630',
             'experiment/servo_efficiency_routeA_20260630_213704'):
    DATA = _os.path.join(_ROOT, cand)
    if _os.path.isdir(DATA):
        break


def Pb_law(f):
    return 1.116 + 0.822 * f


def collect(env):
    rows = {}
    for p in sorted(glob.glob(_os.path.join(DATA, env, '*.h5'))):
        L = load_log(p)
        if not is_accepted(L['meta']):
            continue
        t, P = L['t'], L['P']
        mask, hold = burst_window(t, P, L['meta'])
        tb, Pb = t[mask], P[mask]
        Pburst = np.trapezoid(Pb, tb) / (tb[-1] - tb[0])
        rows.setdefault(float(L['meta']['freq']), []).append((Pburst, hold))
    return {f: np.array(v) for f, v in rows.items()}


def main():
    air, water = collect('air'), collect('water')
    freqs = sorted(set(air) & set(water))
    ms = lambda a: (a.mean(), a.std(ddof=1) if len(a) > 1 else 0.0)

    print(f'{"f":>4} {"n_a":>3} {"n_w":>3} | {"P_burst air":>12} {"P_burst water":>14} {"ratio":>6} | '
          f'{"P_hold air":>10} {"P_hold water":>12} | {"P_motion air":>12} {"P_motion water":>14} {"ratio":>6} | law')
    tab = []
    for f in freqs:
        a, w = air[f], water[f]
        Pa, sa = ms(a[:, 0]); Pw, sw = ms(w[:, 0])
        Ha, _ = ms(a[:, 1]); Hw, _ = ms(w[:, 1])
        Ma, sma = ms(a[:, 0] - a[:, 1]); Mw, smw = ms(w[:, 0] - w[:, 1])
        tab.append((f, len(a), len(w), Pa, sa, Pw, sw, Ha, Hw, Ma, sma, Mw, smw))
        print(f'{f:4.1f} {len(a):3d} {len(w):3d} | {Pa:6.3f}±{sa:5.3f} {Pw:7.3f}±{sw:5.3f} {Pa/Pw:6.3f} | '
              f'{Ha:10.3f} {Hw:12.3f} | {Ma:6.3f}±{sma:5.3f} {Mw:7.3f}±{smw:5.3f} {Ma/Mw:6.3f} | {Pb_law(f):.3f}')
    tab = np.array(tab)

    fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.3))
    plt.subplots_adjust(left=0.08, right=0.99, bottom=0.19, top=0.90, wspace=0.28)

    # (a) burst-average electrical power, air vs water, with the paper's law
    ax = axs[0]
    ff = np.linspace(0.8, 3.2, 50)
    ax.plot(ff, Pb_law(ff), '-', color='0.55', lw=1.0,
            label=r'letter, $\bar P_b(f)=1.116+0.822f$ (swimming trials)')
    ax.errorbar(tab[:, 0], tab[:, 5], tab[:, 6], fmt='o', color=C['blue'], ms=4.5,
                capsize=2, lw=1, label='in water, same command')
    ax.errorbar(tab[:, 0], tab[:, 3], tab[:, 4], fmt='o', mfc='white', color=C['vermillion'],
                ms=4.5, capsize=2, lw=1, label='in air, same command')
    ax.errorbar(tab[:, 0], tab[:, 8], fmt='s', color=C['blue'], ms=3, lw=0, alpha=0.6,
                label='hold, water')
    ax.errorbar(tab[:, 0], tab[:, 7], fmt='s', mfc='white', color=C['vermillion'], ms=3, lw=0,
                alpha=0.8, label='hold, air')
    for f, pa, pw in zip(tab[:, 0], tab[:, 3], tab[:, 5]):
        ax.annotate(f'{100*pa/pw:.0f}%', (f, pw), xytext=(0, 6), textcoords='offset points',
                    ha='center', fontsize=6, color=C['ink'])
    ax.set_xlim(0.8, 3.2); ax.set_ylim(0, 4.0)
    ax.set_xlabel('Tail-beat frequency $f$ (Hz)')
    ax.set_ylabel('Electrical power (W)')
    ax.legend(loc='upper left', fontsize=5.6)
    ax.set_title('(a) burst-average electrical power: air vs water (label = air/water)',
                 loc='left', fontsize=6.8)

    # (b) where the burst power goes, stacked
    ax = axs[1]
    x = np.arange(len(freqs)); wdt = 0.6
    hold_a = tab[:, 7]; mot_a = tab[:, 9]; extra_hold = tab[:, 8] - tab[:, 7]
    hydro = tab[:, 5] - tab[:, 8] - mot_a            # motion power in water minus in air
    ax.bar(x, hold_a, wdt, color='0.75', label='hold in air (electronics + servo holding)')
    ax.bar(x, mot_a, wdt, bottom=hold_a, color=C['vermillion'], alpha=0.85,
           label='moving the tail in air (servo loss + tail inertia)')
    ax.bar(x, extra_hold, wdt, bottom=hold_a + mot_a, color=C['sky'],
           label='extra holding load in water')
    ax.bar(x, np.clip(hydro, 0, None), wdt, bottom=hold_a + mot_a + extra_hold, color=C['blue'],
           label='extra for moving the tail in water (hydrodynamic)')
    for i, f in enumerate(freqs):
        ax.annotate(f'{100*(hold_a[i]+mot_a[i])/tab[i,5]:.0f}%', (x[i], tab[i, 5]),
                    xytext=(0, 3), textcoords='offset points', ha='center', fontsize=6)
    ax.set_xticks(x); ax.set_xticklabels([f'{f:g}' for f in freqs])
    ax.set_xlabel('Tail-beat frequency $f$ (Hz)')
    ax.set_ylabel('Electrical power in water (W)')
    ax.set_ylim(0, 4.6)
    ax.legend(loc='upper left', fontsize=5.4)
    ax.set_title('(b) decomposition of the in-water burst power (label = share drawn in air)',
                 loc='left', fontsize=6.8)

    for ext in ('png', 'pdf'):
        fig.savefig(_os.path.join(OUT, f'fig_air_vs_water.{ext}'), dpi=400 if ext == 'png' else None)
    print('wrote fig_air_vs_water.{png,pdf}')
    print(f'\nair/water burst power: {100*tab[:,3].min()/tab[:,5].max():.0f}.. '
          f'range {", ".join(f"{100*a/w:.0f}%" for a, w in zip(tab[:,3], tab[:,5]))}')
    print(f'air/water motion power: {", ".join(f"{100*a/w:.0f}%" for a, w in zip(tab[:,9], tab[:,11]))}')
    print(f'water burst power vs letter law: {", ".join(f"{100*w/Pb_law(f):.0f}%" for f, w in zip(tab[:,0], tab[:,5]))}')


if __name__ == '__main__':
    main()
