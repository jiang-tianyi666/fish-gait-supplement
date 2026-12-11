#!/usr/bin/env python
"""Figures 1, 3, 4, 5 and 6 of the second RA-L revision (26-6088), one file each.

    fig_concept_r2   Fig. 1  grid of trials -> one trial cut into windows ->
                             periodic gait -> CoT of every window vs envelope
    fig_char_r2      Fig. 3  U_inf, stride, tau, trial CoT of the four builds
    fig_collapse_r2  Fig. 4  data collapse onto tanh and ln cosh
    fig_results_r2   Fig. 5  burst power, idle power, C_D-Re, optimal duty cycle
    fig_envelope_r2  Fig. 6  envelope (lower envelope of per-frequency curves)
                             vs the 498 windows and the closed-loop gaits

Every figure is drawn at its printed width (column width unless stated) and is
included without scaling, so the type sizes in r2_style are the printed sizes.
Fig. 7 is make_multicycle_paper_figure.py.
"""
import os, sys, glob, pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, Patch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r2_style as S
import optimize_cot as oc
from make_power_cd_figures import measured_points, CSV, GRID, TIAN

S.apply()
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, 'experiment', 'outputs')
WIN = np.load(os.path.join(OUT, 'windows_trial0_integerbeat.npz'), allow_pickle=True)
FRONT = np.load(os.path.join(OUT, 'cot_frontier_trial0.npz'))
BAND = np.load(os.path.join(OUT, 'cot_frontier_band.npz'))
NU, RHO, RE_C = 1e-6, 1000.0, 1.5e5
PLAT = {0.38: (0.78958, 0.0644992), 0.41: (0.95716, 0.0690513)}   # m (kg), A (m^2)
CU = r'($\mathregular{m\ s^{-1}}$)'
COT = r'CoT ($\mathregular{J\ kg^{-1}\ m^{-1}}$)'


# ----------------------------------------------------------------- helpers --
def per_frequency_curves(ubars):
    """CoT-speed curve of each calibrated frequency (minimum over U_f)."""
    out = {}
    for p in oc.load_freq_params():
        fr = oc.optimal_frontier(ubars, oc.PCOAST, params=[p])
        if fr:
            a = np.array(fr)
            out[p[0]] = (a[:, 0], a[:, 1])
    return out


def tau_sets():
    d = np.load(TIAN)
    for pre, L, key in S.TAU_SETS:
        fk = pre + '__freq' if pre + '__freq' in d.files else pre + '__startup_freq'
        yield key, L, dict(f=np.asarray(d[fk], float), U=np.asarray(d[pre + '__B_Uinf'], float),
                           tau=np.asarray(d[pre + '__B_tao'], float),
                           cot=np.asarray(d[pre + '__cot'], float))


def cfg_scatter(ax, key, x, y, **kw):
    c, mk, _ = S.CFG[key]
    primary = key == 'lyw3'
    ax.plot(x, y, mk, ls='none', ms=kw.pop('ms', 3.0), mew=0.6, mec=c,
            mfc='none', zorder=4 if primary else 3, **kw)


def cfg_legend(ax, **kw):
    h = [Line2D([], [], ls='none', marker=S.CFG[k][1], mec=S.CFG[k][0],
                mfc='none', mew=0.6, ms=3.2,
                label=S.CFG[k][2]) for k in S.CFG]
    return ax.legend(handles=h, **kw)


# ------------------------------------------------------------------ Fig. 1 --
def fig_concept():
    TR = 'trial_0146.npz'                       # f = 2.5 Hz, N = 8: eight windows
    K_SHOW = 5                                  # window drawn as the example
    d = np.load(os.path.join(GRID, TR), allow_pickle=True)
    t, v, P = d['t'], d['vx'], d['P']
    f, N = float(d['freq']), int(d['n_burst'])
    m = WIN['trial'] == TR
    wk = {int(k): (t1, t2, ui) for k, t1, t2, ui in
          zip(WIN['k'][m], WIN['t1'][m], WIN['t2'][m], WIN['U_i'][m])}
    be = float(WIN['burst_end'][m][0])
    t1, t2, ui = wk[K_SHOW]
    uf = float(np.interp(be, t, v))

    fig = plt.figure(figsize=(S.COL_W, 2.88))
    gs = fig.add_gridspec(2, 2, width_ratios=[0.8, 1.55], height_ratios=[1, 1],
                          left=0.13, right=0.985, top=0.945, bottom=0.125,
                          wspace=0.42, hspace=0.38)
    gb = gs[0, 1].subgridspec(2, 1, height_ratios=[1.7, 1], hspace=0.12)
    gc = gs[1, 0:1].subgridspec(1, 1)
    axA = fig.add_subplot(gs[0, 0])
    axB, axBp = fig.add_subplot(gb[0]), fig.add_subplot(gb[1])
    gcc = gs[1, :].subgridspec(1, 2, width_ratios=[1.55, 0.8], wspace=0.42)
    gc2 = gcc[0].subgridspec(2, 1, height_ratios=[1.7, 1], hspace=0.12)
    axC, axCp = fig.add_subplot(gc2[0]), fig.add_subplot(gc2[1])
    axD = fig.add_subplot(gcc[1])

    # (a) the grid of acceleration trials
    cells = {}
    for fn in sorted(os.listdir(GRID)):
        if fn.endswith('.npz'):
            dd = np.load(os.path.join(GRID, fn), allow_pickle=True)
            if str(dd['final_status']) == 'success':
                key = (round(float(dd['freq']), 2), int(dd['n_burst']))
                cells[key] = cells.get(key, 0) + 1
    ff = np.array([k[0] for k in cells]); nn = np.array([k[1] for k in cells])
    cc = np.array(list(cells.values()))
    axA.scatter(ff, nn, s=2 + 2.5 * cc, c='0.55', lw=0, zorder=2)
    axA.scatter([f], [N], s=40, facecolor='none', edgecolor=BURST_EDGE, lw=1.1, zorder=3)
    axA.set_xlabel(r'$f$ (Hz)'); axA.set_ylabel(r'Burst length $N$ (beats)')
    axA.set_xlim(0.2, 4.2); axA.set_ylim(2.4, 8.7); axA.set_yticks(range(3, 9))
    S.letter(axA, 'a', x=-0.40, y=1.02)

    # (b) one trial, all start beats, the example window shaded
    tmax = t2 + 0.25
    for ax in (axB, axBp):
        ax.axvspan(t1, be, color=S.BURST, alpha=0.22, lw=0, zorder=0)
        ax.axvspan(be, t2, color=S.COAST, alpha=0.22, lw=0, zorder=0)
        for k in range(N + 1):
            ax.axvline(k / f, color='0.85', lw=0.4, zorder=0)
    axB.plot(t, v, color=S.SPEED, lw=1.0, zorder=3)
    for k, (a, b, u) in wk.items():
        axB.plot([a, b], [u, u], color='0.55' if k != K_SHOW else 'k', lw=0.45 if k != K_SHOW else 0.8,
                 ls=(0, (2, 1.5)) if k != K_SHOW else '-', zorder=2)
        axB.plot(a, u, 'o', ms=2.2, color='0.3' if k != K_SHOW else 'k', zorder=4)
    axB.annotate(r'$U_i$', (t1, ui), xytext=(-2, 3), textcoords='offset points', ha='right', fontsize=7)
    axB.annotate(r'$U_f$', (be, uf), xytext=(5, -1), textcoords='offset points', ha='left', va='top', fontsize=7)
    axB.set_ylabel(r'$U$ ' + CU)
    axB.set_xlim(0, tmax); axB.set_ylim(0, 0.42); axB.set_xticklabels([])
    axB.text(0.5 * (t1 + be), 0.415, 'burst', ha='center', va='top', fontsize=6.5, color='#9a6a00')
    axB.text(0.5 * (be + t2), 0.415, 'coast', ha='center', va='top', fontsize=6.5, color='#1f6f99')
    axBp.plot(t, P, color=S.POWER, lw=0.6, zorder=3)
    axBp.set_ylabel(r'$P$ (W)'); axBp.set_xlabel('Time (s)')
    axBp.set_xlim(0, tmax); axBp.set_ylim(0, 6.2); axBp.set_yticks([0, 3, 6])
    S.letter(axB, 'b', x=-0.22, y=1.02)

    # (c) the example window repeated: one period of a periodic gait
    mw = (t >= t1) & (t <= t2)
    tw, vw, pw = t[mw] - t1, v[mw], P[mw]
    T = t2 - t1
    for j in range(3):
        for ax in (axC, axCp):
            ax.axvspan(j * T, j * T + (be - t1), color=S.BURST, alpha=0.22, lw=0, zorder=0)
            ax.axvspan(j * T + (be - t1), (j + 1) * T, color=S.COAST, alpha=0.22, lw=0, zorder=0)
        axC.plot(tw + j * T, vw, color=S.SPEED, lw=1.0)
        axCp.plot(tw + j * T, pw, color=S.POWER, lw=0.6)
    pb = pw[tw <= be - t1].mean()
    pi = np.median(pw[tw >= be - t1 + 0.5])
    axCp.plot([0, be - t1], [pb, pb], color='k', lw=0.7, ls=(0, (2, 1)))
    axCp.text(be - t1 + 0.06, pb, r'$\bar P_b$', fontsize=7, va='center')
    axCp.text(2 * T + 0.5 * (be - t1 + T), pi + 0.35, r'$P_{\mathrm{idle}}$', fontsize=7, ha='center', va='bottom')
    axC.annotate('', xy=(T, 0.365), xytext=(0, 0.365),
                 arrowprops=dict(arrowstyle='<->', lw=0.6, shrinkA=0, shrinkB=0))
    axC.text(T / 2, 0.37, 'one period', ha='center', va='bottom', fontsize=6.5)
    axC.set_ylabel(r'$U$ ' + CU); axC.set_xticklabels([])
    axC.set_xlim(0, 3 * T); axC.set_ylim(0.15, 0.415)
    axCp.set_ylabel(r'$P$ (W)'); axCp.set_xlabel('Time in gait (s)')
    axCp.set_xlim(0, 3 * T); axCp.set_ylim(0, 6.2); axCp.set_yticks([0, 3, 6])
    S.letter(axC, 'c', x=-0.20, y=1.02)

    # (d) every window against the envelope
    axD.scatter(WIN['v_mean'], WIN['cot'], s=2.5, c='0.7', lw=0, rasterized=True, zorder=1)
    axD.scatter(WIN['v_mean'][m], WIN['cot'][m], s=7, c=S.BURST, lw=0, zorder=3)
    km = m & (WIN['k'] == K_SHOW)
    axD.scatter(WIN['v_mean'][km], WIN['cot'][km], s=22, facecolor='none',
                edgecolor='k', lw=0.8, zorder=4)
    fi = FRONT['idle']
    m_in = fi[:, 0] <= 0.325
    m_ex = fi[:, 0] >= 0.315
    axD.plot(fi[m_in, 0], fi[m_in, 1], color=S.MODEL, lw=1.2, zorder=2)
    axD.plot(fi[m_ex, 0], fi[m_ex, 1], color=S.MODEL, lw=1.4, ls=':', zorder=2)
    axD.set_xlabel(r'$\bar U$ ' + CU); axD.set_ylabel(COT, labelpad=1)
    axD.set_xlim(0, 0.45); axD.set_ylim(0, 14); axD.set_xticks([0, 0.2, 0.4]); axD.set_yticks([0, 5, 10])
    axD.annotate('envelope', xy=(0.12, 6.75), xytext=(0.035, 2.0), fontsize=6.5,
                 arrowprops=dict(arrowstyle='-', lw=0.5))
    S.letter(axD, 'd', x=-0.40, y=1.02)

    # arrows between panels: chosen trial -> its record -> repeated gait
    kw = dict(arrowstyle='-|>', lw=0.7, color='0.25', mutation_scale=7)
    fig.add_artist(ConnectionPatch((f + 0.25, N), (0.15, 0.30), 'data', 'data',
                                   axesA=axA, axesB=axB, connectionstyle='arc3,rad=-0.2', **kw))
    S.save(fig, OUT, 'fig_concept_r2')


BURST_EDGE = '#B8860B'


# ------------------------------------------------------------------ Fig. 3 --
def fig_char():
    fig, axs = plt.subplots(2, 2, figsize=(S.COL_W, 2.8))
    fig.subplots_adjust(left=0.115, right=0.985, top=0.94, bottom=0.12, wspace=0.42, hspace=0.62)
    (a, b), (c, dd) = axs
    for key, L, s in tau_sets():
        cfg_scatter(a, key, s['f'], s['U'])
        cfg_scatter(b, key, s['f'], s['U'] / s['f'])
        cfg_scatter(c, key, s['U'] * L / NU, s['tau'])
        cfg_scatter(dd, key, s['f'], s['cot'])
    a.set_ylabel(r'$U_\infty$ ' + CU); b.set_ylabel(r'$U_\infty/f$ (m)')
    c.set_ylabel(r'$\tau$ (s)'); dd.set_ylabel(COT)
    for ax in (a, b, dd):
        ax.set_xlabel(r'Tail-beat frequency $f$ (Hz)'); ax.set_xlim(0, 4.3)
    c.set_xlabel(r'Reynolds number $\mathrm{Re}=U_\infty L/\nu$'); c.set_xscale('log')
    c.set_xticks([3e4, 1e5, 3e5]); c.set_xticklabels([r'$3\times10^4$', r'$10^5$', r'$3\times10^5$']); c.minorticks_off()
    for ax, s in zip((a, b, c, dd), 'abcd'):
        S.letter(ax, s)
    cfg_legend(dd, loc='upper center', fontsize=5.8, handletextpad=0.15, labelspacing=0.15,
               borderaxespad=0.3)
    dd.set_ylim(5, 52)
    S.save(fig, OUT, 'fig_char_r2')


# ------------------------------------------------------------------ Fig. 4 --
def fig_collapse():
    cache = os.path.join(OUT, '_collapse_cache.pkl')
    if not os.path.exists(cache):     # per-trial tanh fits, written by this script
        import runpy
        runpy.run_path(os.path.join(HERE, 'make_collapse_merged_figure.py'))
        S.apply()
    D = pickle.load(open(cache, 'rb'))
    fig, (a, b) = plt.subplots(1, 2, figsize=(S.COL_W, 1.55))
    fig.subplots_adjust(left=0.13, right=0.985, top=0.88, bottom=0.25, wspace=0.42)
    x = np.linspace(-0.5, 4.2, 200)
    for key in ('lyw4', 'micro', 'yipin', 'lyw3'):
        col = S.CFG[key][0]
        for tcom, Vf, Tf, (U0, tau, t0, s0) in D[key]['rows']:
            xx = (tcom - t0) / tau
            a.scatter(xx, Vf / U0, s=0.5, color=col, alpha=0.18, lw=0, rasterized=True)
            b.scatter(xx, (Tf - s0) / (U0 * tau), s=0.5, color=col, alpha=0.18, lw=0, rasterized=True)
    a.plot(x, np.tanh(np.clip(x, 0, None)), 'k', lw=1.1)
    b.plot(x, np.log(np.cosh(np.clip(x, 0, None))), 'k', lw=1.1)
    a.set_ylabel(r'$U/U_\infty$'); b.set_ylabel(r'$(s-s_0)/(U_\infty\tau)$')
    for ax in (a, b):
        ax.set_xlabel(r'$x=(t-t_0)/\tau$'); ax.set_xlim(-0.5, 4.2)
    a.set_ylim(-0.05, 1.25); b.set_ylim(-0.3, 3.6)
    a.text(3.9, 0.55, r'$\tanh x$', ha='right', fontsize=7)
    b.text(2.6, 1.2, r'$\ln\cosh x$', ha='left', fontsize=7)
    n = {k: len(D[k]['rows']) for k in S.CFG}
    short = {'micro': 'cable, micro', 'yipin': 'cable, Yipin',
             'lyw3': '3-joint direct', 'lyw4': '4-joint direct'}
    h = [Line2D([], [], ls='none', marker='o', ms=3, color=S.CFG[k][0],
                label=f'{short[k]} ({n[k]})') for k in S.CFG]
    b.legend(handles=h, loc='upper left', fontsize=6.0, handletextpad=0.1,
             borderaxespad=0.15, frameon=False, labelspacing=0.18)
    S.letter(a, 'a', x=-0.30); S.letter(b, 'b', x=-0.30)
    S.save(fig, OUT, 'fig_collapse_r2')


# ------------------------------------------------------------------ Fig. 5 --
def fig_results():
    fig, axs = plt.subplots(1, 4, figsize=(S.TEXT_W, 1.6))
    fig.subplots_adjust(left=0.055, right=0.99, top=0.87, bottom=0.25, wspace=0.40)
    a, b, c, dd = axs

    # (a) burst power
    df = pd.read_csv(CSV)
    g = df[df['trial_id'] == 0].dropna(subset=['freq', 'P_mean'])
    f, P = g['freq'].to_numpy(float), g['P_mean'].to_numpy(float)
    k1, k0 = np.polyfit(f, P, 1)
    xx = np.linspace(0, 4.3, 50)
    a.plot(f, P, 'o', ms=3, mfc='none', mec=S.CFG['lyw3'][0], mew=0.6, ls='none')
    a.plot(xx, k0 + k1 * xx, 'k', lw=0.9)
    a.text(0.25, 4.1, rf'$\bar P_b={k0:.3f}+{k1:.3f}f$', fontsize=6.5)
    a.set_xlabel(r'Tail-beat frequency $f$ (Hz)'); a.set_ylabel(r'$\bar P_b$ (W)'); a.set_xlim(0, 4.3); a.set_ylim(0.8, 4.8)

    # (b) idle power, per-trial median from 1 s after the burst
    rows = []
    for fn in sorted(os.listdir(GRID)):
        if not fn.endswith('.npz'):
            continue
        d = np.load(os.path.join(GRID, fn), allow_pickle=True)
        if str(d['final_status']) != 'success':
            continue
        t, Pw = d['t'], d['P']
        be, te = float(d['burst_end_timestamp']), float(d['trial_end'])
        s = Pw[(t >= be + 1.0) & (t <= te)]
        if len(s) > 3:
            rows.append((float(d['freq']), np.median(s)))
    rows = np.array(rows)
    med = np.median(rows[:, 1])
    b.plot(rows[:, 0], rows[:, 1], 'o', ms=2.5, mfc='white', mec=S.CFG['lyw3'][0], mew=0.6, ls='none')
    b.axhline(med, color='k', lw=0.9)
    b.text(4.2, med + 0.08, rf'median ${med:.3f}$ W', ha='right', va='bottom', fontsize=6.5)
    b.set_xlabel(r'Tail-beat frequency $f$ (Hz)'); b.set_ylabel(r'$P_{\mathrm{idle}}$ (W)'); b.set_xlim(0, 4.3); b.set_ylim(0, 1.0); b.set_yticks([0, 0.5, 1.0])

    # (c) effective drag coefficient of the four builds
    Re_all, Cd_all = [], []
    for key, L, s in tau_sets():
        mm, A = PLAT[L]
        Re, Cd = s['U'] * L / NU, 2 * mm / (RHO * A * s['U'] * s['tau'])
        cfg_scatter(c, key, Re, Cd, ms=2.6)
        Re_all.append(Re); Cd_all.append(Cd)
    Re_all, Cd_all = np.concatenate(Re_all), np.concatenate(Cd_all)
    c.axvspan(RE_C * 0.85, RE_C * 1.15, color='0.88', lw=0, zorder=0)
    for i, sel in enumerate((Re_all < RE_C, Re_all >= RE_C)):
        p = np.polyfit(np.log10(Re_all[sel]), np.log10(Cd_all[sel]), 1)
        x2 = np.array([Re_all[sel].min(), Re_all[sel].max()])
        c.plot(x2, 10 ** p[1] * x2 ** p[0], 'k', lw=1.1, zorder=5)
        c.text(*((0.04, 0.37) if i == 0 else (0.97, 0.94)), rf'$\propto \mathrm{{Re}}^{{{p[0]:.1f}}}$',
               transform=c.transAxes, fontsize=6.2, ha='left' if i == 0 else 'right',
               va='center' if i == 0 else 'top')
    c.axhline(oc.CDC, color='k', lw=0.6, ls=(0, (3, 2)))
    c.set_xscale('log'); c.set_yscale('log')
    c.set_xlabel(r'Reynolds number $\mathrm{Re}=U_\infty L/\nu$'); c.set_ylabel(r'$C_D$')
    c.text(2.45e4, oc.CDC * 1.05, r'$C_{d,c}$', ha='left', va='bottom', fontsize=6.2)
    c.text(RE_C, 1.0, r'$\mathrm{Re}_c$', transform=c.get_xaxis_transform(), ha='center', va='bottom', fontsize=6.5)
    c.set_xticks([3e4, 1e5, 3e5]); c.set_xticklabels([r'$3\times10^4$', r'$10^5$', r'$3\times10^5$'])
    c.xaxis.set_minor_formatter(plt.NullFormatter())
    c.set_ylim(1.5e-3, 5.6e-2)
    short = {'micro': 'cable, micro', 'yipin': 'cable, Yipin',
             'lyw3': '3-joint direct', 'lyw4': '4-joint direct'}
    hc = [Line2D([], [], ls='none', marker=S.CFG[k][1], mec=S.CFG[k][0],
                 mfc='none', mew=0.6, ms=3.2, label=short[k]) for k in S.CFG]
    c.legend(handles=hc, loc='lower left', ncol=2, fontsize=6.0, handletextpad=0.05,
             labelspacing=0.12, columnspacing=0.25, borderaxespad=0.12, handlelength=0.75, frameon=False)

    # (d) optimal duty cycle, shaded by the optimal frequency
    fi = FRONT['idle']
    Ub, duty, fs = fi[:, 0], fi[:, 6], fi[:, 2]
    sw = 0.5 * (Ub[np.argmax(fs < 2.6) - 1] + Ub[np.argmax(fs < 2.6)])
    dd.axvspan(0, sw, color='0.93', lw=0, zorder=0)
    dd.axvline(0.32, color='0.55', lw=0.6, ls=':', zorder=1)
    dd.text(0.5 * sw, 0.56, r'$f^*=2.7$ Hz', ha='center', fontsize=6.5)
    dd.text(0.5 * (sw + 0.46), 0.56, r'$f^*=2.4$ Hz', ha='center', fontsize=6.5)
    dd.text(0.325, 0.04, 'extrap.', ha='left', va='bottom', fontsize=5.8, color='0.4')
    m_in = Ub <= 0.325
    m_ex = Ub >= 0.315
    dd.plot(Ub[m_in], duty[m_in], '-', color='k', lw=1.1)
    dd.plot(Ub[m_in], duty[m_in], 'o', ms=2.4, color='k')
    dd.plot(Ub[m_ex], duty[m_ex], ':', color='k', lw=1.2)
    dd.plot(Ub[Ub > 0.325], duty[Ub > 0.325], 'o', ms=2.4, mfc='white', mec='k', mew=0.6)
    dd.set_xlabel(r'Mean speed $\bar U$ ' + CU); dd.set_ylabel(r'Optimal duty cycle $\delta^*$')
    dd.set_xlim(0, 0.46); dd.set_ylim(0, 0.65)
    for ax, s in zip((a, b, c, dd), 'abcd'):
        S.letter(ax, s, x=-0.30, y=1.04)
    S.save(fig, OUT, 'fig_results_r2')


# ------------------------------------------------------------------ Fig. 6 --
def fig_envelope():
    """Modelled on Floryan, Van Buren & Smits, PNAS 2019, Fig. 3: a family of
    model curves in one hue graded by the parameter (here f), the data as small
    dots of one colour, an arrow naming the direction of the parameter, boxed
    axes.  The optimal envelope is the lower envelope of the family."""
    import matplotlib as mpl
    fig, ax = plt.subplots(figsize=(S.COL_W, 2.1))
    fig.subplots_adjust(left=0.115, right=0.975, top=0.97, bottom=0.18)
    ub = np.linspace(0.05, 0.44, 80)
    curves = per_frequency_curves(ub)
    fq = sorted(curves)
    cmap = mpl.colormaps['Blues']
    col = {f: cmap(0.30 + 0.65 * i / (len(fq) - 1)) for i, f in enumerate(fq)}
    ax.fill_between(BAND['Ubar'], BAND['lo'], BAND['hi'], color='0.85', lw=0, zorder=1)
    ax.axvline(0.32, color='0.55', lw=0.6, ls=':', zorder=1)
    ax.scatter(WIN['v_mean'], WIN['cot'], s=2.2, color='0.45', lw=0, zorder=2, rasterized=True)
    for f in fq:
        u, cv = curves[f]
        ax.plot(u, cv, color=col[f], lw=0.8, zorder=3)
    fi, fn = FRONT['idle'], FRONT['noidle']
    k_in = fi[:, 0] <= 0.325
    k_ex = fi[:, 0] >= 0.315
    ax.plot(fi[k_in, 0], fi[k_in, 1], color='k', lw=1.4, zorder=4)
    ax.plot(fi[k_ex, 0], fi[k_ex, 1], color='k', lw=1.6, ls=':', zorder=4)
    ax.plot(fn[:, 0], fn[:, 1], color='k', lw=0.9, ls='--', zorder=4)
    mp, mm = measured_points()
    ax.plot(mp[:, 0], mp[:, 1], '*', ms=3.2, mfc='none', mec='r', mew=0.5, zorder=5)
    ax.plot(mm[:, 0], mm[:, 1], '*', ms=6.5, mfc='r', mec='k', mew=0.4, zorder=6)
    j = np.argmax(fi[:, 2] < 2.6)
    usw = 0.5 * (fi[j - 1, 0] + fi[j, 0]); csw = np.interp(usw, fi[:, 0], fi[:, 1])
    ax.plot(usw, csw, 'o', ms=3.6, mfc='white', mec='k', mew=0.7, zorder=7)
    ax.annotate(r'$f^*$ switches from $2.7$ to $2.4$ Hz', xy=(usw, csw), xytext=(0.085, 3.45),
                ha='left', va='center', fontsize=6.2,
                arrowprops=dict(arrowstyle='-', lw=0.5, color='k', shrinkB=2.5))
    ax.text(0.44, 3.2, r'$P_{\mathrm{idle}}=0$', fontsize=6.2, ha='right', va='top')
    ax.set_xlabel(r'Mean speed $\bar U$ ($\mathregular{m\ s^{-1}}$)')
    ax.set_ylabel(r'CoT ($\mathregular{J\ kg^{-1}\ m^{-1}}$)')
    ax.set_xlim(0.03, 0.45); ax.set_ylim(0, 16)
    h = [Line2D([], [], color='k', lw=1.4, label=r'optimal envelope ($\bar U\leq 0.32$)'),
         Line2D([], [], color='k', lw=1.6, ls=':', label=r'extrapolated ($\bar U>0.32$)'),
         Line2D([], [], color=cmap(0.6), lw=0.8, label=r'single frequency, $0.5$–$4$ Hz'),
         Patch(facecolor='0.85', label='IQR of burst power'),
         Line2D([], [], ls='none', marker='o', ms=1.8, color='0.45', label='windows ($n=498$)'),
         Line2D([], [], ls='none', marker='*', ms=3.2, mfc='none', mec='r', mew=0.5, label='closed-loop runs'),
         Line2D([], [], ls='none', marker='*', ms=6, mfc='r', mec='k', mew=0.4, label='closed-loop means')]
    ax.legend(handles=h, loc='upper right', frameon=False, fontsize=6.0)
    S.save(fig, OUT, 'fig_envelope_r2')


if __name__ == '__main__':
    which = sys.argv[1:] or ['concept', 'char', 'collapse', 'results', 'envelope']
    for w in which:
        globals()['fig_' + w]()
