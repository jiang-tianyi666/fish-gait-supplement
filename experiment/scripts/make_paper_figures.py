#!/usr/bin/env python
"""
Render the paper's core figures in a self-contained, journal-quality style.

  figure_envelope   : 498 reconstructed windows (speed-CoT), coloured by
                      tail-beat frequency, overlaid with the analytic optimal
                      envelope with and without idle power.  (single column)
  figure_twopanel   : (A) speed-CoT optimal front (idle vs no-idle), with the
                      reconstructed cloud for context;
                      (B) optimal duty cycle vs mean speed.   (double column)
  figure_tanh_calib : (A) terminal speed U_inf(f) with IQR error bars and the
                      peak highlighted; (B) coast time constant tau(f).
                      (double column)

Run with:  ~/miniconda3/envs/data-analysis/bin/python make_paper_figures.py
Data:      outputs/windows_trial0_integerbeat.npz
           outputs/cot_frontier_trial0.npz   cols [Ubar,CoT,f,U_i,U_f,Uinf,duty]
"""
import os as _os
_ROOT = _os.environ.get('FISH_ROOT') or _os.path.dirname(_os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__))))
import os, sys, csv
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, AutoMinorLocator
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import apply_style, PALETTE, panel_label, save

ROOT = _ROOT
OUT  = os.path.join(ROOT, "experiment/outputs")
FITCSV = os.path.join(ROOT, "experiment/burst_only/data/results/fit_parameters.csv")

# IEEE column widths (inches): single ~3.5, double ~7.16; share one height.
W1, W2, H = 3.5, 7.16, 3.05

apply_style(base=8.0)

# ---- load -----------------------------------------------------------------
w = np.load(os.path.join(OUT, "windows_trial0_integerbeat.npz"))
v_w, cot_w, duty_w, freq_w = w["v_mean"], w["cot"], w["duty"], w["freq"]

fr = np.load(os.path.join(OUT, "cot_frontier_trial0.npz"))
idle, noidle = fr["idle"], fr["noidle"]
Ub_i, CoT_i, duty_i = idle[:, 0], idle[:, 1], idle[:, 6]
Ub_n, CoT_n, duty_n = noidle[:, 0], noidle[:, 1], noidle[:, 6]

# ===========================================================================
# Figure 1: predicted envelope vs reconstructed windows  (KILLER FIGURE)
# ===========================================================================
fig, ax = plt.subplots(figsize=(W1, 3.25))

# reconstructed gaits, coloured by tail-beat frequency
sc = ax.scatter(v_w, cot_w, c=freq_w, cmap="viridis", s=15, alpha=0.85,
                linewidths=0.2, edgecolors="white", zorder=2,
                vmin=0.5, vmax=4.0, rasterized=True)

# analytic envelopes
ax.plot(Ub_n, CoT_n, color=PALETTE["blue"], lw=1.5, ls=(0, (5, 2)), zorder=4,
        label=r"Optimal, $P_\mathrm{idle}=0$")
ax.plot(Ub_i, CoT_i, color=PALETTE["vermillion"], lw=2.3, zorder=5,
        label=r"Optimal, with $P_\mathrm{idle}$")

ax.set_xlabel(r"Mean speed  $\bar{U}$  (m s$^{-1}$)")
ax.set_ylabel(r"Cost of transport  (J kg$^{-1}$ m$^{-1}$)")
ax.set_xlim(0, 0.34)
ax.set_ylim(0, 18)
ax.xaxis.set_major_locator(MultipleLocator(0.1))
ax.yaxis.set_major_locator(MultipleLocator(4))

# colour bar keyed to frequency
cb = fig.colorbar(sc, ax=ax, pad=0.025, fraction=0.05, aspect=22)
cb.set_label("Tail-beat freq. (Hz)", labelpad=2)
cb.outline.set_linewidth(0.8)
cb.ax.tick_params(width=0.8, direction="in")

# legend: only the two analytic curves + a generic scatter proxy
proxy = Line2D([], [], marker="o", ls="none", mfc=PALETTE["cloud"],
               mec="white", mew=0.2, ms=4.5, label="Reconstructed gaits (n=498)")
ax.legend(handles=[proxy, ax.lines[1], ax.lines[0]],
          loc="upper right", borderpad=0.4)

fig.tight_layout()
save(fig, "figure_envelope", OUT)
plt.close(fig)

# ===========================================================================
# Figure 2: two-panel optimal front + optimal duty cycle
# ===========================================================================
fig, (axA, axB) = plt.subplots(1, 2, figsize=(W2, H))

# Panel A: fronts, with reconstructed cloud receding behind
axA.scatter(v_w, cot_w, s=9, c=PALETTE["cloud"], alpha=0.55, linewidths=0,
            zorder=1, label="Reconstructed gaits")
axA.fill_between(Ub_i, CoT_n, CoT_i, color=PALETTE["vermillion"], alpha=0.08,
                 lw=0, zorder=2)
axA.plot(Ub_n, CoT_n, color=PALETTE["blue"], lw=1.5, ls=(0, (5, 2)), zorder=4,
         label=r"$P_\mathrm{idle}=0$")
axA.plot(Ub_i, CoT_i, color=PALETTE["vermillion"], lw=2.3, zorder=5,
         label=r"with $P_\mathrm{idle}$")
axA.set_xlabel(r"Mean speed  $\bar{U}$  (m s$^{-1}$)")
axA.set_ylabel(r"Cost of transport  (J kg$^{-1}$ m$^{-1}$)")
axA.set_xlim(0, 0.46)
axA.set_ylim(0, 14)
axA.xaxis.set_major_locator(MultipleLocator(0.1))
axA.yaxis.set_major_locator(MultipleLocator(2))
axA.legend(loc="upper right", borderpad=0.4)

# Panel B: optimal duty cycle
axB.plot(Ub_i, duty_i, color=PALETTE["green"], lw=2.0, zorder=3)
axB.scatter(Ub_i, duty_i, s=26, marker="D", c=PALETTE["green"],
            edgecolors=PALETTE["ink"], linewidths=0.5, zorder=4)
axB.set_xlabel(r"Mean speed  $\bar{U}$  (m s$^{-1}$)")
axB.set_ylabel("Optimal duty cycle  $d^{*}$")
axB.set_xlim(0, 0.46)
axB.set_ylim(0, 0.6)
axB.xaxis.set_major_locator(MultipleLocator(0.1))
axB.yaxis.set_major_locator(MultipleLocator(0.1))
axB.annotate("monotonic rise\n(prediction P2)", xy=(0.40, 0.50),
             xytext=(0.16, 0.50), fontsize=7, ha="left", va="center",
             color=PALETTE["ink"],
             arrowprops=dict(arrowstyle="->", lw=0.8, color=PALETTE["ink"]))

panel_label(axA, "A")
panel_label(axB, "B")
fig.tight_layout(w_pad=2.0)
save(fig, "figure_twopanel", OUT)
plt.close(fig)

# ===========================================================================
# Figure 3: hyperbolic-tangent law calibration  U_inf(f), tau(f)
#   medians per frequency (matching optimize_cot.py) with IQR error bars
# ===========================================================================
Uc, Tc = defaultdict(list), defaultdict(list)
for r in csv.DictReader(open(FITCSV)):
    if int(float(r["trial_id"])) != 0:
        continue
    fv = float(r["freq"])
    Uc[fv].append(float(r["A_vel_Uinf"]))
    Tc[fv].append(float(r["A_vel_tao"]))
fq = np.array(sorted(Uc))
def med_iqr(d):
    m  = np.array([np.median(d[f]) for f in fq])
    lo = np.array([np.percentile(d[f], 25) for f in fq])
    hi = np.array([np.percentile(d[f], 75) for f in fq])
    return m, np.vstack([m - lo, hi - m])
Um, Uerr = med_iqr(Uc)
Tm, Terr = med_iqr(Tc)

fig, (axA, axB) = plt.subplots(1, 2, figsize=(W2, H))

# Panel A: terminal speed
axA.errorbar(fq, Um, yerr=Uerr, fmt="-o", color=PALETTE["blue"], lw=1.5,
             ms=4.5, mfc=PALETTE["blue"], mec=PALETTE["ink"], mew=0.5,
             ecolor=PALETTE["ink"], elinewidth=0.7, capsize=2.2, capthick=0.7,
             zorder=3)
ipk = int(np.argmax(Um))
axA.scatter([fq[ipk]], [Um[ipk]], s=80, marker="D", c=PALETTE["orange"],
            edgecolors=PALETTE["ink"], linewidths=0.7, zorder=5)
axA.annotate(rf"peak {Um[ipk]:.2f} m s$^{{-1}}$" "\n"
             rf"({Um[ipk]/0.41:.2f} BL s$^{{-1}}$)",
             xy=(fq[ipk], Um[ipk]), xytext=(1.05, 0.72),
             fontsize=7, ha="left", va="center", color=PALETTE["ink"],
             arrowprops=dict(arrowstyle="->", lw=0.8, color=PALETTE["ink"],
                             shrinkB=6))
axA.set_xlabel("Tail-beat frequency  (Hz)")
axA.set_ylabel(r"Terminal speed  $U_\infty$  (m s$^{-1}$)")
axA.set_xlim(0, 4.3)
axA.set_ylim(0, 0.8)
axA.xaxis.set_major_locator(MultipleLocator(1))
axA.yaxis.set_major_locator(MultipleLocator(0.2))

# Panel B: coast time constant
axB.errorbar(fq, Tm, yerr=Terr, fmt="-s", color=PALETTE["vermillion"], lw=1.5,
             ms=4.5, mfc=PALETTE["vermillion"], mec=PALETTE["ink"], mew=0.5,
             ecolor=PALETTE["ink"], elinewidth=0.7, capsize=2.2, capthick=0.7,
             zorder=3)
axB.set_xlabel("Tail-beat frequency  (Hz)")
axB.set_ylabel(r"Time constant  $\tau$  (s)")
axB.set_xlim(0, 4.3)
axB.set_ylim(0, 14)
axB.xaxis.set_major_locator(MultipleLocator(1))
axB.yaxis.set_major_locator(MultipleLocator(2))

panel_label(axA, "A")
panel_label(axB, "B")
fig.tight_layout(w_pad=2.0)
save(fig, "figure_tanh_calib", OUT)
plt.close(fig)

print("wrote figure_envelope, figure_twopanel, figure_tanh_calib (pdf+png) to", OUT)
