# Data and code — Reconstructing Intermittent Swimming Gaits from Acceleration Trials for Energy-Efficient Robotic Fish

Companion data and code for the *IEEE Robotics and Automation Letters* (RA-L) paper:

> Tianyi Jiang, Yanwen Liu, and Hongzhou Jiang, "Reconstructing Intermittent Swimming Gaits from Acceleration Trials for Energy-Efficient Robotic Fish," *IEEE Robotics and Automation Letters*, accepted Dec. 2026.

The repository holds the raw experimental records behind the letter and the scripts
that regenerate every figure, table, and reported statistic.

## Quick start

```bash
export FISH_ROOT=$(pwd)
pip install -r requirements.txt
python experiment/scripts/reconstruct_windows.py   # 261 trials -> 498 windows
python experiment/scripts/optimize_cot.py          # analytic speed-CoT envelope
python experiment/scripts/rebuttal_tables.py       # numbers quoted in the response
python experiment/scripts/make_power_cd_figures.py # Table I values
python experiment/scripts/make_r2_figures.py       # Figs. 1, 3, 4, 5 and 6
python experiment/scripts/make_multicycle_paper_figure.py  # Fig. 7
```

Python ≥3.10 with `numpy`, `scipy`, `matplotlib`, `pandas`, `h5py` and
`SciencePlots`. The figures of the current manuscript (`make_r2_figures.py`,
`make_multicycle_paper_figure.py`, style in `r2_style.py`) use Arial and do not
need LaTeX; the older figure scripts render text through LaTeX with the `newtx`
fonts. All scripts resolve paths from
`FISH_ROOT` (default: the repository root).

## Layout

```
experiment/burst_coast/phase_a_grid_20260420/raw_data/
    261 acceleration trials of the primary build (957 g, L = 0.41 m, amplitude
    0.46): 28 frequencies x N = 3-8 burst beats, 2-5 repeats per cell. The
    reconstruction dataset.
experiment/burst_only/data/, experiment/data/
    burst-only trials of the four drive configurations: acceleration-law
    calibration (fit_parameters.csv -> U_inf(f), tau(f)) and Fig. 4.
experiment/raw_data_closed_loop/
    the six closed-loop gaits of Table I, five runs each (see its README).
campaigns/
    multicycle_strategy_compare_*/   four-cycle gait, five repeats (Fig. 7)
    C21_/C23_/T0142_continuous_*/    speed-matched continuous swimming (Fig. 7b)
    R10-2B_time_switch_20260906_v2/  same-speed test, four gaits x 5 (see its README)
    air_vs_water_20260630/           same burst command in air and in water
tau_re_data/tau_data.npz             tau-Re records behind Fig. 5c
experiment/outputs/                  the 498 windows and the envelopes (inputs to Fig. 6)
experiment/scripts/                  analysis and figure scripts (below)
```

## Conventions

- CoT = E/(m·D) in J kg<sup>-1</sup> m<sup>-1</sup>, without g.
- Distance is net travel along the run's principal axis from `position_world`;
  energy is the integral of the raw power channel. `unified_metrics.py` applies
  this to every record.
- A reconstructed window opens on a whole-beat boundary `k/f` and closes when the
  coast returns to the start speed, so both ends match in speed and phase.
- Intermittent-versus-continuous comparisons use converged cycles only (start and
  end speed within 5%).

## Script index

| Letter | Script |
|---|---|
| Figs. 1, 3, 4, 5, 6 | `make_r2_figures.py` (style: `r2_style.py`; per-trial fits of Fig. 4 from `make_collapse_merged_figure.py`; band of Fig. 6 from `make_frontier_band.py`) |
| Fig. 7 | `make_multicycle_paper_figure.py` |
| Table I | `make_power_cd_figures.py` |
| Windows, envelope, idle power | `reconstruct_windows.py`, `optimize_cot.py`, `calibrate_idle_power.py` |

| Author's response | Script |
|---|---|
| same-speed test (R10-2), cost comparison (R10-3), savings (R10-1) | `rebuttal_tables.py` (sections A, D, B) |
| air versus water (R9-2) | `make_air_vs_water_figure.py` |

The remaining `make_*.py` scripts draw the figures of the earlier revisions and
diagnostic views of the same data.
