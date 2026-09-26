# Supplementary material — Reconstructing Intermittent Swimming Gaits from Acceleration Trials

Anonymous supplement to an IEEE RA-L submission under double-anonymous review.

**Start with [`SUPPLEMENTARY_GUIDE.pdf`](SUPPLEMENTARY_GUIDE.pdf).** It is the
reader's guide to everything here: which file answers which reviewer question,
what each dataset and campaign is, the data-reduction conventions, and how every
number in the letter and in the author's response is regenerated. Read it first,
then [`EXTENDED_MATERIAL.pdf`](EXTENDED_MATERIAL.pdf) — the complete companion
to the letter: the method worked through on the data (one raw trial; the
reconstruction on it, measured against the model; designing a gait for a target
speed and the predicted vs measured waveform; the full time histories of the
sustained runs; continuous swimming at the same speed) plus everything written
for the letter and removed only for length (nomenclature, the reconstruction
algorithm, the eight-panel data collapse, the six single-cycle gaits, the fuller
description of the two robot designs) — then `derivation/derivation.pdf` for the
full derivation; the rest is data and code.

Everything the letter could not fit inside the page limit: the full derivation,
the symbol table, the calibration records, the replay archives from the
validation campaigns, and the analysis code that regenerates every number and
every figure in the letter and in the author's response.

## Quick start

```bash
export FISH_ROOT=$(pwd)
python experiment/scripts/rebuttal_tables.py     # every number in the response
python experiment/scripts/optimize_cot.py        # analytic speed-CoT envelope
python experiment/scripts/make_paper_figures.py  # Fig. 6 of the letter
python experiment/scripts/make_extended_material_figures.py  # Figs. S1-S6 (extended material)
python experiment/scripts/make_collapse_figures.py   # Fig. S7 (extended material)
python experiment/scripts/make_sc_panels_R.py        # Fig. S8 (extended material)
```

Requires Python ≥3.10 with `numpy`, `scipy`, `matplotlib`, `pandas`, `h5py`
and `SciencePlots` (the `make_*.py` figure scripts use its `science`/`ieee`
style; `pip install -r requirements.txt` installs all six). The figure scripts
additionally need a LaTeX installation with the `newtx` fonts, because the
`ieee` style renders text through LaTeX; `rebuttal_tables.py` needs none of this.
All scripts resolve paths from `FISH_ROOT`, defaulting to the repository root, so
no path editing is needed.

## Layout

```
SUPPLEMENTARY_GUIDE.pdf            START HERE: reader's guide (question -> file map,
                                   campaigns, conventions, reproduction, figure index)
EXTENDED_MATERIAL.pdf              Part A: the method worked through on the data
                                   (raw trial -> reconstruction -> gait design ->
                                   sustained execution -> continuous comparison);
                                   Part B: everything cut from the letter for length
                                   (nomenclature, Algorithm 2, eight-panel data
                                   collapse, six single-cycle gaits + table, robot
                                   designs)

derivation/
  derivation.pdf                   full derivation: assumptions A1-A4, burst tanh
                                   law, quadratic-drag coast, cycle concatenation,
                                   CoT with idle power, drag ratio
  symbols.md                       complete symbol table (Reviewer 7)
  inputs_outputs.md                what a trial records, what the robot takes in,
                                   what the model takes in and returns, and what
                                   (nothing) is purely theoretical (Reviewer 7)

experiment/scripts/
  unified_metrics.py               THE data-reduction convention. Distance is net
                                   travel along the run's principal axis taken
                                   from position_world; energy is the integral of
                                   the RAW power channel. Every table and figure
                                   below goes through this module.
  rebuttal_tables.py               regenerates every number quoted in the author's
                                   response, from the raw records
  reconstruct_windows.py           integer-beat window extraction -> 498 windows
  optimize_cot.py                  analytic optimal envelope, with and without
                                   idle power
  calibrate_idle_power.py          P_idle = 0.656 W from 249 trials
  make_*.py                        one script per figure in the letter, in the
                                   extended material and in the author's
                                   response (index below)
  servo_efficiency_routeA.py       air-vs-water burst-energy decomposition
                                   (used by make_air_vs_water_figure.py)
  figstyle.py                      shared matplotlib style

experiment/burst_coast/phase_a_grid_20260420/raw_data/
  261 acceleration trials of the primary build (957 g, L = 0.41 m) on the
  frequency x burst-cycle-count grid. This is the reconstruction dataset.

experiment/burst_only/data/, experiment/data/
  burst-only trials for the four drive configurations, used for the acceleration
  law calibration and the data-collapse figure. fit_parameters.csv holds the
  per-trial tanh fits from which U_inf(f) and tau(f) are taken.

experiment/raw_data_closed_loop/
  the six closed-loop intermittent gaits run from the optimizer set-points,
  five runs per gait (Table I, Fig. 6)

campaigns/
  R10-2B_time_switch_20260906_v2/  same-speed neighbourhood, four gaits x 5 repeats
  multicycle_strategy_compare_*/   multi-cycle replays, four consecutive cycles
  C21_/C23_/T0142_continuous_*/    speed-matched continuous baselines
  r10_2_fixed_replay_*/            fixed-timing replay archive
  air_vs_water_20260630/           same burst command, robot held in air and
                                   held stationary in water,
                                   five frequencies x 3 repeats (R9-2)

tau_re_data/tau_data.npz                tau-Re records behind the C_D-Re panel
```

## Conventions worth knowing before reading the code

- **CoT = E/(m·D)**, J kg<sup>-1</sup> m<sup>-1</sup>, **without g**.
- **Distance** is net axial travel along the run's principal axis, from
  `position_world`. A finite-difference speed integral over-reads by ≈10% on
  intermittent records; `unified_metrics.py` exists to keep every archive on one
  definition.
- **Power** is the raw channel, not `filtered_power`. The latter is a causal lag
  filter, which moves energy across the boundaries of a finite window.
- **Only converged cycles** enter the intermittent-versus-continuous comparison
  (start/end speed closing within 5%). A whole multi-cycle window mixes the
  startup cycle with the final cycle truncated by the end of the usable straight,
  and understates the intermittent gait.
- **Integer-beat lattice**: a window opens on a whole-beat boundary `k/f` and
  closes when the coast decays back to the start speed, so both endpoints match
  in speed and in oscillation phase. Phase closure is what makes the admissible
  set discrete.

## Reproducing the figures

| Letter | Script |
|---|---|
| Fig. 1 concept | `make_concept_figure.py` |
| Fig. 2 platform (a, b) | photographs, not generated; full three-panel version with the tank/camera arrangement is Fig. S9 of `EXTENDED_MATERIAL.pdf` |
| Fig. 3 characterization (a–d) and its shared key `fig_char_legend` | `make_fish_grid_figures.py` |
| Fig. 4 data collapse | `make_collapse_merged_figure.py` |
| Fig. 5 power / C_D–Re (symbols as in Fig. 3) / duty | `make_power_cd_figures.py` |
| (two-panel τ–Re / C_D–Re variant with the fifth, large-amplitude configuration; not in the letter) | `make_cd_re_figure.py` |
| Fig. 6 envelope vs windows | `make_paper_figures.py` |
| Fig. 7 multi-cycle validation | `make_multicycle_paper_figure.py` |

### Figures in `EXTENDED_MATERIAL.pdf` (cut from the letter for length)

| Extended | Script |
|---|---|
| Figs. S1–S6 one raw trial; reconstruction on it vs model; gait design for 0.20 m/s; multi-cycle full records and one full run per closed-loop gait; continuous vs intermittent | `make_extended_material_figures.py` |
| Fig. S7 per-configuration data collapse, eight panels (Fig. 4 of the first submission) | `make_collapse_figures.py` |
| Fig. S8 six single-cycle closed-loop gaits | `make_sc_panels_R.py` |

### Figures in the author's response

| Response | Script |
|---|---|
| Fig. R1 intermittent vs continuous, every converged measurement | `make_int_vs_cont_raw_figure.py` |
| Fig. R2 same-speed neighbourhood, scatter, and all four analysis cuts | `make_r102b_result_figure.py` |
| Fig. R3 how the optimal envelope is built (per-frequency curves, lower envelope, inter-trial band) | `make_envelope_construction_figure.py` |
| Fig. R4 sensitivity of CoT to actuator vs hydrodynamic inputs; battery-to-water efficiency | `make_cot_sensitivity_figure.py` |
| Fig. R5 same burst command, robot held in air vs held stationary in water | `make_air_vs_water_figure.py` |

`make_convention_audit_figure.py` produces the supporting figure for the
data-reduction correction, and `make_frontier_band.py` regenerates the
inter-trial band drawn in Fig. 6 of the letter.
