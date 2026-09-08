# What is recorded, what the robot takes, what the model takes

Reviewer 7 asked for "a clear statement of what experimental data is collected,
what the inputs and outputs for the model are, and what the inputs and outputs to
the robotic fish are", and separately for a statement of "what is directly
recorded from experimental trials, what is calculated using the experimental fits
in conjunction with the mathematical model, and what (if anything) is purely
theoretical". Sec. II-C of the letter states this in brief; the full breakdown is
here.

## 1. Directly recorded, per trial

Only two instruments run during a trial. Everything else in the letter is derived
from these two records.

| Channel | Source | Rate | Stored as |
|---|---|---|---|
| planar position of two markers on the back | overhead camera, 1080p | 60 fps | `position_world` |
| bus current and voltage | onboard INA226 | 100 Hz (30 Hz on some replays) | `power` (raw) |
| commanded tail waveform | controller log | per sample | `pwm_cmd`, `freq` |
| event marks (burst start, coast start, cycle boundary) | controller log | per event | `events` |

Derived, by integration or differentiation of the two records alone:

- **speed** — Kalman-smoothed derivative of the axial position
- **distance** — net travel along the run's principal axis (`unified_metrics.py`)
- **energy** — trapezoidal integral of the raw power channel over the window
- **CoT** = energy / (mass x distance). **This is a measurement, not a model output.**

Not measured, and not needed: thrust, joint torque, flow field, wake.

## 2. Inputs and outputs of the robotic fish

| | Open-loop grid trials | Closed-loop gait replays |
|---|---|---|
| **inputs** | tail-beat frequency `f`; fixed amplitude; burst length `N` in whole beats | the same, plus the trough and peak speeds `(U_i*, U_f*)` returned by the optimizer, used as switching set-points on a fixed-time schedule |
| **outputs** | position track, power track, event marks | the same |

The amplitude is fixed in hardware for every result in the letter. The rigid-rod
direct drive is what makes "commanded amplitude = realised amplitude" safe to
assume (assumption A1).

## 3. Inputs and outputs of the model

**Inputs — all five are calibrated from the records of section 1:**

| Symbol | Meaning | How it is obtained |
|---|---|---|
| `U_inf(f)` | terminal speed at frequency `f` | tanh fit to each burst-only trial, median per frequency |
| `tau(f)` | acceleration time constant | same fit |
| `Pbar_b(f)` = 1.116 + 0.822 f W | burst mean actuator power | linear fit over commanded 0.5-4 Hz |
| `P_idle` = 0.656 W | steady coast/idle power | median of the per-trial median over 249 trials |
| `C_d,c` = 0.0114 | coast drag coefficient | 1/U-vs-t linear fit over 246 glide segments |

**Outputs:**

- the analytic CoT of any admissible gait `(f, U_i, U_f)`
- the optimal envelope: the lower envelope of that family over `Ubar`
- the optimising set-points `(U_i*, U_f*, delta*, f*)` at each target speed, which
  are fed straight back to the robot as the closed-loop inputs above

## 4. Nothing in the letter is purely theoretical

Every curve plotted is evaluated with the five calibrated constants above. The
distinction the letter draws is between:

- **measured** — the 498 reconstructed windows, the six closed-loop gaits, the
  three continuous baselines, all campaign replays. Plotted as points.
- **model, evaluated with measured constants** — the optimal envelope and its
  inter-trial band, the predicted CoT of a given `(f, U_i, U_f)`. Plotted as
  curves and dashed levels.

A prediction is never taken from a measured window. That mistake was made in the
first supplementary analysis and is the subject of one of the two corrections
reported in the author's response; `rebuttal_tables.py` now computes every
prediction from `(f, U_i, U_f)` through the calibrated model.
