# Symbol table

Complete list of symbols used in the letter and in the derivation notes
(`derivation.pdf`). Reviewer 7 asked for this; the page limit did not allow it in
the letter itself, so every symbol is instead defined where it first appears
there, and gathered here in full.

Cost of transport is **energy per unit mass per unit distance**,
J kg<sup>-1</sup> m<sup>-1</sup>, and does **not** include *g*.

## Kinematics

| Symbol | Meaning | Units |
|---|---|---|
| `U(t)` | tail-beat-averaged forward speed | m s<sup>-1</sup> |
| `U_inf(f)` | terminal (asymptotic) speed at tail-beat frequency `f`; peaks at ≈0.69 m s<sup>-1</sup> near 2.4 Hz for the primary build | m s<sup>-1</sup> |
| `tau(f)` | acceleration time constant of the hyperbolic-tangent law | s |
| `k' = tau * U_inf` | characteristic acceleration distance | m |
| `U_i` | trough speed: the speed at which a reconstructed window opens and closes | m s<sup>-1</sup> |
| `U_f` = `v_peak` | peak speed, reached at the end of the burst; the highest speed the trial attains inside the window | m s<sup>-1</sup> |
| `Ubar` | cycle-averaged speed, `(D_b + D_c)/(t_b + t_c)` | m s<sup>-1</sup> |
| `s` | streamwise displacement | m |
| `s_0` | fitted displacement offset (joint fit) | m |
| `t_0` | fitted time origin (joint fit) | s |
| `x = (t - t_0)/tau` | normalised time, the abscissa of the collapse plots | – |
| `xi = atanh(U/U_inf)` | phase variable of the tanh law | – |

## Gait description

A **gait** is the periodic burst–coast cycle. It can be named either by its
actuation inputs (`f`, fixed amplitude, `N`) or by its speed band
(`U_i -> U_f -> U_i`); the model maps one onto the other.

| Symbol | Meaning | Units |
|---|---|---|
| `f` | tail-beat frequency (commanded 0.5–4 Hz at fixed amplitude) | Hz |
| `N` | burst length in whole tail beats, `N` ∈ {3,…,8}; `burst_end = N/f` exactly | – |
| `k` | window-start beat index, `k` ∈ {0,…,N−1}; phase closure quantises admissible windows to this integer-beat lattice | – |
| `delta` | duty cycle, `t_b/(t_b + t_c)` | – |
| `t_b`, `t_c` | burst and coast durations | s |
| `T` | cycle period, `t_b + t_c` | s |
| `D_b`, `D_c` | burst and coast displacements | m |
| `*` superscript | value selected by the optimiser, e.g. `U_i*`, `delta*` | – |

## Body and fluid

| Symbol | Value used | Meaning |
|---|---|---|
| `m_fish` | 0.95716 kg | body mass of the primary build, **estimated from the body geometry**. Longitudinal added mass is neglected; lateral added mass enters the thrust only. The `L = 0.38` m builds use 0.78958 kg. |
| `A` | 0.06905 m² | wetted area of the primary build (0.06450 m² for `L = 0.38` m) |
| `rho` | 1000 kg m<sup>-3</sup> | water density |
| `nu` | 1×10<sup>-6</sup> m² s<sup>-1</sup> | kinematic viscosity |
| `L` | 0.41 m (primary), 0.38 m | body length |
| `BL` | – | body lengths, used for normalised speed (BL s<sup>-1</sup>) |

## Forces and drag

| Symbol | Meaning |
|---|---|
| `<T>` | time-averaged thrust over a burst |
| `b` | constant with units of **mass per length** in `m_fish * dU/dt = b (U_inf² − U²)`; the tanh law follows whenever the dynamics take this form, for constant thrust with quadratic drag and for velocity-dependent elongated-body thrust alike |
| `C_D = 2 m_fish / (rho A U_inf tau)` | **effective** burst drag coefficient, obtained by recasting the measured `tau`. Exact for constant thrust; the residual thrust dependence is bounded by the slip ratio `U_inf/V <= 0.6`. |
| `C_d,b` | burst drag coefficient (the low-slip limit of `C_D`) |
| `C_d,c` = 0.0114 | coast drag coefficient, from 246 glide segments by linear fit of `1/U` against `t` (median) |
| `K_c = 2 m_fish / (rho C_d,c A)` = 2.432 m | coast length scale; `D_c = K_c ln(U_f/U_i)`, `t_c = K_c (U_f − U_i)/(U_i U_f)` |
| `Re = U_inf L / nu` | Reynolds number |
| `Re_c` ≈ 1.5×10<sup>5</sup> | Reynolds number at which the `C_D`–`Re` slope steepens, from `Re^-0.4` to `Re^-1.3` |

## Power and energy

| Symbol | Value / form | Meaning |
|---|---|---|
| `Pbar_b(f)` | `1.116 + 0.822 f` W | mean actuator electrical power during a burst, at fixed amplitude; fitted over the commanded 0.5–4 Hz |
| `P_idle` = `P_coast` | 0.656 W | steady idle power drawn while the actuators hold posture during a glide. Calibrated per trial as the median power over the 1.0 s following `burst_end`, then the median across 249 trials (sd 0.011 W). **Excludes the ≈0.5 s tail-braking transient at coast onset** (peak ≈3 W), which is a burst→coast transition cost, not idle power. |
| `Pbar` | `(Pbar_b t_b + P_idle t_c)/(t_b + t_c)` | cycle-averaged power |
| `E` | ∫`P` d`t` over the cycle | cycle energy |
| `D` | `D_b + D_c` | cycle distance; measured as net travel along the run's principal axis (see the data-reduction convention in `experiment/scripts/unified_metrics.py`) |
| `CoT` | `Pbar/(m_fish Ubar)` = `E/(m_fish D)` | cost of transport, J kg<sup>-1</sup> m<sup>-1</sup>, **excluding g** |

## Derived relations quoted in the letter

```
U(t)      = U_inf tanh(t/tau)                       burst, eq. (1)
U(t)      = U_inf tanh(t/tau + atanh(U_i/U_inf))    burst from U_i, eq. (2)
t_b       = tau [atanh(U_f/U_inf) - atanh(U_i/U_inf)]
D_b       = k' [ln cosh(xi_f) - ln cosh(xi_i)]
1/U       = 1/U_f + (rho C_d,c A / 2 m_fish) t      coast
D_c       = K_c ln(U_f/U_i)
t_c       = K_c (U_f - U_i)/(U_i U_f)
CoT       >= P_idle/(m_fish Ubar)                   gait-independent idle floor
```

The **optimal envelope** is the lower envelope of the one-parameter family of
CoT–speed curves generated by the admissible gaits `(f, U_i, U_f)`: a single
curve whose ordinate at a given speed is the smallest CoT any admissible gait
attains there. It bounds CoT from below. The separate *duty-cycle lower bound*
imposed by `P_idle > 0` bounds `delta*`, not CoT.
