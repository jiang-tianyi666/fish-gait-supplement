# Closed-loop intermittent gaits (Table I, Figs. 6 and 7c; Extended Material Secs. S5, S7)

Six gaits run from the optimizer set-points, five runs each (30 records). Each
run starts from rest, accelerates to the first trough, then alternates bursts
(until `fd_speed >= U_f*`) and coasts (until `fd_speed <= U_i*`). The measured
cycle is the first trough-to-trough cycle of each run; the second is cut short
by the tank.

| gait | file prefix | f (Hz) | U_i* (m/s) | U_f* (m/s) |
|---|---|---|---|---|
| 1 | `R140` | 2.7 | 0.108 | 0.185 |
| 2 | `R170` | 2.7 | 0.136 | 0.215 |
| 3 | `R200` | 2.7 | 0.164 | 0.245 |
| 4 | `R250` | 2.4 | 0.216 | 0.290 |
| 5 | `R285` | 2.4 | 0.250 | 0.325 |
| 6 | `R320` | 2.4 | 0.284 | 0.360 |

## Screening and replaced runs

The runs were recorded on 2026-09-26. Every record was then screened for wall
contact and for closure of the measured cycle. Wall contact shows as a
trajectory that stays continuous but is no longer smooth, a sudden jump in the
IMU acceleration, and an excessive deviation of the head direction; the coast is
checked on its own, because the tail vibration of the burst masks an impact. A
run was invalid if its measured cycle showed contact or did not close in
`fd_speed` to within ±5%. Three runs were invalid; each was removed and re-run
on 2026-09-27 with identical set-points, robot and calibration, and the first
valid re-run was used.

| gait | removed record (2026-09-26) | reason | replacement (2026-09-27) |
|---|---|---|---|
| 3 | `R200_rep01_132522` | side-wall contact during the coast (acceleration jump, lateral motion stalled, heading deviation); the speed drop caused by the contact triggered the closing trough, so the cycle did not genuinely close | `R200_rep01_095112` |
| 4 | `R250_rep03_140442` | measured cycle closes at −6.5%, outside ±5% | `R250_rep01_094924` |
| 5 | `R285_rep01_133311` | measured cycle closes at +5.6%, outside ±5%; the next cycle deviates by −25% with an abrupt turn of the trajectory | `R285_rep01_094430` |

The re-runs keep the `repNN` of their session, so gait 4 has two `rep01` files
(`133511` and `094924`); the time stamp identifies each record.

Effect of the replacement on the three gaits (first cycle, mean ± s.d. over
five runs; ratio to the analytic envelope at the measured speed):

| gait | before: Ū (m/s), CoT, ratio | after: Ū (m/s), CoT, ratio |
|---|---|---|
| 3 | 0.212, 5.78 ± 0.29, 1.16 | 0.208, 5.70 ± 0.23, 1.14 |
| 4 | 0.255, 5.50 ± 0.20, 1.16 | 0.254, 5.58 ± 0.13, 1.18 |
| 5 | 0.288, 5.19 ± 0.31, 1.12 | 0.287, 5.16 ± 0.29, 1.11 |

The range over the six gaits moves from 1.12–1.21 to 1.11–1.21 times the
envelope; no conclusion changes. All 30 first cycles in this folder close
within ±5%.

Regenerate the numbers with `experiment/scripts/rebuttal_tables.py` (section B)
and `experiment/scripts/make_power_cd_figures.py`.
