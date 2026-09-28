#!/usr/bin/env python
"""
Inter-trial band around the analytic optimal envelope (shaded band of Fig. 6).

The envelope is the optimum for MEDIAN calibration parameters, so individual
trials scatter about it.  The scatter is dominated not by the kinematic
calibration -- the interquartile spread of U_inf(f) and tau(f) is a few percent
-- but by the actuator power: the per-window burst power scatters about the
fitted Pbar_b(f).

Recipe (this is exactly what Sec. IV-D of the letter states):

  1. For every reconstructed window, recover the measured mean burst power by
     removing the independently calibrated idle energy from the cycle energy,
         Pb_meas = (E - P_idle * t_coast) / t_burst,
     and form its ratio to the fitted law, Pb_meas / Pbar_b(f).
  2. Take the interquartile range of that ratio over all 498 windows.
  3. Re-run the frontier optimisation with the burst power scaled by each
     quartile (optimize_cot.optimal_frontier(..., pb_scale=q)).  The lower
     quartile gives the lower edge of the band, the upper quartile the upper.

Writes experiment/outputs/cot_frontier_band.npz with Ubar, lo, med, hi, and
reports how many of the sub-envelope windows the band accounts for.
"""
import os as _os
import sys
import warnings

import numpy as np

warnings.filterwarnings('ignore')
_ROOT = _os.environ.get('FISH_ROOT') or _os.path.dirname(_os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__))))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

from optimize_cot import Pb, PCOAST, optimal_frontier

OUT = _os.path.join(_ROOT, 'experiment/outputs')
WIN = _os.path.join(OUT, 'windows_trial0_integerbeat.npz')

w = np.load(WIN, allow_pickle=True)
freq, t_b, t_c, E = w['freq'], w['t_burst'], w['t_coast'], w['energy']

# 1-2. interquartile spread of the per-window burst power about the fitted law
ratio = ((E - PCOAST * t_c) / t_b) / Pb(freq)
q_lo, q_hi = np.percentile(ratio, [25, 75])
print(f'burst-power ratio  measured / Pbar_b(f):  n={len(ratio)}  '
      f'IQR {q_lo:.3f} .. {q_hi:.3f}  (median {np.median(ratio):.3f})')

# 3. propagate the quartiles through the frontier optimisation
Ubars = np.linspace(0.06, 0.44, 20)
col = lambda s: np.array([r[1] for r in optimal_frontier(Ubars, PCOAST, pb_scale=s)])
lo, med, hi = col(q_lo), col(1.0), col(q_hi)

np.savez(_os.path.join(OUT, 'cot_frontier_band.npz'),
         Ubar=Ubars, lo=lo, med=med, hi=hi, q_lo=q_lo, q_hi=q_hi)

# how much of the sub-envelope scatter the band accounts for
v, cot = w['v_mean'], w['cot']
below_med = cot < np.interp(v, Ubars, med)
below_lo = cot < np.interp(v, Ubars, lo)
print(f'windows below the median envelope : {below_med.sum()}/{len(cot)} '
      f'({100 * below_med.mean():.1f}%)')
print(f'  of these, inside the band       : {int((below_med & ~below_lo).sum())}')
print(f'  still below the band            : {int(below_lo.sum())}')
r = np.corrcoef(ratio, cot / np.interp(v, Ubars, med))[0, 1]
print(f'corr(burst-power ratio, CoT / median envelope): r = {r:+.2f}')
print('wrote', _os.path.join(OUT, 'cot_frontier_band.npz'))
