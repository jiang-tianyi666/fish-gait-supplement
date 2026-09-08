#!/usr/bin/env python
"""
Calibrate the steady coast/idle power P_idle from the grid acceleration trials
(trial_0, 957 g fish).

Rationale
---------
After burst_end the tail is commanded to park and the body coasts. The power
trace shows a short (~0.5 s) braking/deceleration TRANSIENT right at coast onset
(P spikes to ~3 W in the first 0.25 s), then settles to a dead-flat steady idle.

Averaging the WHOLE coast (the old recipe) folds that transient into the number
and inflates it by ~12% (-> 0.733 W). The transient is the cost of *stopping*
the tail (a burst->coast transition cost), not the steady idle of a parked,
gliding body. The CoT model uses Pcoast as the steady power during the glide, so
the right calibration is the post-transient steady value.

Recipe: per trial take the MEDIAN of P over the coast region after a settling
delay (default 1.0 s past burst_end); report the median across trials.
"""
import os as _os
_ROOT = _os.environ.get('FISH_ROOT') or _os.path.dirname(_os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__))))
import numpy as np, os

RD = _os.path.join(_ROOT, 'experiment/burst_coast/phase_a_grid_20260420/raw_data')
SETTLE = 1.0   # s past burst_end to skip the braking transient

def main():
    fs = sorted(f for f in os.listdir(RD) if f.endswith('.npz'))
    steady, whole_mean = [], []
    for f in fs:
        d = np.load(os.path.join(RD, f), allow_pickle=True)
        if str(d['final_status']) != 'success':
            continue
        t = d['t']; P = d['P']
        be = float(d['burst_end_timestamp']); te = float(d['trial_end'])
        m = (t >= be) & (t <= te)
        if m.sum() < 15:
            continue
        tc, pc = t[m] - be, P[m]
        whole_mean.append(pc.mean())                 # old recipe
        s = pc[tc >= SETTLE]
        if len(s) > 3:
            steady.append(np.median(s))              # new recipe

    st = np.array(steady); wm = np.array(whole_mean)
    print(f'trials used: {len(st)}')
    print(f'OLD  whole-coast mean  : median={np.median(wm):.3f}  mean={wm.mean():.3f} W')
    print(f'NEW  steady idle (>{SETTLE:.1f}s, per-trial median):')
    print(f'     mean={st.mean():.4f}  median={np.median(st):.4f}  std={st.std():.4f} W')
    print(f'     -> recommended P_idle = {np.median(st):.3f} W')
    print(f'     old 0.733 W high by {100*(0.733-np.median(st))/np.median(st):.1f}%')

if __name__ == '__main__':
    main()
