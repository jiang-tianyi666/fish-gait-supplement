#!/usr/bin/env python
"""
Reconstruct intermittent-swimming gait windows from acceleration trials,
using the CORRECT integer-beat-boundary cutting rule (trial_0 = 957 g fish).

A valid periodic gait unit is:
  [ t1 = k/f  (beat boundary, body phase = 0, velocity U_i) ]
  -> (n_burst - k) WHOLE beats of burst, accelerating U_i -> U_f = v_peak
  [ burst_end = n_burst/f (phase 0 again, integer beats) ]
  -> coast (tail parked, phase = 0 throughout), decelerating U_f -> U_i
  [ t2 (coast instant where velocity returns to U_i) ]

Phase continuity is automatic:
  * start endpoint is phase 0 because it is a beat boundary;
  * end endpoint is phase 0 because the whole coast is phase 0.
So we snap only the START to a beat boundary; the END is a continuous-time
velocity crossing inside the coast.
"""
import os as _os
_ROOT = _os.environ.get('FISH_ROOT') or _os.path.dirname(_os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__))))
import numpy as np, os, json, csv

BASE = _os.path.join(_ROOT, 'experiment')
RD   = BASE + '/burst_coast/phase_a_grid_20260420/raw_data'
OUT  = BASE + '/outputs'

M_FISH = 0.95716   # kg, trial_0 body mass estimated from the body geometry

def integ(t, y):
    trapezoid = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz
    return trapezoid(y, t)

def first_return_time(t, vx, t_start_search, U_i):
    """First time t2 > t_start_search where vx crosses down to U_i (linear interp)."""
    m = t >= t_start_search
    tt, vv = t[m], vx[m]
    # need vv to be above U_i initially, then dip to U_i
    for i in range(1, len(vv)):
        if vv[i-1] >= U_i and vv[i] <= U_i and vv[i-1] != vv[i]:
            frac = (vv[i-1] - U_i) / (vv[i-1] - vv[i])
            return tt[i-1] + frac * (tt[i] - tt[i-1])
    return None

def main():
    files = sorted(f for f in os.listdir(RD) if f.endswith('.npz'))
    rows = []
    for f in files:
        d = np.load(os.path.join(RD, f), allow_pickle=True)
        t   = d['t']; vx = d['vx']; P = d['P']; pwm = d['pwm_cmd']
        fr  = float(d['freq']); nb = int(d['n_burst'])
        be_cmd = float(d['burst_end_timestamp'])  # nominal n_burst/fr
        tend= float(d['trial_end'])
        # Burst end, in two steps:
        #  1) motor-off from pwm_cmd: it oscillates +-0.4 while beating and is 0
        #     once parked, so the last |pwm|>0 sample is the last command beat.
        #  2) command->execution delay: the servo lags the command, so the true
        #     tail-off lies between be_pwm and the velocity peak.  Take half that
        #     gap (delay = 0.5*(t_peak - be_pwm)), which matches where the measured
        #     power settles back to idle (~+0.18 s past be_pwm).  Coast starts here.
        on = np.abs(pwm) > 0.02
        be_pwm = float(t[on][-1]) if on.any() else be_cmd
        # local post-burst velocity peak (vx is unimodal after the single burst);
        # the recorded d['t_peak'] is unreliable on some trials, so find it here.
        mpk = (t >= be_pwm) & (t <= min(tend, be_pwm + 1.5))
        t_pk = float(t[mpk][np.argmax(vx[mpk])]) if mpk.any() else be_pwm
        be = be_pwm + 0.5 * max(0.0, t_pk - be_pwm)
        v_peak = float(np.interp(be, t, vx))

        for k in range(0, nb):                     # start beat boundary 0..nb-1
            t1 = k / fr
            if t1 >= be:        # safety
                continue
            U_i = float(np.interp(t1, t, vx))
            m_beats = nb - k
            U_f = v_peak
            # coast must actually decay back to U_i, and U_i must be < U_f
            if U_i >= U_f:
                continue
            t2 = first_return_time(t, vx, be, U_i)
            if t2 is None or t2 > tend:
                continue
            # slice window [t1, t2] for displacement / energy via trapz on dense grid
            mwin = (t >= t1) & (t <= t2)
            tw = np.concatenate(([t1], t[mwin], [t2]))
            vw = np.interp(tw, t, vx)
            pw = np.interp(tw, t, P)
            disp = integ(tw, vw)
            energy = integ(tw, pw)
            dur = t2 - t1
            if disp <= 0:
                continue
            v_mean = disp / dur
            cot = energy / (M_FISH * disp)         # J/(kg*m)
            t_burst = be - t1
            duty = t_burst / dur
            rows.append(dict(
                trial=f, freq=fr, n_burst=nb, k=k, m_beats=m_beats,
                t1=t1, t2=t2, burst_end=be, burst_end_pwm=be_pwm, burst_end_cmd=be_cmd,
                U_i=U_i, U_f=U_f, v_peak=v_peak,
                duration=dur, t_burst=t_burst, t_coast=t2-be, duty=duty,
                displacement=disp, energy=energy, v_mean=v_mean, cot=cot,
            ))
    # write CSV + npz
    keys = list(rows[0].keys())
    with open(os.path.join(OUT, 'windows_trial0_integerbeat.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    arr = {k: np.array([r[k] for r in rows]) for k in keys}
    np.savez(os.path.join(OUT, 'windows_trial0_integerbeat.npz'), **arr)

    n = len(rows)
    vm = arr['v_mean'].astype(float); ct = arr['cot'].astype(float)
    print(f'windows generated: {n}  from {len(files)} trials')
    print(f'  v_mean range: {vm.min():.3f} .. {vm.max():.3f} m/s')
    print(f'  cot    range: {ct.min():.3f} .. {ct.max():.3f} J/(kg*m)')
    print(f'  duty   range: {arr["duty"].astype(float).min():.3f} .. {arr["duty"].astype(float).max():.3f}')
    print('  saved: outputs/windows_trial0_integerbeat.{csv,npz}')

if __name__ == '__main__':
    main()
