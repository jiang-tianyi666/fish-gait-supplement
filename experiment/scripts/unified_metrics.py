#!/usr/bin/env python
"""
Single distance/energy convention for every replay archive in the rebuttal.

Why position_world and not a speed signal
-----------------------------------------
The intermittent archives carry `speed` (vision, smoothed) and `fd_speed`
(finite difference, used by the controller); the continuous archives carry
neither -- only `vx_body`/`vy_body`.  No speed signal exists on both sides, so
any speed-integral convention silently mixes estimators across the comparison
that matters most (intermittent vs continuous).  `position_world` is present in
every archive and is the raw measurement rather than a derived estimate.

Distance is the NET travel along the run's principal axis.  The fish never swims
backwards over a measurement window, so net axial travel is the distance it
covered; the 2-D path length instead adds the per-beat lateral recoil of the
tracked point and overstates distance by ~2.6% (measured, R10-2 set).

    axis  = first principal direction of position_world over the record
    D     = s(t1) - s(t0),  s = position projected on that axis
    E     = int P dt        (raw power channel; filtered only as fallback)
    Ubar  = D / (t1 - t0)
    CoT   = E / (M * D)     [J kg^-1 m^-1], no g   (M = 0.95716 kg)
"""
import os, sys
import numpy as np
from scipy.integrate import trapezoid as trap

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from optimize_cot import M

# Raw power first: `filtered_power` is a CAUSAL lag filter, so integrating it over
# a finite window shifts energy across the boundaries.  The bias cancels in the
# mean (E_filt/E_raw = 0.999 +- 0.010 over R10-2B cycles, 1.005 +- 0.012 over the
# multi-cycle windows) but reaches 10% on an unlucky boundary.  The intermittent
# archives name the raw channel `power`, the continuous archives `P`; both are
# tried before any filtered channel, so the filtered keys are a fallback only.
POWER_KEYS = ('power', 'P', 'filtered_power', 'P_filtered')


def load(fp):
    """archive-agnostic loader -> t, axial position s, power, validity mask"""
    d = np.load(fp, allow_pickle=True)
    t = np.asarray(d['t'], float)
    xy = np.asarray(d['position_world'], float)
    P = None
    for k in POWER_KEYS:
        if k in d.files:
            P = np.asarray(d[k], float); break
    if P is None:
        raise KeyError(f'no power channel in {fp}')
    ok = np.asarray(d['tracking_ok'], bool) if 'tracking_ok' in d.files \
        else np.ones(len(t), bool)
    ok &= np.isfinite(t) & np.isfinite(xy).all(1) & np.isfinite(P)
    c = xy[ok] - xy[ok].mean(0)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    s = (xy - xy[ok][0]) @ vt[0]
    if s[ok][-1] < s[ok][0]:
        s = -s
    return t, s, P, ok, d


def window(t, s, P, ok, t0, t1):
    """metrics over [t0, t1] on the unified convention"""
    m = ok & (t >= t0) & (t <= t1)
    if m.sum() < 6:
        return None
    D = float(np.interp(t1, t[ok], s[ok]) - np.interp(t0, t[ok], s[ok]))
    if D <= 1e-4:
        return None
    E = float(trap(P[m], t[m]))
    T = t1 - t0
    return dict(D=D, E=E, T=T, Ubar=D / T, Pbar=E / T, cot=E / (M * D))


def events(d):
    """{name: {cycle: t}} from the events object array"""
    out = {}
    if 'events' not in d.files:
        return out
    for a, b, c in d['events']:
        out.setdefault(str(b), {})[int(c)] = float(a)
    return out


def tail_off(t, pwm, t_from, t_to):
    """last instant the tail is still commanded, i.e. the true burst end"""
    m = (t > t_from) & (t <= t_to) & (np.abs(pwm) > 1e-6)
    return float(t[m].max()) if m.any() else float(t_from)
