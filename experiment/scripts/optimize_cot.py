#!/usr/bin/env python
"""
Analytic CoT optimizer for intermittent burst-coast gaits (trial_0, 957 g).

Periodic unit:  burst (U_i -> U_f, accelerating, tanh law) + coast (U_f -> U_i, gliding).
Closed forms (handwritten derivation, '间歇游动公式.pdf'):
    t_b = tau [ atanh(U_f/Uinf) - atanh(U_i/Uinf) ]
    D_b = k'  [ ln cosh(atanh(U_f/Uinf)) - ln cosh(atanh(U_i/Uinf)) ],  k' = tau*Uinf
    t_c = (2m/(rho*Cdc*A)) * (U_f - U_i)/(U_i*U_f)
    D_c = (2m/(rho*Cdc*A)) * ln(U_f/U_i)
    Umean = (D_b+D_c)/(t_b+t_c)
    E     = Pb(f)*t_b + Pcoast*t_c            (Pcoast = idle = 0.656 W, or 0 for "no-idle")
    CoT   = E / (m * (D_b+D_c))               [ J/(kg*m) ]

Free vars (f, U_i, U_f) with one constraint Umean = Ubar*:
    outer loop over the 12 measured frequencies,
    1-D grid over U_f, U_i solved from the constraint by bisection.
Minimise CoT over (f, U_f).
"""
import os as _os
_ROOT = _os.environ.get('FISH_ROOT') or _os.path.dirname(_os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__))))
import csv, numpy as np
from collections import defaultdict

# ---- trial_0 calibration constants ----------------------------------------
M      = 0.95716          # kg, body mass estimated from the body geometry
RHO    = 1000.0           # kg/m^3, water
CDC    = 0.0114           # coast drag coefficient (246 glides)
A_WET  = 0.06905          # m^2, wetted area
PCOAST = 0.656            # W, steady coast/idle power (see calibrate_idle_power.py;
                          #   excludes the ~0.5 s tail-braking transient at coast onset)
def Pb(f):                # mean actuator power during burst, amp=0.46
    return 1.116 + 0.822*f
KC = 2.0*M/(RHO*CDC*A_WET)   # coast prefactor 2m/(rho Cdc A)

FITCSV = _os.path.join(_ROOT, 'experiment/burst_only/data/results/fit_parameters.csv')

def load_freq_params(qU=0.5, qT=0.5):
    """Per-frequency (Uinf, tau).  Defaults to the medians used throughout the
    paper; pass quantiles in [0,1] to build the inter-trial band of Fig. 6."""
    U=defaultdict(list); T=defaultdict(list)
    for row in csv.DictReader(open(FITCSV)):
        if int(float(row['trial_id']))!=0:   # trial_0, amp 0.46
            continue
        f=float(row['freq'])
        U[f].append(float(row['A_vel_Uinf'])); T[f].append(float(row['A_vel_tao']))
    freqs=sorted(U)
    return [(f, float(np.quantile(U[f], qU)), float(np.quantile(T[f], qT)))
            for f in freqs]

def burst_tD(Ui, Uf, Uinf, tau):
    kp = tau*Uinf
    ai, af = np.arctanh(Ui/Uinf), np.arctanh(Uf/Uinf)
    tb = tau*(af-ai)
    Db = kp*(np.log(np.cosh(af))-np.log(np.cosh(ai)))
    return tb, Db

def coast_tD(Ui, Uf):
    tc = KC*(Uf-Ui)/(Ui*Uf)
    Dc = KC*np.log(Uf/Ui)
    return tc, Dc

def umean(Ui, Uf, Uinf, tau):
    tb,Db = burst_tD(Ui,Uf,Uinf,tau); tc,Dc = coast_tD(Ui,Uf)
    return (Db+Dc)/(tb+tc)

def cot(Ui, Uf, Uinf, tau, f, pcoast, pb_scale=1.0):
    tb,Db = burst_tD(Ui,Uf,Uinf,tau); tc,Dc = coast_tD(Ui,Uf)
    E = pb_scale*Pb(f)*tb + pcoast*tc
    D = Db+Dc
    duty = tb/(tb+tc)
    return E/(M*D), duty, (Db+Dc)/(tb+tc)

def solve_Ui(Ubar, Uf, Uinf, tau):
    """Find U_i in (eps, Uf) with Umean(Ui)=Ubar (Umean increasing in Ui)."""
    lo, hi = 1e-4*Uinf, Uf*(1-1e-6)
    # Umean(lo) should be < Ubar < Umean(hi)=~Uf ; check bracket
    if umean(lo,Uf,Uinf,tau) > Ubar:    # even tiny Ui gives mean above target -> infeasible
        return None
    if umean(hi,Uf,Uinf,tau) < Ubar:
        return None
    for _ in range(80):
        mid=0.5*(lo+hi)
        if umean(mid,Uf,Uinf,tau) < Ubar: lo=mid
        else: hi=mid
    return 0.5*(lo+hi)

def optimal_frontier(Ubars, pcoast, params=None, pb_scale=1.0):
    """pb_scale rescales the calibrated burst power Pb(f); the trial-to-trial
    spread of Pb is the dominant source of scatter about the median envelope."""
    if params is None:
        params = load_freq_params()
    out=[]
    for Ubar in Ubars:
        best=None
        for f,Uinf,tau in params:
            if Ubar >= Uinf*0.999:   # cannot reach mean speed >= Uinf with this gait
                continue
            for Uf in np.linspace(Ubar*1.02, Uinf*0.999, 200):
                if Uf<=Ubar: continue
                Ui = solve_Ui(Ubar, Uf, Uinf, tau)
                if Ui is None: continue
                c,duty,um = cot(Ui,Uf,Uinf,tau,f,pcoast,pb_scale)
                if not np.isfinite(c): continue
                if best is None or c<best[0]:
                    best=(c, f, Ui, Uf, Uinf, duty)
        if best is not None:
            out.append((Ubar,)+best)
    return out  # (Ubar, cot, f, Ui, Uf, Uinf, duty)

if __name__=='__main__':
    Ubars=np.linspace(0.06,0.44,20)
    fr_idle = optimal_frontier(Ubars, PCOAST)
    fr_noidle = optimal_frontier(Ubars, 0.0)
    np.savez(_os.path.join(_ROOT, 'experiment/outputs/cot_frontier_trial0.npz'),
             idle=np.array(fr_idle), noidle=np.array(fr_noidle))
    print(f'--- WITH idle (Pcoast={PCOAST}) ---')
    print(f"{'Ubar':>6}{'CoT':>8}{'f*':>6}{'Ui':>7}{'Uf':>7}{'duty':>7}")
    for r in fr_idle:
        print(f"{r[0]:6.3f}{r[1]:8.3f}{r[2]:6.2f}{r[3]:7.3f}{r[4]:7.3f}{r[6]:7.3f}")
    print('--- NO idle (Pcoast=0) ---')
    for r in fr_noidle:
        print(f"{r[0]:6.3f}{r[1]:8.3f}{r[2]:6.2f}{r[3]:7.3f}{r[4]:7.3f}{r[6]:7.3f}")
