#!/usr/bin/env python3
"""
Fish intermittent swimming data fitting.

For each HDF5 file in manual_trial/:
  - Extract time, displacement (Trj), speed (Vel) — matching MATLAB visual_data.m
  - Preprocess: deduplicate timestamps, MAD-based outlier detection,
    isolate outliers interpolated, large runs dropped
  - Strategy A: independent fits
      Vel(t) = Uinf * tanh((t - c) / tao)
      Trj(t) = Uinf * tao * log(cosh((t - d) / tao)) + c_offset
  - Strategy B: joint fit sharing Uinf, tao
  - Save per-file PNG and aggregate CSV

Usage:
  # All files in manual_trial/
  conda run -n data-analysis python fit_fish_data.py

  # Single file (debug)
  conda run -n data-analysis python fit_fish_data.py --file manual_trial/trial_xxx.h5
"""

import argparse
import os
import sys
import traceback
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from scipy.optimize import curve_fit, least_squares
from scipy.signal import savgol_filter
from scipy.stats import median_abs_deviation


# ─────────────────────────────────────────────────────────────────────────────
# Physical models
# ─────────────────────────────────────────────────────────────────────────────

def logcosh_stable(u):
    """Numerically stable log(cosh(u)) for large |u|."""
    u = np.asarray(u, dtype=float)
    return np.abs(u) + np.log1p(np.exp(-2.0 * np.abs(u))) - np.log(2.0)


def vel_model(t, Uinf, tao, c):
    """Velocity: Uinf * tanh((t - c) / tao)"""
    return Uinf * np.tanh((t - c) / tao)


def pos_model(t, Uinf, tao, d, c):
    """Displacement: Uinf * tao * log(cosh((t - d) / tao)) + c"""
    return Uinf * tao * logcosh_stable((t - d) / tao) + c


def r2(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

def load_file(h5_path):
    """
    Load /vision and /metadata from an HDF5 file.

    HDF5 layout (Python, row-major):
      vision shape: (N, 6) — columns: [timestamp, x, y, vx, vy, ...]
      metadata attrs: {amp, freq, cot, duration, n_burst, t_coast, trial_id, ...}
      events/tracking_lost_timestamps: 1-D absolute timestamps of tracking failures

    Returns
    -------
    t   : 1-D array of time (s), deduplicated, starting at 0
    Vel : speed  sqrt(vx² + vy²)
    Trj : displacement sqrt((x-x_min)² + (y-y_min)²)  — matches MATLAB code
    metadata : dict of experiment settings from /metadata attrs
    tracking_lost_times : 1-D array of tracking-lost times relative to t=0
    """
    with h5py.File(h5_path, "r") as f:
        vision   = f["vision"][:]                    # (N, 6)
        metadata = dict(f["metadata"].attrs)

        # sensor[:, 4] is instantaneous electrical power (W); correlates ~0.97
        # with voltage*current (cols 2*3).  To avoid the idle/startup head and
        # the boundary-stop tail biasing the mean, average over the middle
        # MID_FRAC of the trial's time span only.
        if "sensor" in f and f["sensor"].shape[0] > 0:
            P_raw = f["sensor"][:, 4]
            st    = f["sensor_time"][:] if "sensor_time" in f else f["sensor"][:, 0]
            st    = st - st.min()
            T     = st.max()
            lo, hi = (0.5 - MID_FRAC / 2) * T, (0.5 + MID_FRAC / 2) * T
            mid    = (st >= lo) & (st <= hi)
            P_mean = float(np.mean(P_raw[mid])) if mid.any() else float(np.mean(P_raw))
        else:
            P_mean = np.nan
        metadata["_P_mean"] = P_mean

        # Decode any bytes-string attrs to str
        for k, v_ in list(metadata.items()):
            if isinstance(v_, bytes):
                metadata[k] = v_.decode("utf-8")

        if "events/tracking_lost_timestamps" in f:
            tl_raw = f["events/tracking_lost_timestamps"][:]
        else:
            tl_raw = np.array([])

    t0_abs = float(vision[:, 0].min())
    tracking_lost_times = (
        tl_raw - t0_abs if len(tl_raw) > 0 else np.array([])
    )

    t_raw = vision[:, 0] - t0_abs

    # Keep first occurrence of each unique timestamp
    _, idx = np.unique(t_raw, return_index=True)
    v = vision[idx]
    t = t_raw[idx]

    x, y   = v[:, 1], v[:, 2]
    vx, vy = v[:, 3], v[:, 4]

    Vel = np.sqrt(vx ** 2 + vy ** 2)
    Trj = np.sqrt((x - x.min()) ** 2 + (y - y.min()) ** 2)

    return t, Vel, Trj, metadata, tracking_lost_times


# ─────────────────────────────────────────────────────────────────────────────
# Preprocessing — multi-stage outlier removal pipeline
# ─────────────────────────────────────────────────────────────────────────────
#
# Order of operations, applied independently to Vel and Trj after initial
# dedup and shared tracking-lost masking:
#
#   Stage A:  tracking_lost_timestamps  → hard-drop ±guard seconds
#   Stage B:  hard-zero-velocity dropout (only for Vel)
#   Stage C:  physical velocity/jump ceiling (only for Trj)
#   Stage D:  iterative Hampel filter (rolling median + MAD, multiple passes)
#   Stage E:  (later, in fit_strategy_A) residual-based robust refit
#

VMAX_PHYS = 2.0  # m/s — any ΔTrj/Δt beyond this is treated as a tracking glitch

MID_FRAC = 0.5   # fraction of the trial time span (centered) used for mean power

# Measured idle (standby) electrical power per trial_id (W) — used as the
# fixed f=0 anchor for the power–frequency fits.
P_IDLE = {0: 0.668, 1: 0.611}


def drop_tracking_lost(t, y, tracking_lost_times, guard=0.15):
    """Drop any sample within ±guard seconds of a tracking_lost event."""
    if len(tracking_lost_times) == 0:
        return t, y, np.zeros(len(t), dtype=bool)
    keep = np.ones(len(t), dtype=bool)
    for tl in tracking_lost_times:
        keep &= ~((t >= tl - guard) & (t <= tl + guard))
    return t[keep], y[keep], ~keep


def drop_zero_velocity(t, Vel):
    """
    Treat points where Vel is exactly 0 while at least one neighbour is
    clearly non-zero as tracking dropouts and drop them.
    """
    n = len(Vel)
    if n < 3:
        return t, Vel, np.zeros(n, dtype=bool)
    is_zero = Vel == 0.0
    thresh  = 0.01 * max(Vel.max(), 1e-6)  # 1% of peak speed
    drop    = np.zeros(n, dtype=bool)
    for i in np.where(is_zero)[0]:
        left  = Vel[i - 1] if i > 0     else 0.0
        right = Vel[i + 1] if i < n - 1 else 0.0
        if max(left, right) > thresh:
            drop[i] = True
    keep = ~drop
    return t[keep], Vel[keep], drop


def drop_position_jumps(t, Trj, v_max=VMAX_PHYS):
    """
    Flag Trj samples whose inter-sample velocity exceeds a physical ceiling.
    These are position resets after tracking reinitialisation.
    A sample is dropped if either side has an unphysical jump.
    """
    n = len(Trj)
    if n < 3:
        return t, Trj, np.zeros(n, dtype=bool)
    dt     = np.diff(t)
    dt[dt == 0] = 1e-9
    dTrj   = np.diff(Trj)
    speeds = np.abs(dTrj / dt)
    bad_edge = speeds > v_max            # len n-1
    drop = np.zeros(n, dtype=bool)
    # Drop the node that produced an unphysical edge on *either* side
    drop[1:]   |= bad_edge
    drop[:-1]  |= bad_edge
    keep = ~drop
    return t[keep], Trj[keep], drop


def hampel_filter(t, y, window=11, k=3.5, max_isolated=3, max_passes=3):
    """
    Iterative Hampel filter:
      – rolling median + MAD residual
      – |resid| > k*MAD ⇒ outlier
      – isolated (run ≤ max_isolated) outliers → linear interp
      – long runs → dropped
      – repeat until no new outliers or max_passes reached
    """
    t_cur = np.asarray(t, dtype=float).copy()
    y_cur = np.asarray(y, dtype=float).copy()
    total_dropped = 0

    for _ in range(max_passes):
        n  = len(y_cur)
        if n < window:
            break
        hw = window // 2
        rolling_med = np.array([
            np.median(y_cur[max(0, i - hw) : min(n, i + hw + 1)])
            for i in range(n)
        ])
        resid = y_cur - rolling_med
        mad   = median_abs_deviation(resid, scale="normal")
        if mad < 1e-12:
            mad = np.std(resid) + 1e-12
        outlier = np.abs(resid) > k * mad

        out_idx = np.where(outlier)[0]
        if len(out_idx) == 0:
            break

        breaks = np.where(np.diff(out_idx) > 1)[0] + 1
        runs   = np.split(out_idx, breaks)

        drop_mask   = np.zeros(n, dtype=bool)
        interp_mask = np.zeros(n, dtype=bool)
        for run in runs:
            if len(run) <= max_isolated:
                interp_mask[run] = True
            else:
                drop_mask[run] = True

        # Linear interpolation over isolated outliers (before dropping runs)
        if interp_mask.any():
            good = ~(interp_mask | drop_mask)
            if good.sum() >= 2:
                f_interp = interp1d(
                    t_cur[good], y_cur[good],
                    kind="linear", bounds_error=False, fill_value="extrapolate"
                )
                y_cur[interp_mask] = f_interp(t_cur[interp_mask])

        if drop_mask.any():
            keep = ~drop_mask
            t_cur = t_cur[keep]
            y_cur = y_cur[keep]
            total_dropped += int(drop_mask.sum())
        else:
            # Only interpolation happened this pass; that's our terminal state
            break

    return t_cur, y_cur, total_dropped


def preprocess_signal(t, y, tracking_lost_times, kind="vel"):
    """
    Apply the full preprocessing pipeline to a single 1-D signal.

    kind : "vel" or "pos"
        Selects which physical filters to apply (zero-velocity vs jump).
    """
    t_c, y_c, _ = drop_tracking_lost(t, y, tracking_lost_times)

    if kind == "vel":
        t_c, y_c, _ = drop_zero_velocity(t_c, y_c)
    elif kind == "pos":
        t_c, y_c, _ = drop_position_jumps(t_c, y_c)

    t_c, y_c, _ = hampel_filter(t_c, y_c)
    return t_c, y_c


# ─────────────────────────────────────────────────────────────────────────────
# Strategy A — independent fits
# ─────────────────────────────────────────────────────────────────────────────

def _robust_curve_fit(model, t, y, p0, bounds, sigma_k=3.0, min_points=15):
    """
    Two-pass robust curve fit:
      1. initial fit on all points
      2. residual-based outlier removal (|r| > sigma_k * std(r))
      3. refit on the remaining points
    Falls back to the initial fit if too few points remain.
    """
    popt0, pcov0 = curve_fit(model, t, y, p0=p0, bounds=bounds, maxfev=20000)
    resid = y - model(t, *popt0)
    sigma = np.std(resid)
    if sigma < 1e-12:
        return popt0, pcov0, t, y
    good = np.abs(resid) <= sigma_k * sigma
    if good.sum() < min_points or good.sum() == len(y):
        return popt0, pcov0, t, y
    try:
        popt1, pcov1 = curve_fit(
            model, t[good], y[good],
            p0=popt0, bounds=bounds, maxfev=20000
        )
        return popt1, pcov1, t[good], y[good]
    except Exception:
        return popt0, pcov0, t, y


def fit_strategy_A(t, Vel, Trj):
    t_range = t[-1] - t[0]
    Uinf0   = np.percentile(Vel, 95)

    # ── Velocity ──────────────────────────────────────────────────────────
    dVel  = np.gradient(Vel, t)
    c0_v  = float(t[np.argmax(dVel)])
    tao0  = t_range / 5.0

    p0_v = [Uinf0, tao0, c0_v]
    lb_v = [0.0,   1e-4,  t[0]]
    ub_v = [max(5 * Uinf0, 1.0), t_range, t[-1]]

    popt_v, pcov_v, _, _ = _robust_curve_fit(
        vel_model, t, Vel, p0_v, (lb_v, ub_v)
    )
    perr_v = np.sqrt(np.diag(pcov_v))
    R2_v   = r2(Vel, vel_model(t, *popt_v))

    # ── Position (warm-started from velocity) ─────────────────────────────
    Uinf_v, tao_v, c_v = popt_v
    p0_p = [Uinf_v, tao_v, c_v, float(Trj[0])]
    lb_p = [0.0,   1e-4,  t[0],  -10.0]
    ub_p = [max(5 * Uinf0, 1.0), t_range, t[-1], float(Trj.max()) + 10.0]

    popt_p, pcov_p, _, _ = _robust_curve_fit(
        pos_model, t, Trj, p0_p, (lb_p, ub_p)
    )
    perr_p = np.sqrt(np.diag(pcov_p))
    R2_p   = r2(Trj, pos_model(t, *popt_p))

    result = {
        "A_vel_Uinf":     popt_v[0],
        "A_vel_tao":      popt_v[1],
        "A_vel_c":        popt_v[2],
        "A_vel_R2":       R2_v,
        "A_vel_Uinf_err": perr_v[0],
        "A_vel_tao_err":  perr_v[1],
        "A_pos_Uinf":     popt_p[0],
        "A_pos_tao":      popt_p[1],
        "A_pos_d":        popt_p[2],
        "A_pos_c":        popt_p[3],
        "A_pos_R2":       R2_p,
        "A_pos_Uinf_err": perr_p[0],
        "A_pos_tao_err":  perr_p[1],
    }
    return result, popt_v, popt_p


# ─────────────────────────────────────────────────────────────────────────────
# Strategy B — joint fit (shared Uinf, tao)
# ─────────────────────────────────────────────────────────────────────────────

def fit_strategy_B(t, Vel, Trj, init_vel_params):
    Uinf0, tao0, t0 = init_vel_params
    s0_init  = float(Trj[0])
    t_range  = t[-1] - t[0]

    sigma_v = Vel.std() + 1e-12
    sigma_s = Trj.std() + 1e-12

    def residuals(params):
        Uinf, tao, t0_, s0 = params
        if Uinf <= 0 or tao <= 0:
            return np.full(2 * len(t), 1e10)
        v_pred = vel_model(t, Uinf, tao, t0_)
        s_pred = pos_model(t, Uinf, tao, t0_, s0)
        return np.concatenate([
            (v_pred - Vel) / sigma_v,
            (s_pred - Trj) / sigma_s,
        ])

    x0       = [Uinf0, tao0, t0,  s0_init]
    bounds_lo = [0.0,   1e-4,  t[0], -10.0]
    bounds_hi = [max(5 * Uinf0, 1.0), t_range, t[-1], float(Trj.max()) + 10.0]

    res = least_squares(
        residuals, x0,
        bounds=(bounds_lo, bounds_hi),
        method="trf", max_nfev=30000
    )

    Uinf_b, tao_b, t0_b, s0_b = res.x

    # Approximate standard errors from Jacobian
    try:
        J   = res.jac
        cov = np.linalg.inv(J.T @ J) * (np.sum(res.fun ** 2) / max(len(res.fun) - 4, 1))
        perr = np.sqrt(np.abs(np.diag(cov)))
    except Exception:
        perr = [np.nan] * 4

    v_fit = vel_model(t, Uinf_b, tao_b, t0_b)
    s_fit = pos_model(t, Uinf_b, tao_b, t0_b, s0_b)

    result = {
        "B_Uinf":     Uinf_b,
        "B_tao":      tao_b,
        "B_t0":       t0_b,
        "B_s0":       s0_b,
        "B_vel_R2":   r2(Vel, v_fit),
        "B_pos_R2":   r2(Trj, s_fit),
        "B_Uinf_err": perr[0],
        "B_tao_err":  perr[1],
    }
    return result, res.x


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────

def plot_trial(
    t_raw, Vel_raw, Trj_raw,
    t_fit, Vel_fit, Trj_fit,
    popt_v, popt_p, B_params,
    A_res, B_res,
    metadata,
    out_path,
):
    t_curve = np.linspace(t_raw.min(), t_raw.max(), 600)
    Uinf_b, tao_b, t0_b, s0_b = B_params

    fig, axes = plt.subplots(2, 1, figsize=(11, 8.6), sharex=True)

    # Title: filename on top line, metadata on second line
    stem = Path(out_path).stem
    meta_line = (
        f"freq = {metadata.get('freq', float('nan')):.2f} Hz   |   "
        f"amp = {metadata.get('amp', float('nan')):.2f}   |   "
        f"COT = {metadata.get('cot', float('nan')):.3f}   |   "
        f"trial_id = {metadata.get('trial_id', '?')}"
    )
    fig.suptitle(
        f"{stem}\n{meta_line}",
        fontsize=10,
        fontweight="normal",
        y=0.995,
    )

    # ── Position subplot ──────────────────────────────────────────────────
    ax = axes[0]
    ax.scatter(t_raw, Trj_raw, s=5, c="#cccccc", label="Raw", zorder=1, rasterized=True)
    ax.plot(t_fit, Trj_fit, "b-", lw=1.3, label="Preprocessed", zorder=2)
    ax.plot(
        t_curve, pos_model(t_curve, *popt_p),
        "r-", lw=2, zorder=3,
        label=(
            f"A: Uinf={popt_p[0]:.3f}  tao={popt_p[1]:.3f}  "
            f"d={popt_p[2]:.3f}  c={popt_p[3]:.3f}  R²={A_res['A_pos_R2']:.3f}"
        ),
    )
    ax.plot(
        t_curve, pos_model(t_curve, Uinf_b, tao_b, t0_b, s0_b),
        "g--", lw=2, zorder=3,
        label=(
            f"B: Uinf={Uinf_b:.3f}  tao={tao_b:.3f}  "
            f"t0={t0_b:.3f}  s0={s0_b:.3f}  R²={B_res['B_pos_R2']:.3f}"
        ),
    )
    ax.set_ylabel("Displacement (m)")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(True, alpha=0.3)

    # ── Velocity subplot ──────────────────────────────────────────────────
    ax = axes[1]
    ax.scatter(t_raw, Vel_raw, s=5, c="#cccccc", label="Raw", zorder=1, rasterized=True)
    ax.plot(t_fit, Vel_fit, "b-", lw=1.3, label="Preprocessed", zorder=2)
    ax.plot(
        t_curve, vel_model(t_curve, *popt_v),
        "r-", lw=2, zorder=3,
        label=(
            f"A: Uinf={popt_v[0]:.3f}  tao={popt_v[1]:.3f}  "
            f"c={popt_v[2]:.3f}  R²={A_res['A_vel_R2']:.3f}"
        ),
    )
    ax.plot(
        t_curve, vel_model(t_curve, Uinf_b, tao_b, t0_b),
        "g--", lw=2, zorder=3,
        label=(
            f"B: Uinf={Uinf_b:.3f}  tao={tao_b:.3f}  "
            f"t0={t0_b:.3f}  R²={B_res['B_vel_R2']:.3f}"
        ),
    )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Speed (m/s)")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Per-file processing
# ─────────────────────────────────────────────────────────────────────────────

def process_file(h5_path, plot_dir):
    t, Vel, Trj, metadata, tracking_lost_times = load_file(h5_path)
    n_raw = len(t)

    # Multi-stage preprocessing (tracking-lost guard → physical filter → Hampel)
    t_Vc, Vel_c = preprocess_signal(t, Vel, tracking_lost_times, kind="vel")
    t_Tc, Trj_c = preprocess_signal(t, Trj, tracking_lost_times, kind="pos")

    # Use the intersection of surviving time points
    t_common = np.intersect1d(t_Vc, t_Tc)
    if len(t_common) < 20:
        raise ValueError(f"Only {len(t_common)} common clean points — too few to fit.")

    idx_v = np.isin(t_Vc, t_common)
    idx_s = np.isin(t_Tc, t_common)

    t_fit   = t_Vc[idx_v]
    Vel_fit = Vel_c[idx_v]
    Trj_fit = Trj_c[idx_s]

    n_removed = n_raw - len(t_fit)

    # Strategy A
    A_res, popt_v, popt_p = fit_strategy_A(t_fit, Vel_fit, Trj_fit)

    # Strategy B, warm-started from A's velocity params
    B_res, B_params = fit_strategy_B(t_fit, Vel_fit, Trj_fit, popt_v)

    # Plot
    stem      = Path(h5_path).stem
    plot_path = os.path.join(plot_dir, stem + ".png")
    plot_trial(
        t, Vel, Trj,
        t_fit, Vel_fit, Trj_fit,
        popt_v, popt_p, B_params,
        A_res, B_res,
        metadata,
        plot_path,
    )

    row = {
        "filename":  Path(h5_path).name,
        "n_points":  n_raw,
        "n_removed": n_removed,
        "P_mean":    metadata.get("_P_mean", np.nan),
    }
    # Carry experiment settings into the CSV
    for key in ("freq", "amp", "cot", "n_burst", "t_coast",
                "duration", "trial_id", "start_time"):
        if key in metadata:
            row[key] = metadata[key]

    row.update(A_res)
    row.update(B_res)
    return row


# ─────────────────────────────────────────────────────────────────────────────
# COT vs frequency analysis
# ─────────────────────────────────────────────────────────────────────────────

def cot_model_ushape(f, a, b, c):
    """U-shaped model:  COT(f) = a/f + b*f + c"""
    return a / f + b * f + c


def cot_model_quadratic(f, a, b, c):
    """Quadratic model:  COT(f) = a*f² + b*f + c"""
    return a * f ** 2 + b * f + c


def _fit_cot_group(freqs, cots):
    """
    Fit both U-shape and quadratic to (freq, cot) points.
    Returns a dict with params, R², optimal freq and minimum COT for each.
    """
    out = {}

    # ── U-shape: a/f + b*f + c ────────────────────────────────────────────
    try:
        p0 = [np.max(cots) * np.min(freqs), 1.0, np.min(cots) * 0.5]
        popt, _ = curve_fit(
            cot_model_ushape, freqs, cots, p0=p0,
            bounds=([0, 0, -np.inf], [np.inf, np.inf, np.inf]),
            maxfev=20000,
        )
        a, b, c = popt
        R2      = r2(cots, cot_model_ushape(freqs, *popt))
        f_opt   = float(np.sqrt(a / b)) if b > 0 else np.nan
        cot_min = float(2 * np.sqrt(a * b) + c) if (a > 0 and b > 0) else np.nan
        out["ushape"] = dict(a=a, b=b, c=c, R2=R2, f_opt=f_opt, cot_min=cot_min)
    except Exception as exc:
        out["ushape"] = dict(a=np.nan, b=np.nan, c=np.nan,
                             R2=np.nan, f_opt=np.nan, cot_min=np.nan,
                             error=str(exc))

    # ── Quadratic: a*f² + b*f + c ─────────────────────────────────────────
    try:
        popt = np.polyfit(freqs, cots, 2)            # [a, b, c]
        a, b, c = popt
        R2      = r2(cots, cot_model_quadratic(freqs, *popt))
        f_opt   = float(-b / (2 * a)) if a > 0 else np.nan
        cot_min = float(c - b ** 2 / (4 * a)) if a > 0 else np.nan
        out["quadratic"] = dict(a=a, b=b, c=c, R2=R2,
                                f_opt=f_opt, cot_min=cot_min)
    except Exception as exc:
        out["quadratic"] = dict(a=np.nan, b=np.nan, c=np.nan,
                                R2=np.nan, f_opt=np.nan, cot_min=np.nan,
                                error=str(exc))

    return out


def analyze_uinf_vs_freq(df, results_dir):
    """
    Scatter plot of Uinf (A_vel_Uinf) vs tail-beat frequency.
    One subplot per trial_id group (amp=0.46 and amp=1.0).
    """
    needed = {"freq", "A_vel_Uinf", "n_burst", "trial_id", "amp"}
    if not needed.issubset(df.columns):
        print("[Uinf] Required columns missing — skipping Uinf–freq analysis.")
        return

    work = df.dropna(subset=["freq", "A_vel_Uinf", "n_burst", "trial_id"]).copy()
    work["trial_id"] = work["trial_id"].astype(int)
    work["n_burst"]  = work["n_burst"].astype(int)

    mainstream = work.groupby("trial_id")["n_burst"].agg(
        lambda x: int(x.mode().iloc[0])
    )
    mask = work.apply(
        lambda r: r["n_burst"] == mainstream[int(r["trial_id"])], axis=1
    )
    work = work[mask]

    trial_ids = sorted(work["trial_id"].unique())
    if not trial_ids:
        print("[Uinf] no data after filtering.")
        return

    print(f"\n[Uinf] scatter plot on {len(work)} trial(s)")

    fig, axes = plt.subplots(
        len(trial_ids), 1, figsize=(10, 4.2 * len(trial_ids)), squeeze=False
    )
    axes = axes.flatten()
    scatter_colors = ["#1f77b4", "#ff7f0e"]

    for ax, tid, color in zip(axes, trial_ids, scatter_colors):
        grp   = work[work["trial_id"] == tid].sort_values("freq")
        freq  = grp["freq"].to_numpy(dtype=float)
        Ui    = grp["A_vel_Uinf"].to_numpy(dtype=float)
        amp_v = grp["amp"].iloc[0]

        ax.scatter(freq, Ui, s=60, c=color, edgecolor="k", zorder=3)
        ax.set_title(
            f"trial_id = {tid}   (amp = {amp_v},  n = {len(grp)})",
            fontsize=11,
        )
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Uinf (m/s)")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = results_dir / "uinf_vs_freq.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Uinf] plot saved  → {plot_path}")


def analyze_power_vs_freq(df, results_dir):
    """
    Scatter plot of average electrical power (middle MID_FRAC of each trial)
    vs tail-beat frequency.  One subplot per trial_id group (amp=0.46, amp=1.0).
    """
    needed = {"freq", "P_mean", "n_burst", "trial_id", "amp"}
    if not needed.issubset(df.columns):
        print("[Power] Required columns missing — skipping power–freq analysis.")
        return

    work = df.dropna(subset=["freq", "P_mean", "n_burst", "trial_id"]).copy()
    work["trial_id"] = work["trial_id"].astype(int)
    work["n_burst"]  = work["n_burst"].astype(int)

    mainstream = work.groupby("trial_id")["n_burst"].agg(
        lambda x: int(x.mode().iloc[0])
    )
    mask = work.apply(
        lambda r: r["n_burst"] == mainstream[int(r["trial_id"])], axis=1
    )
    work = work[mask]

    trial_ids = sorted(work["trial_id"].unique())
    if not trial_ids:
        print("[Power] no data after filtering.")
        return

    print(f"\n[Power] scatter plot on {len(work)} trial(s)")

    fig, axes = plt.subplots(
        len(trial_ids), 1, figsize=(10, 4.2 * len(trial_ids)), squeeze=False
    )
    axes = axes.flatten()
    scatter_colors = ["#9467bd", "#8c564b"]

    for ax, tid, color in zip(axes, trial_ids, scatter_colors):
        grp   = work[work["trial_id"] == tid].sort_values("freq")
        freq  = grp["freq"].to_numpy(dtype=float)
        P     = grp["P_mean"].to_numpy(dtype=float)
        amp_v = grp["amp"].iloc[0]

        ax.scatter(freq, P, s=60, c=color, edgecolor="k", zorder=3,
                   label=f"data (n={len(grp)})")

        f_line = np.linspace(0.0, freq.max(), 200)
        P0     = P_IDLE.get(tid)

        # Free linear fit  P = m*f + b  (reference, dashed)
        if len(grp) >= 2:
            m, b = np.polyfit(freq, P, 1)
            R2   = r2(P, m * freq + b)
            ax.plot(f_line, m * f_line + b, "--", c="gray", lw=1.5, zorder=2,
                    label=f"free linear: {m:.3f}·f + {b:.3f}   R²={R2:.3f}")

        # Fixed-intercept linear  P = P0 + k*f  (least squares through f=0,P0)
        if P0 is not None and len(grp) >= 1:
            k   = np.sum((P - P0) * freq) / np.sum(freq ** 2)
            R2k = r2(P, P0 + k * freq)
            ax.plot(f_line, P0 + k * f_line, "-", c=color, lw=2.0, zorder=3,
                    label=f"fixed: {P0:.3f} + {k:.3f}·f   R²={R2k:.3f}")

        # Power law  P = P0 + a*f^p  (captures steep low-f rise)
        if P0 is not None and len(grp) >= 3:
            try:
                popt, _ = curve_fit(
                    lambda f, a, p: P0 + a * f ** p, freq, P,
                    p0=[1.0, 1.0], bounds=([0, 0.3], [np.inf, 4.0]), maxfev=20000
                )
                a, p = popt
                R2p  = r2(P, P0 + a * freq ** p)
                ax.plot(f_line, P0 + a * f_line ** p, "-", c="k", lw=1.6, zorder=2,
                        label=f"power law: {P0:.3f} + {a:.3f}·f^{p:.2f}   R²={R2p:.3f}")
            except Exception as exc:
                print(f"[Power] trial {tid} power-law fit failed: {exc}")

        if P0 is not None:
            ax.plot(0.0, P0, "*", c="red", markersize=14, zorder=5,
                    label=f"measured idle = {P0:.3f} W")
        ax.legend(fontsize=8.5, loc="upper left")

        ax.set_title(
            f"trial_id = {tid}   (amp = {amp_v},  n = {len(grp)})",
            fontsize=11,
        )
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel(f"Average power, mid {int(MID_FRAC*100)}% (W)")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = results_dir / "power_vs_freq.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Power] plot saved  → {plot_path}")


def analyze_re_vs_tao(df, results_dir):
    """
    Scatter plot of Reynolds number vs tao.

    Re = Uinf * L / nu
      Uinf : A_vel_Uinf (m/s)
      L    : body length — 0.41 m for trial_id=0, 0.38 m for trial_id=1
      nu   : kinematic viscosity of water ~ 1e-6 m^2/s
    """
    nu = 1e-6  # kinematic viscosity of water (m^2/s)
    body_length = {0: 0.41, 1: 0.38}

    needed = {"A_vel_Uinf", "A_vel_tao", "n_burst", "trial_id", "amp"}
    if not needed.issubset(df.columns):
        print("[Re] Required columns missing — skipping Re–tao analysis.")
        return

    work = df.dropna(subset=["A_vel_Uinf", "A_vel_tao", "n_burst", "trial_id"]).copy()
    work["trial_id"] = work["trial_id"].astype(int)
    work["n_burst"]  = work["n_burst"].astype(int)

    mainstream = work.groupby("trial_id")["n_burst"].agg(
        lambda x: int(x.mode().iloc[0])
    )
    mask = work.apply(
        lambda r: r["n_burst"] == mainstream[int(r["trial_id"])], axis=1
    )
    work = work[mask]

    trial_ids = sorted(work["trial_id"].unique())
    if not trial_ids:
        print("[Re] no data after filtering.")
        return

    print(f"\n[Re] scatter plot on {len(work)} trial(s)")

    scatter_styles = {
        0: dict(color="#1f77b4", marker="o"),
        1: dict(color="#ff7f0e", marker="s"),
    }

    fig, ax = plt.subplots(figsize=(8, 5))

    for tid in trial_ids:
        grp   = work[work["trial_id"] == tid]
        L     = body_length.get(tid, 0.40)
        Uinf  = grp["A_vel_Uinf"].to_numpy(dtype=float)
        tao   = grp["A_vel_tao"].to_numpy(dtype=float)
        amp_v = grp["amp"].iloc[0]
        Re    = Uinf * L / nu
        style = scatter_styles.get(tid, dict(color="gray", marker="o"))

        ax.scatter(Re, tao, s=60, edgecolor="k", zorder=3,
                   label=f"trial_id={tid}  (amp={amp_v}, L={L} m, n={len(grp)})",
                   **style)

    ax.set_xlabel("Reynolds number  (Re = Uinf · L / ν)")
    ax.set_ylabel("tao (s)")
    ax.legend(fontsize=9, loc="best")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = results_dir / "re_vs_tao.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Re] plot saved  → {plot_path}")


def analyze_re_vs_normtao(df, results_dir):
    """
    Scatter plot of Reynolds number vs normalized tao.

    Re        = Uinf * L / nu
    tao_norm  = Uinf * tao / L      (body lengths traveled in one time constant)

    L : 0.41 m for trial_id=0, 0.38 m for trial_id=1
    nu: kinematic viscosity of water ~ 1e-6 m^2/s
    """
    nu = 1e-6
    body_length = {0: 0.41, 1: 0.38}

    needed = {"A_vel_Uinf", "A_vel_tao", "n_burst", "trial_id", "amp"}
    if not needed.issubset(df.columns):
        print("[Re-tau*] Required columns missing — skipping.")
        return

    work = df.dropna(subset=["A_vel_Uinf", "A_vel_tao", "n_burst", "trial_id"]).copy()
    work["trial_id"] = work["trial_id"].astype(int)
    work["n_burst"]  = work["n_burst"].astype(int)

    mainstream = work.groupby("trial_id")["n_burst"].agg(
        lambda x: int(x.mode().iloc[0])
    )
    mask = work.apply(
        lambda r: r["n_burst"] == mainstream[int(r["trial_id"])], axis=1
    )
    work = work[mask]

    trial_ids = sorted(work["trial_id"].unique())
    if not trial_ids:
        print("[Re-tau*] no data after filtering.")
        return

    print(f"\n[Re-tau*] scatter plot on {len(work)} trial(s)")

    scatter_styles = {
        0: dict(color="#1f77b4", marker="o"),
        1: dict(color="#ff7f0e", marker="s"),
    }

    fig, ax = plt.subplots(figsize=(8, 5))

    for tid in trial_ids:
        grp     = work[work["trial_id"] == tid]
        L       = body_length.get(tid, 0.40)
        Uinf    = grp["A_vel_Uinf"].to_numpy(dtype=float)
        tao     = grp["A_vel_tao"].to_numpy(dtype=float)
        amp_v   = grp["amp"].iloc[0]
        Re      = Uinf * L / nu
        tao_n   = Uinf * tao / L
        style   = scatter_styles.get(tid, dict(color="gray", marker="o"))

        ax.scatter(Re, tao_n, s=60, edgecolor="k", zorder=3,
                   label=f"trial_id={tid}  (amp={amp_v}, L={L} m, n={len(grp)})",
                   **style)

    ax.set_xlabel("Reynolds number  (Re = Uinf · L / ν)")
    ax.set_ylabel(r"Normalized $\tau$  ($U_\infty\,\tau\,/\,L$)")
    ax.legend(fontsize=9, loc="best")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = results_dir / "re_vs_normtao.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Re-tau*] plot saved  → {plot_path}")


def analyze_tao_vs_freq(df, results_dir):
    """
    Scatter plot of tao (A_vel_tao) vs tail-beat frequency.
    One subplot per trial_id group (amp=0.46 and amp=1.0).
    """
    needed = {"freq", "A_vel_tao", "n_burst", "trial_id", "amp"}
    if not needed.issubset(df.columns):
        print("[tao] Required columns missing — skipping tao–freq analysis.")
        return

    work = df.dropna(subset=["freq", "A_vel_tao", "n_burst", "trial_id"]).copy()
    work["trial_id"] = work["trial_id"].astype(int)
    work["n_burst"]  = work["n_burst"].astype(int)

    mainstream = work.groupby("trial_id")["n_burst"].agg(
        lambda x: int(x.mode().iloc[0])
    )
    mask = work.apply(
        lambda r: r["n_burst"] == mainstream[int(r["trial_id"])], axis=1
    )
    work = work[mask]

    trial_ids = sorted(work["trial_id"].unique())
    if not trial_ids:
        print("[tao] no data after filtering.")
        return

    print(f"\n[tao] scatter plot on {len(work)} trial(s)")

    fig, axes = plt.subplots(
        len(trial_ids), 1, figsize=(10, 4.2 * len(trial_ids)), squeeze=False
    )
    axes = axes.flatten()
    scatter_colors = ["#2ca02c", "#d62728"]

    for ax, tid, color in zip(axes, trial_ids, scatter_colors):
        grp   = work[work["trial_id"] == tid].sort_values("freq")
        freq  = grp["freq"].to_numpy(dtype=float)
        tao   = grp["A_vel_tao"].to_numpy(dtype=float)
        amp_v = grp["amp"].iloc[0]

        ax.scatter(freq, tao, s=60, c=color, edgecolor="k", zorder=3)
        ax.set_title(
            f"trial_id = {tid}   (amp = {amp_v},  n = {len(grp)})",
            fontsize=11,
        )
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("tao (s)")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = results_dir / "tao_vs_freq.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[tao] plot saved  → {plot_path}")


def analyze_cot_vs_freq(df, results_dir):
    """
    Filter, fit COT–frequency per trial group, save plot + CSV.

    Filtering rule: within each trial_id, keep only rows whose n_burst
    equals the group's mode (dominant protocol).
    """
    needed = {"freq", "cot", "n_burst", "trial_id", "amp"}
    if not needed.issubset(df.columns):
        print("[COT] Required columns missing — skipping COT–freq analysis.")
        return

    work = df.dropna(subset=["freq", "cot", "n_burst", "trial_id"]).copy()
    work["trial_id"] = work["trial_id"].astype(int)
    work["n_burst"]  = work["n_burst"].astype(int)

    # For each trial_id, keep only the mainstream n_burst
    mainstream = work.groupby("trial_id")["n_burst"].agg(
        lambda x: int(x.mode().iloc[0])
    )
    mask = work.apply(
        lambda r: r["n_burst"] == mainstream[int(r["trial_id"])],
        axis=1,
    )
    excluded = work[~mask]
    work = work[mask]

    print(f"\n[COT] mainstream n_burst per trial_id: {mainstream.to_dict()}")
    print(f"[COT] excluded {len(excluded)} row(s) for non-mainstream n_burst")
    print(f"[COT] fitting on {len(work)} trial(s)")

    trial_ids = sorted(work["trial_id"].unique())
    if len(trial_ids) == 0:
        print("[COT] no data to fit.")
        return

    # Plot: one subplot per trial_id
    fig, axes = plt.subplots(
        len(trial_ids), 1, figsize=(10, 4.2 * len(trial_ids)),
        squeeze=False,
    )
    axes = axes.flatten()

    csv_rows = []
    colors   = {"ushape": "#d62728", "quadratic": "#2ca02c"}

    for ax, tid in zip(axes, trial_ids):
        grp = work[work["trial_id"] == tid].sort_values("freq")
        freqs = grp["freq"].to_numpy(dtype=float)
        cots  = grp["cot"].to_numpy(dtype=float)
        amp_v = grp["amp"].iloc[0] if len(grp) else float("nan")

        ax.scatter(freqs, cots, s=50, c="#1f77b4", edgecolor="k",
                   zorder=3, label=f"data (n={len(grp)})")

        if len(grp) < 4:
            ax.set_title(
                f"trial_id = {tid}  (amp = {amp_v})   — too few points to fit",
                fontsize=11,
            )
            ax.set_xlabel("Frequency (Hz)")
            ax.set_ylabel("COT")
            ax.grid(True, alpha=0.3)
            continue

        fits = _fit_cot_group(freqs, cots)
        f_curve = np.linspace(freqs.min() * 0.9, freqs.max() * 1.05, 400)

        # U-shape curve
        us = fits["ushape"]
        if not np.isnan(us["a"]):
            y_us = cot_model_ushape(f_curve, us["a"], us["b"], us["c"])
            ax.plot(
                f_curve, y_us, "-", c=colors["ushape"], lw=2, zorder=2,
                label=(
                    f"U-shape a/f+bf+c:  a={us['a']:.3f}, b={us['b']:.3f}, "
                    f"c={us['c']:.3f}  R²={us['R2']:.3f}\n"
                    f"    f*={us['f_opt']:.3f} Hz, COT_min={us['cot_min']:.3f}"
                ),
            )
            if not np.isnan(us["f_opt"]) and not np.isnan(us["cot_min"]):
                ax.axvline(us["f_opt"], color=colors["ushape"],
                           ls=":", lw=1, alpha=0.6)
                ax.plot(us["f_opt"], us["cot_min"], "o",
                        c=colors["ushape"], markersize=8, zorder=4)

        # Quadratic curve
        qd = fits["quadratic"]
        if not np.isnan(qd["a"]):
            y_qd = cot_model_quadratic(f_curve, qd["a"], qd["b"], qd["c"])
            ax.plot(
                f_curve, y_qd, "--", c=colors["quadratic"], lw=2, zorder=2,
                label=(
                    f"Quadratic af²+bf+c:  a={qd['a']:.3f}, b={qd['b']:.3f}, "
                    f"c={qd['c']:.3f}  R²={qd['R2']:.3f}\n"
                    f"    f*={qd['f_opt']:.3f} Hz, COT_min={qd['cot_min']:.3f}"
                ),
            )
            if not np.isnan(qd["f_opt"]) and not np.isnan(qd["cot_min"]):
                ax.axvline(qd["f_opt"], color=colors["quadratic"],
                           ls=":", lw=1, alpha=0.6)
                ax.plot(qd["f_opt"], qd["cot_min"], "s",
                        c=colors["quadratic"], markersize=8, zorder=4)

        ax.set_title(
            f"trial_id = {tid}   (amp = {amp_v}, n_burst = {mainstream[tid]})",
            fontsize=11,
        )
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("COT")
        ax.legend(fontsize=8, loc="best")
        ax.grid(True, alpha=0.3)

        for model_name, p in fits.items():
            csv_rows.append({
                "trial_id": tid,
                "amp":      amp_v,
                "n_burst":  mainstream[tid],
                "n_trials": len(grp),
                "model":    model_name,
                "a":        p["a"],
                "b":        p["b"],
                "c":        p["c"],
                "R2":       p["R2"],
                "f_opt":    p["f_opt"],
                "cot_min":  p["cot_min"],
            })

    plt.tight_layout()
    plot_path = results_dir / "cot_vs_freq.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # CSV of fit parameters
    cot_csv = results_dir / "cot_fit_parameters.csv"
    pd.DataFrame(csv_rows).to_csv(cot_csv, index=False, float_format="%.6f")

    print(f"[COT] plot saved  → {plot_path}")
    print(f"[COT] params CSV  → {cot_csv}")

    # Print a compact summary
    for row in csv_rows:
        print(
            f"  trial_id={row['trial_id']}  amp={row['amp']}  "
            f"{row['model']:<9}  R²={row['R2']:.3f}  "
            f"f*={row['f_opt']:.3f}  COT_min={row['cot_min']:.3f}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Fit fish intermittent swimming data (tanh / logcosh models)."
    )
    parser.add_argument(
        "--file", default=None,
        help="Process a single .h5 file (for debugging). "
             "Default: process all files in manual_trial/."
    )
    parser.add_argument(
        "--data-dir", default=None,
        help="Directory containing .h5 files. Default: <script_dir>/manual_trial/"
    )
    args = parser.parse_args()

    script_dir  = Path(__file__).parent.resolve()
    data_dir    = Path(args.data_dir) if args.data_dir else script_dir / "manual_trial"
    results_dir = script_dir / "results"
    plot_dir    = results_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    if args.file:
        files = [Path(args.file).resolve()]
    else:
        files = sorted(data_dir.glob("*.h5"))

    if not files:
        print(f"No .h5 files found in {data_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Processing {len(files)} file(s)  →  results in {results_dir}")
    print("-" * 70)

    rows = []
    for fp in files:
        print(f"  {fp.name} ... ", end="", flush=True)
        try:
            row = process_file(str(fp), str(plot_dir))
            rows.append(row)
            print(
                f"OK  "
                f"A vel R²={row['A_vel_R2']:.3f}  pos R²={row['A_pos_R2']:.3f}  "
                f"B vel R²={row['B_vel_R2']:.3f}  pos R²={row['B_pos_R2']:.3f}  "
                f"removed={row['n_removed']}"
            )
        except Exception as exc:
            print(f"FAILED — {exc}")
            traceback.print_exc()
            rows.append({"filename": fp.name})

    df = pd.DataFrame(rows)

    # Reorder columns: basic, experiment metadata, strategy A, strategy B
    first_cols = ["filename", "n_points", "n_removed"]
    meta_cols  = [c for c in ["freq", "amp", "cot", "n_burst", "t_coast",
                              "duration", "trial_id", "start_time"]
                  if c in df.columns]
    A_cols = [c for c in df.columns if c.startswith("A_")]
    B_cols = [c for c in df.columns if c.startswith("B_")]
    ordered = first_cols + meta_cols + A_cols + B_cols
    # Append any stragglers we didn't know about
    ordered += [c for c in df.columns if c not in ordered]
    df = df[ordered]

    csv_path = results_dir / "fit_parameters.csv"
    df.to_csv(csv_path, index=False, float_format="%.6f")

    print("-" * 70)
    print(f"CSV saved  → {csv_path}")
    print(f"Plots      → {plot_dir}/")
    print()

    # Summary table
    summary_cols = [
        "filename", "freq", "amp", "cot",
        "A_vel_Uinf", "A_vel_tao", "A_vel_R2",
        "A_pos_R2", "B_vel_R2", "B_pos_R2",
    ]
    available = [c for c in summary_cols if c in df.columns]
    print(df[available].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # ── Uinf vs frequency analysis ───────────────────────────────────────
    analyze_uinf_vs_freq(df, results_dir)
    analyze_power_vs_freq(df, results_dir)
    analyze_re_vs_tao(df, results_dir)
    analyze_re_vs_normtao(df, results_dir)
    analyze_tao_vs_freq(df, results_dir)

    # ── COT vs frequency analysis ────────────────────────────────────────
    analyze_cot_vs_freq(df, results_dir)


if __name__ == "__main__":
    main()
