#!/usr/bin/env python
"""
Route A: in-air vs in-water burst-energy decomposition (no torque sensor needed).

Drive the SAME burst command (matched freq, amp) twice -- once with the fish in
water, once held in air with the tail free -- and log V/I as usual. Then:

    E_dyn(air)   = electrical energy to MOVE the tail in air  (servo + structural
                   inertia: the "parasitic" overhead waveform shaping cannot fix)
    E_dyn(water) = electrical energy to move the tail in water
    E_hydro      = E_dyn(water) - E_dyn(air)                  (hydrodynamic work:
                   the part containing the Froude efficiency a waveform can touch)
    parasitic_frac = E_dyn(air) / E_dyn(water)

"E_dyn" = energy ABOVE the static-holding idle baseline (so it isolates the cost
of motion, not the standing electronics/holding draw).

Verdict heuristic:
    parasitic_frac -> 1  : losses are servo/structural; waveform optimization is futile.
    parasitic_frac small : hydrodynamics dominate; Froude efficiency has room -> Route B.

Usage:
    PY=~/miniconda3/envs/data-analysis/bin/python
    $PY servo_efficiency_routeA.py <air_dir> <water_dir>
        each dir = folder of .h5 logs (same h5 layout as experiment/data/).
"""
import sys, glob, os
import numpy as np
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCOL_FALLBACK = {"voltage": 2, "current": 3, "power": 4}  # used only if no column names
HOLD_SETTLE_S = 0.3   # skip this much after hold onset (burst->hold braking transient)


def _col(h, s, name):
    """Find a sensor column by name (sensor_columns dataset), else fallback index."""
    if "sensor_columns" in h:
        names = [x.decode() if isinstance(x, bytes) else str(x) for x in h["sensor_columns"][()]]
        if name in names:
            return s[:, names.index(name)]
    return s[:, SCOL_FALLBACK[name]]


def load_log(path):
    with h5py.File(path, "r") as h:
        s = h["sensor"][()]; st = h["sensor_time"][()]
        meta = dict(h["metadata"].attrs)
        V, I = _col(h, s, "voltage"), _col(h, s, "current")
        try:
            P = _col(h, s, "power")
        except Exception:
            P = V * I
    if np.median(P) <= 0:
        P = V * I
    return dict(t=st, P=P, V=V, I=I, meta=meta)


def is_accepted(meta):
    if str(meta.get("status", "")).lower() == "reject":
        return False
    if "accepted" in meta and not bool(meta["accepted"]):
        return False
    return True


def burst_window(t, P, meta):
    """Burst window + holding baseline, preferring metadata timing fields."""
    if "burst_start_s" in meta and "hold_start_s" in meta:
        b0, b1 = float(meta["burst_start_s"]), float(meta["hold_start_s"])
        mask = (t >= b0) & (t < b1)
        post = t >= (b1 + HOLD_SETTLE_S)         # holding draw, after braking transient
        if post.sum() < 3:                        # fall back to pre-burst hold
            post = t < max(b0 - 0.05, t[0] + 1e-6)
        base = np.median(P[post]) if post.sum() else np.median(P[~mask])
        return mask, base
    # fallback: power-threshold detection
    base = np.median(P[-max(int(0.2 * len(P)), 5):])
    mad = np.median(np.abs(P - base)) + 1e-9
    return P > base + 3.0 * mad, base


def energy_decomp(log):
    t, P = log["t"], log["P"]
    mask, base = burst_window(t, P, log["meta"])
    tb, Pb = t[mask], P[mask]
    if len(tb) < 4:
        return None
    dur = tb[-1] - tb[0]
    E_total = np.trapezoid(Pb, tb)
    E_idle = base * dur
    return dict(E_total=E_total, E_idle=E_idle, E_dyn=E_total - E_idle, dur=dur,
                base=base, freq=float(log["meta"].get("freq", np.nan)),
                amp=float(log["meta"].get("amp", np.nan)))


def aggregate(d):
    """Group accepted h5 files by (freq, amp); median per condition."""
    out, n_rej = {}, 0
    for p in sorted(glob.glob(os.path.join(d, "*.h5"))):
        try:
            log = load_log(p)
        except Exception as e:
            print("  skip %s (%s)" % (os.path.basename(p), e)); continue
        if not is_accepted(log["meta"]):
            n_rej += 1; continue
        r = energy_decomp(log)
        if r is None:
            continue
        out.setdefault((round(r["freq"], 2), round(r["amp"], 2)), []).append(r)
    if n_rej:
        print("  [%s] excluded %d reject/unaccepted file(s)" % (os.path.basename(d), n_rej))
    agg = {}
    for k, v in out.items():
        agg[k] = dict(n=len(v),
                      E_dyn=np.median([x["E_dyn"] for x in v]),
                      E_total=np.median([x["E_total"] for x in v]),
                      base=np.median([x["base"] for x in v]),
                      dur=np.median([x["dur"] for x in v]))
    return agg


def main():
    if len(sys.argv) < 3:
        print(__doc__); sys.exit(1)
    air_dir, water_dir = sys.argv[1], sys.argv[2]
    air, water = aggregate(air_dir), aggregate(water_dir)
    keys = sorted(set(air) & set(water))
    if not keys:
        print("No matched (freq, amp) conditions between air and water dirs.")
        print("  air conditions:  ", sorted(air))
        print("  water conditions:", sorted(water))
        sys.exit(1)

    print("\n%-6s %-6s | %-10s %-10s %-10s %-10s" %
          ("f[Hz]", "amp", "Edyn_air", "Edyn_water", "E_hydro", "parasitic%"))
    print("-" * 64)
    rows = []
    for k in keys:
        Ea, Ew = air[k]["E_dyn"], water[k]["E_dyn"]
        Eh = Ew - Ea
        frac = Ea / Ew if Ew > 0 else np.nan
        rows.append((k[0], k[1], Ea, Ew, Eh, frac))
        print("%-6.2f %-6.2f | %-10.3f %-10.3f %-10.3f %-9.0f%%" %
              (k[0], k[1], Ea, Ew, Eh, 100 * frac))

    rows = np.array(rows)
    fr = rows[:, 5]
    print("\nparasitic fraction (servo+structure / total motion energy):")
    print("  median=%.0f%%   range [%.0f%%, %.0f%%]"
          % (100 * np.median(fr), 100 * np.min(fr), 100 * np.max(fr)))
    if np.median(fr) > 0.7:
        print("  -> losses dominated by servo/structure: waveform optimization unlikely "
              "to move CoT. Stop here.")
    elif np.median(fr) < 0.4:
        print("  -> hydrodynamics dominate motion energy: Froude efficiency has room "
              "-> proceed to Route B (joint mechanical power).")
    else:
        print("  -> mixed; Route B needed to decide.")

    # figure: stacked parasitic vs hydrodynamic energy per condition
    order = np.argsort(rows[:, 0] + 0.001 * rows[:, 1])
    rows = rows[order]
    labels = ["%.1f/%.2f" % (r[0], r[1]) for r in rows]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    ax[0].bar(x, rows[:, 2], label="parasitic (air: servo+structure)", color="C3")
    ax[0].bar(x, rows[:, 4], bottom=rows[:, 2], label="hydrodynamic (water-air)", color="C0")
    ax[0].set_xticks(x); ax[0].set_xticklabels(labels, rotation=90, fontsize=7)
    ax[0].set_ylabel("burst motion energy [J]"); ax[0].set_xlabel("freq / amp")
    ax[0].set_title("energy decomposition per condition"); ax[0].legend(fontsize=8)
    ax[1].plot(rows[:, 0], 100 * rows[:, 5], "o-")
    ax[1].set_xlabel("freq [Hz]"); ax[1].set_ylabel("parasitic fraction [%]")
    ax[1].axhline(70, ls="--", c="C3", alpha=.6); ax[1].axhline(40, ls="--", c="C0", alpha=.6)
    ax[1].set_title("parasitic fraction vs freq"); ax[1].grid(alpha=.3)
    fig.tight_layout()
    _root = os.environ.get("FISH_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    out = os.path.join(_root, "experiment/outputs/servo_routeA_decomp.png")
    fig.savefig(out, dpi=120)
    print("\nsaved figure:", out)


if __name__ == "__main__":
    main()
