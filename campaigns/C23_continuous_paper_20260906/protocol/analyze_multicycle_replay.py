"""Analyze all replay attempts using device events and complete measurement windows."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from firmware.replay import tick_delta


def read_jsonl(path):
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            break  # A power interruption may leave an incomplete final line.
    return records


def unique_series(t, values):
    t, values = np.asarray(t, dtype=float), np.asarray(values, dtype=float)
    valid = np.isfinite(t) & (np.isfinite(values) if values.ndim == 1 else np.isfinite(values).all(axis=1))
    t, values = t[valid], values[valid]
    t, index = np.unique(t, return_index=True)
    return t, values[index]


def clip_window(t, values, start, end, max_gap=0.2):
    if len(t) < 2 or start < t[0] or end > t[-1] or end <= start:
        raise ValueError("window endpoints not covered")
    lo, hi = max(0, np.searchsorted(t, start) - 1), min(len(t), np.searchsorted(t, end) + 1)
    if np.max(np.diff(t[lo:hi])) > max_gap:
        raise ValueError("data gap across measurement window")
    times = np.r_[start, t[(t > start) & (t < end)], end]
    if values.ndim == 1:
        out = np.interp(times, t, values)
    else:
        out = np.column_stack([np.interp(times, t, values[:, j]) for j in range(values.shape[1])])
    return times, out


def window_metrics(start, end, pose, power, speed, mass):
    vt, xy = clip_window(*pose, start, end)
    pt, watts = clip_window(*power, start, end)
    st, v = clip_window(*speed, start, end)
    distance = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())
    trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    energy = float(trapezoid(watts, pt))
    if distance <= 0 or energy < 0:
        raise ValueError("invalid distance/energy")
    duration = end - start
    return dict(start_s=start, end_s=end, duration_s=duration, distance_m=distance,
                energy_j=energy, mean_speed=distance/duration, mean_power=energy/duration,
                cot=energy/(mass*distance), start_speed=float(v[0]), end_speed=float(v[-1]),
                peak_speed=float(v.max()), closure=float((v[-1]-v[0])/max(v[0], 1e-9)),
                speed_cv=float(v.std(ddof=1)/max(v.mean(), 1e-9)),
                relative_slope_s=float(np.polyfit(st-st[0], v, 1)[0]/max(v.mean(), 1e-9)))


def beat_stability(t, speed, beats):
    """Return CV and drift of full-beat mean speeds, not within-beat ripple."""
    beats = max(1, int(beats))
    edges = np.linspace(t[0], t[-1], beats + 1)
    means = []
    for i, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
        mask = (t >= left) & (t < right if i < beats - 1 else t <= right)
        if mask.sum() < 3:
            raise ValueError("insufficient samples per beat")
        means.append(float(speed[mask].mean()))
    means = np.asarray(means)
    mean = float(means.mean())
    if beats == 1:
        return 0.0, 0.0
    centers = (edges[:-1] + edges[1:]) / 2
    return (float(means.std(ddof=1) / max(mean, 1e-9)),
            float(np.polyfit(centers - centers[0], means, 1)[0] / max(mean, 1e-9)))


def find_continuous_window(pose, speed, switch, stop, candidate, plan):
    """Select the earliest complete post-settle window meeting frozen criteria."""
    beats = int(plan["measure_beats"])
    duration = beats / candidate["continuous_freq"]
    earliest = switch + plan["settle_min_s"]
    candidates = speed[0][(speed[0] >= earliest) & (speed[0] + duration <= stop)]
    for start in candidates:
        end = float(start + duration)
        try:
            _, xy = clip_window(*pose, float(start), end)
            st, v = clip_window(*speed, float(start), end)
            mean_speed = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum() / duration)
            cv, slope = beat_stability(st, v, beats)
        except ValueError:
            continue
        if (abs(mean_speed / candidate["ref_mean_speed"] - 1) <= plan["steady_tolerance"]
                and cv <= plan["steady_cv"]
                and abs(slope) <= plan["steady_relative_slope_s"]):
            return float(start), end
    return None


def analyze_trial(folder):
    folder = Path(folder)
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    plan, c = meta["plan"], meta["parameters"]
    result = dict(label=meta["label"], status=meta["status"], mode=meta["mode"],
                  acquisition_pass=False, cycles=[], issues=[],
                  scientific_validity="pending waveform comparison and independent-repeat analysis")
    output = folder.parent.parent / "processed" / folder.name
    output.mkdir(parents=True, exist_ok=True)
    try:
        records = read_jsonl(folder / "samples.jsonl")
        statuses = [s for s in read_jsonl(folder / "firmware_status.jsonl") if s["token"] == meta["token"]]
        if not records or not statuses:
            raise ValueError("missing samples or replay acknowledgement")
        a = {k: np.asarray([s[k] for s in records]) for k in records[0]}
        offsets = np.array([s["received_monotonic"] - tick_delta(s["device_ms"], s["origin_ms"])/1000 for s in statuses])
        # Minimum observed receive delay is an approximation, not clock synchronization.
        origin_host = float(offsets.min())
        host_t0 = float(np.median(a["host_monotonic"] - a["t"]))
        result["clock_mapping"] = "device time for power/events; minimum receive-delay offset for vision"
        result["offset_spread_ms"] = float(np.ptp(offsets)*1000)
        vision_time = a["vision_t"] + host_t0 - origin_host
        origin_ms = statuses[-1]["origin_ms"]
        sensor_time = np.array([tick_delta(int(x), origin_ms)/1000 if np.isfinite(x) else math.nan for x in a["sensor_timestamp_ms"]])
        pose = unique_series(vision_time, a["position_world"])
        power = unique_series(sensor_time, a["P"])
        speed = unique_series(vision_time, a["control_speed"])
        events = statuses[-1]["events"]
        windows = []
        if meta["mode"] == "intermittent":
            starts = {int(cycle): ms/1000 for code, cycle, ms in events if code == 3}
            ends = {int(cycle): ms/1000 for code, cycle, ms in events if code == 5}
            windows = [(starts[i], ends[i]) for i in sorted(starts.keys() & ends.keys())]
            if len(windows) != meta["cycles"]:
                result["issues"].append("incomplete_cycles")
        else:
            host_events = json.loads((folder / "host_events.json").read_text(encoding="utf-8"))
            endpoints = {e["name"]: e["t"]+host_t0-origin_host for e in host_events}
            if "measure_start" in endpoints and "measure_end" in endpoints:
                windows = [(endpoints["measure_start"], endpoints["measure_end"])]
            else:
                switches = [ms/1000 for code, _, ms in events if code == 6]
                region = meta["region"]
                xy = np.asarray(a["position_world"], dtype=float)
                in_region = (np.isfinite(xy).all(axis=1)
                             & (xy[:, 0] >= region["x_min"]) & (xy[:, 0] <= region["x_max"])
                             & (xy[:, 1] >= region["y_min"]) & (xy[:, 1] <= region["y_max"])
                             & a["tracking_ok"] & a["udp_ok"])
                stop = float(np.max(vision_time[in_region])) if np.any(in_region) else -math.inf
                selected = (find_continuous_window(pose, speed, switches[0], stop, c, plan)
                            if switches else None)
                if selected:
                    windows = [selected]
                    result["window_selection"] = "earliest complete post-settle window meeting frozen criteria"
                else:
                    result["issues"].append("no_complete_steady_window")
        for i, (start, end) in enumerate(windows, 1):
            metrics = window_metrics(start, end, pose, power, speed, plan["mass_kg"])
            if meta["mode"] == "continuous":
                st, v = clip_window(*speed, start, end)
                metrics["beat_mean_speed_cv"], metrics["beat_mean_relative_slope_s"] = beat_stability(
                    st, v, plan["measure_beats"])
            metrics["cycle"] = i
            sample_mask = (a["t"] + host_t0 - origin_host >= start) & (a["t"] + host_t0 - origin_host <= end)
            for field, age_field, timeout in (("tracking_ok", "vision_age_s", plan["vision_timeout_s"]),
                                               ("udp_ok", "sensor_age_s", plan["sensor_timeout_s"])):
                values = a[field][sample_mask] & (a[age_field][sample_mask] <= timeout)
                fraction = float(values.mean()) if len(values) else 0.0
                metrics[field + "_fraction"] = fraction
                if fraction < 0.98:
                    result["issues"].append(f"{field}_coverage_below_98pct")
            if meta["mode"] == "intermittent":
                if abs(metrics["closure"]) > 0.05:
                    result["issues"].append(f"cycle_{i}_not_closed")
                if i == 1 and abs(metrics["start_speed"]/c["ui"] - 1) > plan["entry_tolerance"]:
                    result["issues"].append("startup_entry_speed_mismatch")
                if i == 1:
                    result["pilot_closure_pass"] = abs(metrics["closure"]) <= 0.03
                    result["suggested_coast_delta_s"] = 2.432 * (metrics["end_speed"] - c["ui"]) / max(c["ui"]*metrics["end_speed"], 1e-9)
            else:
                if abs(metrics["mean_speed"]/c["ref_mean_speed"] - 1) > plan["steady_tolerance"]:
                    result["issues"].append("continuous_speed_not_matched")
                if (metrics["beat_mean_speed_cv"] > plan["steady_cv"]
                        or abs(metrics["beat_mean_relative_slope_s"]) > plan["steady_relative_slope_s"]):
                    result["issues"].append("continuous_window_not_steady")
            result["cycles"].append(metrics)
        if result["cycles"]:
            energy = sum(w["energy_j"] for w in result["cycles"])
            distance = sum(w["distance_m"] for w in result["cycles"])
            duration = sum(w["duration_s"] for w in result["cycles"])
            result.update(cot=energy/(plan["mass_kg"]*distance), mean_speed=distance/duration,
                          energy_j=energy, distance_m=distance)
            later = result["cycles"][1:]
            result["cycles_2_to_N_cot_cv"] = (float(np.std([w["cot"] for w in later], ddof=1)/np.mean([w["cot"] for w in later])) if len(later) >= 2 else None)
            if meta["mode"] == "intermittent" and len(result["cycles"]) >= 2:
                starts = np.array([w["start_speed"] for w in result["cycles"]])
                slope = float(np.polyfit(np.arange(len(starts)), starts, 1)[0] / starts.mean())
                result["relative_start_speed_drift_per_cycle"] = slope
                if abs(slope) > 0.03:
                    result["issues"].append("cycle_start_speed_drift")
        if meta["status"] != "completed":
            result["issues"].append("run_not_completed")
        result["acquisition_pass"] = bool(windows) and not result["issues"]
    except (ValueError, KeyError, IndexError, OSError) as exc:
        result["issues"].append(str(exc))
    (output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    folders = [args.directory] if (args.directory / "metadata.json").exists() else sorted((args.directory / "raw_data").glob("*"))
    rows = []
    for folder in folders:
        if not (folder / "metadata.json").exists():
            continue
        result = analyze_trial(folder)
        rows.append({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in result.items() if k != "cycles"})
        print(result["label"], result["acquisition_pass"], result["issues"])
    if rows:
        target = folders[0].parent.parent / "processed" / "summary.csv"
        with target.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=sorted(set().union(*(r.keys() for r in rows))))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
