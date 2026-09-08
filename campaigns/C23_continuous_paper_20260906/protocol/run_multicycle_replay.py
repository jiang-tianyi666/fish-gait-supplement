"""V1.2 replay: firmware-timed cycles and high/low-frequency continuous controls."""
from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime
import json
import math
from pathlib import Path
import secrets
import shutil
import struct
import sys
import time

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from firmware.replay import (ARM, ARM_FMT, ENTER, QUERY, STARTUP, CONTINUOUS,
                             DONE, ABORT, decode_status, tick_delta)
from robofish.phase_a.hardware.interface import HardwareInterface


def speed_fit(history, stamp, position, window):
    if not math.isfinite(stamp) or not np.isfinite(position).all():
        return math.nan
    if history and stamp <= history[-1][0]:
        return history[-1][2]
    history.append((stamp, np.asarray(position), math.nan))
    while len(history) > 2 and history[0][0] < stamp - window:
        history.popleft()
    if len(history) < 3 or stamp - history[0][0] < window * 0.6:
        return math.nan
    t = np.array([p[0] - stamp for p in history])
    xy = np.array([p[1] for p in history])
    t -= t.mean()
    speed = float(np.linalg.norm(t @ (xy - xy.mean(axis=0)) / (t @ t)))
    history[-1] = (stamp, np.asarray(position), speed)
    return speed


def steady(samples, now, candidate, plan):
    beats = int(plan["steady_window_beats"])
    period = 1 / candidate["continuous_freq"]
    window = beats * period
    recent = [(t, v) for t, v in samples if t >= now - window and math.isfinite(v)]
    if len(recent) < 10 or recent[-1][0] - recent[0][0] < window * 0.9:
        return False
    t, v = np.asarray(recent).T
    edges = np.linspace(now - window, now, beats + 1)
    beat_means = []
    for i, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
        mask = (t >= left) & (t < right if i < beats - 1 else t <= right)
        if mask.sum() < 3:
            return False
        beat_means.append(v[mask].mean())
    beat_means = np.asarray(beat_means)
    mean = beat_means.mean()
    if beats == 1:
        cv = v.std(ddof=1) / max(mean, 1e-9)
        slope = np.polyfit(t - t[0], v, 1)[0]
    else:
        cv = beat_means.std(ddof=1) / max(mean, 1e-9)
        slope = np.polyfit((edges[:-1] + edges[1:]) / 2, beat_means, 1)[0]
    return bool(abs(mean / candidate["ref_mean_speed"] - 1) <= plan["steady_tolerance"]
                and cv <= plan["steady_cv"]
                and abs(slope) / max(mean, 1e-9) <= plan["steady_relative_slope_s"])


def safety(state, region, plan):
    xy = state["position_world"]
    if not state["tracking_ok"] or not np.isfinite(xy).all() or state["vision_age_s"] > plan["vision_timeout_s"]:
        return "tracking_loss"
    if not state["udp_ok"] or state["sensor_age_s"] > plan["sensor_timeout_s"]:
        return "udp_loss"
    if not np.isfinite(state["P"]):
        return "power_invalid"
    if not (region["x_min"] <= xy[0] <= region["x_max"] and region["y_min"] <= xy[1] <= region["y_max"]):
        return "boundary"
    return None


def validate(plan, config, candidates, modes, cycles):
    numeric = ("mass_kg", "rest_s", "boundary_margin_m", "startup_timeout_s", "run_timeout_s",
               "vision_timeout_s", "sensor_timeout_s", "speed_window_s", "entry_tolerance",
               "steady_tolerance", "steady_cv", "steady_relative_slope_s", "settle_min_s",
               "steady_window_beats", "measure_beats")
    for key in numeric:
        if not math.isfinite(float(plan[key])) or (key == "rest_s" and plan[key] < 0) or (
                key != "rest_s" and plan[key] <= 0):
            raise ValueError(f"invalid {key}")
    if "switch_ack_timeout_s" in plan and (
            not math.isfinite(float(plan["switch_ack_timeout_s"])) or plan["switch_ack_timeout_s"] <= 0):
        raise ValueError("invalid switch_ack_timeout_s")
    if int(plan["steady_window_beats"]) != plan["steady_window_beats"]:
        raise ValueError("steady_window_beats must be an integer")
    if not 1 <= cycles <= 10 or not 0 < plan["startup_timeout_s"] < plan["run_timeout_s"] <= 60:
        raise ValueError("invalid cycles/time limits")
    region = dict(config["experiment"]["pool_effective_region"])
    if not all(math.isfinite(float(v)) for v in region.values()):
        raise ValueError("nonfinite boundary")
    for axis in ("x", "y"):
        region[f"{axis}_min"] += plan["boundary_margin_m"]
        region[f"{axis}_max"] -= plan["boundary_margin_m"]
        if region[f"{axis}_min"] >= region[f"{axis}_max"]:
            raise ValueError("empty safety region")
    available = region["x_max"] - region["x_min"]
    for name in candidates:
        c = plan["candidates"][name]
        if not all(math.isfinite(float(v)) and v > 0 for v in c.values()):
            raise ValueError(f"{name}: invalid candidate")
        if not (0.1 <= c["freq"] <= 4 and 0.1 <= c["continuous_freq"] <= 4 and c["amp"] <= 0.46):
            raise ValueError("candidate outside firmware limits")
        if c["period_s"] <= 1 / c["freq"]:
            raise ValueError("coast duration must be positive")
        distance = c["startup_dist_m"] + cycles * c["cycle_dist_m"]
        print(f"{name}: 1 beat={1/c['freq']:.4f}s, coast={c['period_s']-1/c['freq']:.4f}s, "
              f"N={cycles}, reference distance={distance:.3f}m, usable={available:.3f}m")
        if "intermittent" in modes and distance > available:
            raise ValueError(f"{name}: reference distance exceeds safe region; recalibrate or reduce cycles")
    return region


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def discard_trial(folder):
    run = folder.parent.parent.resolve()
    if folder.parent.name != "raw_data" or run.parent != (ROOT / "experiments").resolve():
        raise ValueError(f"refusing to discard unexpected path: {folder}")
    for target in (folder, run / "processed" / folder.name):
        if target.exists():
            shutil.rmtree(target)


def run_one(hw, plan, c, name, mode, cycles, repeat, attempt, region, output):
    label = f"{name}_{mode}_r{repeat:02d}_a{attempt:02d}_{datetime.now():%H%M%S_%f}"
    folder = output / "raw_data" / label
    folder.mkdir(parents=True)
    token = secrets.randbelow(2**31 - 1) + 1
    meta = dict(label=label, candidate=name, mode=mode, repeat=repeat, attempt=attempt,
                parameters=c, plan=plan, cycles=cycles, token=token, region=region,
                status="incomplete", accepted=False)
    write_json(folder / "metadata.json", meta)
    latest = {}
    samples, host_events = [], []
    history = deque(maxlen=120)
    stream_file = (folder / "samples.jsonl").open("x", encoding="utf-8")
    status_file = (folder / "firmware_status.jsonl").open("x", encoding="utf-8")

    def receive(data):
        try:
            record = decode_status(data)
            record["received_monotonic"] = time.perf_counter()
            status_file.write(json.dumps(record) + "\n")
            status_file.flush()
            latest.update(record)
        except Exception as exc:
            latest["error"] = str(exc)

    hw.udp.auxiliary_callback = receive
    armed = False
    finish_at = None
    startup_enter_sent = False
    enter_first_wall = None
    entry_attempts = 0
    try:
        hw.prepare_trial_state()
        hw.begin_trial_io()
        hw.send_coast_command()
        hw.send_ping_command()
        hw.udp.send_replay_payload(bytes([QUERY]))
        if not hw.wait_for_tracking_ready(timeout_s=3):
            raise RuntimeError("tracking_not_ready")
        hw.send_ping_command()
        if not hw.wait_for_fresh_sensor(timeout_s=1):
            raise RuntimeError("telemetry_not_ready")
        deadline = time.perf_counter() + 1
        while not latest and time.perf_counter() < deadline:
            hw.udp.send_replay_payload(bytes([QUERY]))
            time.sleep(0.05)
        if not latest or "error" in latest:
            raise RuntimeError("replay_firmware_missing: install main.py and replay.py first")
        hw.send_servo_config()
        payload = struct.pack(ARM_FMT, ARM, token, int(mode == "continuous"), c["freq"],
                              c["continuous_freq"], c["amp"], 1, c["period_s"], cycles,
                              plan["startup_timeout_s"], plan["run_timeout_s"])
        start_wall = time.perf_counter()
        last_arm = -math.inf
        last_enter = -math.inf
        last_ping = -math.inf
        phase = None
        for state in hw.stream_state():
            wall = time.perf_counter()
            state = dict(state)
            state["host_monotonic"] = wall
            v = speed_fit(history, state["vision_t"], state["position_world"], plan["speed_window_s"])
            state["control_speed"] = v
            samples.append(state)
            stream_file.write(json.dumps(state) + "\n")
            stream_file.flush()
            failure = safety(state, region, plan)
            if failure:
                if failure == "boundary" and mode == "continuous" and phase == CONTINUOUS:
                    host_events.append(dict(name="continuous_end", t=state["t"], reason=failure))
                    meta["status"] = "completed"
                else:
                    meta["status"] = failure
                break
            if wall - start_wall > plan["run_timeout_s"] + 2:
                meta["status"] = "host_timeout"
                break
            if finish_at is not None:
                if wall >= finish_at:
                    break
                if wall - last_ping >= 0.05:
                    hw.send_ping_command()
                    last_ping = wall
                continue
            if not armed:
                if not math.isfinite(v) or state["t"] < 0.5:
                    if wall - last_ping >= 0.05:
                        hw.send_ping_command()
                        last_ping = wall
                    continue
                if v > 0.03:
                    raise RuntimeError("fish_not_at_rest")
                required = c["startup_dist_m"] + cycles * c["cycle_dist_m"]
                if mode == "intermittent" and state["position_world"][0] + required > region["x_max"]:
                    raise RuntimeError("insufficient_forward_distance_from_actual_start")
                hw.udp.send_replay_payload(payload)
                last_arm = wall
                armed = True
                host_events.append(dict(name="arm_sent", t=state["t"], speed=v))
            # Keep the lease alive without flooding the firmware's UDP receive queue.
            # ENTER also refreshes the lease and is sent before the next PING below.
            if latest.get("token") != token:
                if wall - last_arm > 0.15:
                    hw.udp.send_replay_payload(payload)
                    last_arm = wall
                if wall - start_wall > 2:
                    raise RuntimeError("firmware_arm_not_acknowledged")
                continue
            if wall - latest["received_monotonic"] > 0.25:
                raise RuntimeError("firmware_status_timeout")
            if latest["phase"] != phase:
                phase = latest["phase"]
                print(f"[{label}] phase={phase} speed={v:.3f}m/s")
            if phase == ABORT:
                meta["status"] = "firmware_abort"
                break
            if phase == DONE:
                meta["status"] = "completed"
                finish_at = wall + 0.5
                continue
            target = c.get("startup_switch_speed", c["ui"]) if mode == "intermittent" else c["continuous_switch_speed"]
            if phase == STARTUP and ((math.isfinite(v) and v >= target) or startup_enter_sent):
                if wall - last_enter >= 0.05:
                    hw.udp.send_replay_payload(struct.pack("<BI", ENTER, token))
                    last_enter = wall
                    entry_attempts += 1
                    if not startup_enter_sent:
                        host_events.append(dict(name="entry_requested", t=state["t"], speed=v))
                        enter_first_wall = wall
                    startup_enter_sent = True
                ack_timeout = plan.get("switch_ack_timeout_s", 1.0)
                if enter_first_wall is not None and wall - enter_first_wall > ack_timeout:
                    host_events.append(dict(name="entry_unacknowledged", t=state["t"],
                                            attempts=entry_attempts))
                    meta["status"] = "switch_not_acknowledged"
                    break
            elif wall - last_ping >= 0.05:
                hw.send_ping_command()  # Lease only follows a fresh, safe observation.
                last_ping = wall
            if startup_enter_sent and phase != STARTUP and not any(
                    e["name"] == "entry_confirmed" for e in host_events):
                host_events.append(dict(name="entry_confirmed", t=state["t"],
                                        attempts=entry_attempts, phase=phase))
            if phase == CONTINUOUS:
                if not any(e["name"] == "continuous_recording" for e in host_events):
                    host_events.append(dict(name="continuous_recording", t=state["t"], speed=v))
                    print("[CONTINUOUS] recording full pool traverse")
    except KeyboardInterrupt:
        meta["status"] = "interrupted"
    except Exception as exc:
        meta["status"] = str(exc)
    finally:
        # Save even when stopping or transport cleanup itself fails.
        meta["motion_started"] = armed
        for action in (hw.send_coast_command, hw.emergency_stop, hw.end_trial_io):
            try:
                action()
            except Exception as exc:
                meta.setdefault("cleanup_errors", []).append(str(exc))
        hw.udp.auxiliary_callback = None
        stream_file.close()
        status_file.close()
        write_json(folder / "host_events.json", host_events)
        write_json(folder / "metadata.json", meta)
        if samples:
            np.savez_compressed(folder / "samples.npz", **{k: np.asarray([s[k] for s in samples]) for k in samples[0]})
    return folder, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=ROOT / "configs/multicycle_replay_v12.yaml")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/phase_a.yaml")
    parser.add_argument("--stage", choices=["preflight", "pilot", "formal"], default="preflight")
    parser.add_argument("--modes", nargs="+", choices=["intermittent", "continuous"], default=["intermittent", "continuous"])
    parser.add_argument("--candidates", nargs="+", default=["C21", "C23"])
    parser.add_argument("--cycles", type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    plan = yaml.safe_load(args.plan.read_text(encoding="utf-8"))
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cycles = args.cycles if args.cycles is not None else (1 if args.stage == "pilot" else plan["cycles"])
    region = validate(plan, config, args.candidates, args.modes, cycles)
    if args.stage == "preflight" or args.dry_run:
        print("Preflight only. No camera/UDP connections or motion commands.")
        return
    if args.stage == "formal" and plan["frozen"] is not True:
        raise ValueError("Complete pilot qualification, freeze a plan copy, then set frozen: true. See docs/experiments/multicycle_v12_review.md")
    output = ROOT / "experiments" / f"multicycle_replay_{datetime.now():%Y%m%d_%H%M%S_%f}"
    output.mkdir(parents=True)
    write_json(output / "plan_snapshot.json", dict(plan=plan, config=config, args={k: str(v) for k, v in vars(args).items()}))
    config["hardware"]["sensor_driven_stream"] = False
    config["hardware"]["resample_rate"] = 100
    hw = HardwareInterface(config["hardware"])
    repeats = plan["repeats"] if args.stage == "formal" else 1
    last_end = None
    try:
        if not hw.connect():
            raise RuntimeError("hardware connection failed")
        for rep in range(1, repeats + 1):
            for mode in args.modes:
                for name in args.candidates:
                    attempt = 1
                    while True:
                        if last_end is not None:
                            while time.perf_counter() - last_end < plan["rest_s"]:
                                remaining = plan["rest_s"] - (time.perf_counter() - last_end)
                                print(f"[REST] {remaining:.0f}s remaining", end="\r")
                                time.sleep(min(1, remaining))
                        input(f"\n{name}/{mode}, repeat {rep}, attempt {attempt}. Place fish at start; Enter to start, Ctrl+C to quit: ")
                        folder, meta = run_one(hw, plan, plan["candidates"][name], name, mode, cycles, rep, attempt, region, output)
                        if meta["motion_started"]:
                            last_end = time.perf_counter()
                        from analyze_multicycle_replay import analyze_trial
                        result = analyze_trial(folder)
                        print(f"[CHECK] pass={result['acquisition_pass']} speed={result.get('mean_speed', math.nan):.3f} "
                              f"CoT={result.get('cot', math.nan):.3f} issues={result['issues']}")
                        if not result["acquisition_pass"]:
                            discard_trial(folder)
                            print(f"[DISCARDED] {meta['status']}; no trial data retained")
                            if meta["status"] == "interrupted":
                                return
                            answer = input("Enter or r=retry same trial, q=quit: ").strip().lower()
                            if answer == "q":
                                return
                            attempt += 1
                            continue
                        print(f"[SAVED] {folder}")
                        answer = input("y=accept/next, Enter or r=repeat same trial, q=quit: ").strip().lower()
                        meta["accepted"] = answer == "y"
                        write_json(folder / "metadata.json", meta)
                        if answer == "q":
                            return
                        if answer == "y":
                            break
                        attempt += 1
    finally:
        hw.close()


if __name__ == "__main__":
    main()
