from __future__ import annotations

import argparse
import csv
from collections import deque
from dataclasses import dataclass, replace
from datetime import datetime
import math
from pathlib import Path
import secrets
import struct
import sys
import time

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from firmware.replay import ARM, ARM_FMT
from robofish.phase_a.hardware.interface import HardwareInterface


DEFAULT_CONFIG = Path("configs/phase_a.yaml")
DEFAULT_PLAN_CSV = Path("configs/multicycle_strategy_candidates.csv")
FD_SPEED_WINDOW_S = 0.25
VALID_STRATEGIES = {"speed_switch", "time_switch"}


@dataclass(frozen=True, slots=True)
class MultiCycleSpec:
    candidate_id: str
    schedule_id: str
    strategy: str
    freq: float
    amp: float
    cycle_start_speed: float
    speed_switch_uf: float
    speed_switch_ui: float
    time_burst_beats: int
    time_burst_s: float
    time_coast_s: float
    min_coast_s: float
    max_coast_s: float
    max_burst_s: float
    cycles: int
    ref_mean_speed: float
    ref_cycle_period: float
    startup_freq: float
    startup_amp: float
    startup_target_speed: float
    startup_speed_source: str
    notes: str = ""

    @property
    def burst_duration_s(self) -> float:
        if math.isfinite(float(self.time_burst_s)) and float(self.time_burst_s) > 0.0:
            return float(self.time_burst_s)
        return float(self.time_burst_beats) / max(float(self.freq), 1e-9)

    @property
    def planned_cycle_duration_s(self) -> float:
        if self.strategy == "time_switch":
            return self.burst_duration_s + float(self.time_coast_s)
        return float(self.max_burst_s) + float(self.max_coast_s)

    @property
    def max_planned_duration_s(self) -> float:
        startup_budget = float(self.max_burst_s) + float(self.max_coast_s)
        return startup_budget + float(self.cycles) * self.planned_cycle_duration_s


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run multi-cycle burst-coast strategy comparison experiments.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--plan-csv", type=Path, default=DEFAULT_PLAN_CSV)
    parser.add_argument("--candidates", nargs="+", default=None)
    parser.add_argument("--strategies", nargs="+", default=["speed_switch", "time_switch"])
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--cycles", type=int, default=None,
                        help="Override target_cycles_N for pilot runs without editing the plan CSV.")
    parser.add_argument("--ignore-boundary", action="store_true",
                        help="Disable position boundary stops; tracking and UDP safety remain active.")
    parser.add_argument("--ignore-timeouts", action="store_true",
                        help="For speed switching, wait for measured thresholds without phase or run deadlines.")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--pre-wait", type=float, default=0.5)
    parser.add_argument("--post-wait", type=float, default=0.8)
    parser.add_argument("--startup-timeout", type=float, default=5.0)
    parser.add_argument("--max-extra-s", type=float, default=2.0)
    parser.add_argument("--fish-mass-kg", type=float, default=0.95716)
    parser.add_argument("--metric-distance", choices=["path", "fd"], default="path",
                        help="Distance used for reported cycle speed/CoT; fd integrates abs(fd_speed).")
    parser.add_argument("--closure-window-s", type=float, default=0.0,
                        help="Half-width for median boundary speed; 0 uses interpolation.")
    parser.add_argument("--x-stop-max", type=float, default=None,
                        help="Override the configured positive-x safety boundary.")
    parser.add_argument("--no-prompt", action="store_true")
    parser.add_argument("--auto-accept", action="store_true")
    parser.add_argument("--acquire-only", action="store_true",
                        help="Collect and save runs without displaying derived speed or CoT metrics.")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def load_config(path: Path) -> dict:
    config_path = path if path.is_absolute() else ROOT / path
    return yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}


def load_plan_csv(path: Path, strategies: list[str]) -> tuple[list[str], dict[str, MultiCycleSpec]]:
    unknown = sorted(set(strategies) - VALID_STRATEGIES)
    if unknown:
        raise ValueError(f"unknown strategies: {', '.join(unknown)}")

    plan_path = path if path.is_absolute() else ROOT / path
    with plan_path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))

    order: list[str] = []
    plan: dict[str, MultiCycleSpec] = {}
    for row in rows:
        candidate_id = str(row["candidate_id"]).strip()
        schedule_id = str(row.get("schedule_id") or candidate_id).strip()
        for strategy in strategies:
            run_id = f"{schedule_id}_{strategy}"
            order.append(run_id)
            startup_speed_source = str(row.get("startup_speed_source") or "instant").strip().lower()
            if startup_speed_source not in {"instant", "fd"}:
                raise ValueError(f"invalid startup_speed_source for {candidate_id}: {startup_speed_source}")
            plan[run_id] = MultiCycleSpec(
                candidate_id=candidate_id,
                schedule_id=schedule_id,
                strategy=strategy,
                freq=float(row["freq"]),
                amp=float(row["amp"]),
                cycle_start_speed=float(row["cycle_start_speed_Ui"]),
                speed_switch_uf=float(row["speed_switch_Uf"]),
                speed_switch_ui=float(row["speed_switch_Ui"]),
                time_burst_beats=int(row["time_burst_beats"]),
                time_burst_s=float(row.get("time_burst_duration_s") or "nan"),
                time_coast_s=float(row["time_coast_s"]),
                min_coast_s=float(row["min_coast_s"]),
                max_coast_s=float(row["max_coast_s"]),
                max_burst_s=float(row["max_burst_s"]),
                cycles=int(row["target_cycles_N"]),
                ref_mean_speed=float(row.get("ref_mean_speed_m_s") or "nan"),
                ref_cycle_period=float(row.get("ref_cycle_period_s") or "nan"),
                startup_freq=float(row.get("startup_freq") or row["freq"]),
                startup_amp=float(row.get("startup_amp") or row["amp"]),
                startup_target_speed=float(row.get("startup_target_speed") or row["cycle_start_speed_Ui"]),
                startup_speed_source=startup_speed_source,
                notes=str(row.get("notes", "")),
            )
    return order, plan


def effective_pool_region(config: dict) -> dict[str, float]:
    experiment = dict(config.get("experiment", {}))
    explicit = experiment.get("pool_effective_region")
    if explicit:
        return {key: float(explicit[key]) for key in ("x_min", "x_max", "y_min", "y_max")}
    boundary = dict(experiment.get("pool_boundary", {}))
    if not boundary:
        return {}
    return {
        "x_min": float(boundary["x_min"]) + float(boundary.get("margin_back", 0.0)),
        "x_max": float(boundary["x_max"]) - float(boundary.get("margin_front", 0.0)),
        "y_min": float(boundary["y_min"]) + float(boundary.get("margin_left", 0.0)),
        "y_max": float(boundary["y_max"]) - float(boundary.get("margin_right", 0.0)),
    }


def out_of_bounds(position: tuple[float, float], region: dict[str, float]) -> bool:
    if not region:
        return False
    x, y = position
    return math.isfinite(x) and math.isfinite(y) and (
        x < region["x_min"] or x > region["x_max"] or y < region["y_min"] or y > region["y_max"]
    )


def make_output_dir(args: argparse.Namespace, config: dict) -> Path:
    if args.output_dir is not None:
        root = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    else:
        base = Path(config.get("output", {}).get("base_dir", "experiments"))
        root = ROOT / base / f"multicycle_strategy_compare_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    (root / "raw_data").mkdir(parents=True, exist_ok=True)
    return root


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def path_length(position: np.ndarray) -> float:
    if position.shape[0] < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(position, axis=0), axis=1)))


def integrate(y: np.ndarray, t: np.ndarray) -> float:
    valid = np.isfinite(y) & np.isfinite(t)
    if int(np.count_nonzero(valid)) < 2:
        return 0.0
    y_valid = y[valid]
    t_valid = t[valid]
    return float(np.trapezoid(y_valid, t_valid)) if hasattr(np, "trapezoid") else float(np.trapz(y_valid, t_valid))


def update_fd_speed(
    history: deque[tuple[float, tuple[float, float]]],
    timestamp_s: float,
    position: tuple[float, float],
    window_s: float = FD_SPEED_WINDOW_S,
) -> float:
    if not math.isfinite(timestamp_s) or not all(math.isfinite(value) for value in position):
        return float("nan")
    if not history or timestamp_s > history[-1][0] + 1e-4:
        history.append((timestamp_s, position))
    while len(history) > 2 and history[0][0] < timestamp_s - window_s:
        history.popleft()
    if len(history) < 2:
        return float("nan")
    duration = history[-1][0] - history[0][0]
    if duration <= 1e-6:
        return float("nan")
    points = np.asarray([item[1] for item in history], dtype=np.float64)
    return path_length(points) / duration


def start_long_burst(hw: HardwareInterface, spec: MultiCycleSpec) -> None:
    n_burst = max(1, int(math.ceil(float(spec.max_burst_s) * float(spec.freq))) + 1)
    hw.send_burst_command(float(spec.freq), float(spec.amp), n_burst)


def start_threshold_burst(
    hw: HardwareInterface,
    spec: MultiCycleSpec,
    *,
    freq: float | None = None,
    amp: float | None = None,
) -> None:
    command_freq = float(spec.freq if freq is None else freq)
    command_amp = float(spec.amp if amp is None else amp)
    token = secrets.randbelow(2**31 - 1) + 1
    payload = struct.pack(
        ARM_FMT, ARM, token, 0, command_freq, command_freq, command_amp,
        1, 2.0 / command_freq, 1, 59.0, 60.0,
    )
    for _ in range(3):
        hw.udp.send_replay_payload(payload)
        time.sleep(0.01)


def stop_motion(hw: HardwareInterface) -> None:
    for _ in range(3):
        hw.send_coast_command()
        time.sleep(0.005)


def start_time_burst(hw: HardwareInterface, spec: MultiCycleSpec) -> None:
    start_long_burst(hw, spec)


def cycle_boundary_times(events: list[tuple[float, str, int]]) -> list[float]:
    boundaries = [float(event[0]) for event in events if len(event) >= 2 and event[1] == "cycle_boundary"]
    if boundaries:
        return boundaries
    return [float(event[0]) for event in events if len(event) >= 2 and event[1] == "trough"]


def complete_cycle_metrics(
    events: list[tuple[float, str, int]],
    vision_t: np.ndarray,
    sensor_t: np.ndarray,
    position: np.ndarray,
    power: np.ndarray,
    mass_kg: float,
) -> tuple[int, float, float, float, float, float, float]:
    endpoints = cycle_boundary_times(events)
    if len(endpoints) < 2:
        return 0, float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), float("nan")
    total_distance = 0.0
    total_energy = 0.0
    for start, end in zip(endpoints[:-1], endpoints[1:]):
        pose_mask = (vision_t >= start) & (vision_t < end) & np.isfinite(position).all(axis=1)
        power_mask = (sensor_t >= start) & (sensor_t < end) & np.isfinite(power)
        total_distance += path_length(position[pose_mask])
        total_energy += integrate(power[power_mask], sensor_t[power_mask])
    window_start = endpoints[0]
    window_end = endpoints[-1]
    duration = window_end - window_start
    mean_speed = total_distance / duration if duration > 0.0 else float("nan")
    mean_power = total_energy / duration if duration > 0.0 else float("nan")
    cot = total_energy / max(mass_kg * total_distance, 1e-12)
    return len(endpoints) - 1, window_start, window_end, total_distance, mean_speed, mean_power, cot


def cycle_mean_speeds(events: list[tuple], vision_t: np.ndarray, position: np.ndarray) -> list[float]:
    endpoints = cycle_boundary_times(events)
    valid = np.isfinite(vision_t) & np.isfinite(position).all(axis=1)
    times = vision_t[valid]
    points = position[valid]
    speeds: list[float] = []
    for start, end in zip(endpoints[:-1], endpoints[1:]):
        if times.size < 2 or start < times[0] or end > times[-1]:
            speeds.append(float("nan"))
            continue
        inner = (times > start) & (times < end)
        sample_times = np.concatenate(([start], times[inner], [end]))
        sample_points = np.column_stack(
            [np.interp(sample_times, times, points[:, column]) for column in range(points.shape[1])]
        )
        duration = end - start
        speeds.append(path_length(sample_points) / duration if duration > 0.0 else float("nan"))
    return speeds


def boundary_speed(times: np.ndarray, values: np.ndarray, boundary: float, window_s: float) -> float:
    if window_s > 0.0:
        mask = np.abs(times - boundary) <= window_s
        if np.any(mask):
            return float(np.median(values[mask]))
    return float(np.interp(boundary, times, values))


def cycle_speed_closures_pct(
    events: list[tuple], vision_t: np.ndarray, speed: np.ndarray, window_s: float = 0.0
) -> list[float]:
    endpoints = cycle_boundary_times(events)
    valid = np.isfinite(vision_t) & np.isfinite(speed)
    times = vision_t[valid]
    values = speed[valid]
    closures: list[float] = []
    for start, end in zip(endpoints[:-1], endpoints[1:]):
        if times.size < 2 or start < times[0] or end > times[-1]:
            closures.append(float("nan"))
            continue
        speed_start = boundary_speed(times, values, start, window_s)
        speed_end = boundary_speed(times, values, end, window_s)
        closures.append(100.0 * (speed_end / speed_start - 1.0) if speed_start else float("nan"))
    return closures


def bounded_scalar(times: np.ndarray, values: np.ndarray, start: float, end: float) -> tuple[np.ndarray, np.ndarray] | None:
    valid = np.isfinite(times) & np.isfinite(values)
    t = times[valid]
    y = values[valid]
    if t.size < 2 or start < t[0] or end > t[-1]:
        return None
    inner = (t > start) & (t < end)
    sample_t = np.concatenate(([start], t[inner], [end]))
    return sample_t, np.interp(sample_t, t, y)


def fd_cycle_metrics(
    events: list[tuple], vision_t: np.ndarray, sensor_t: np.ndarray, fd_speed: np.ndarray,
    power: np.ndarray, mass_kg: float, closure_window_s: float,
) -> list[dict[str, float]]:
    boundaries = cycle_boundary_times(events)
    closures = cycle_speed_closures_pct(events, vision_t, fd_speed, closure_window_s)
    rows: list[dict[str, float]] = []
    for index, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        speed_segment = bounded_scalar(vision_t, fd_speed, start, end)
        power_segment = bounded_scalar(sensor_t, power, start, end)
        if speed_segment is None or power_segment is None:
            continue
        distance = integrate(np.abs(speed_segment[1]), speed_segment[0])
        energy = integrate(power_segment[1], power_segment[0])
        duration = end - start
        rows.append({
            "start": start,
            "end": end,
            "distance": distance,
            "energy": energy,
            "speed": distance / duration,
            "power": energy / duration,
            "cot": energy / max(mass_kg * distance, 1e-12),
            "closure": closures[index],
        })
    return rows


def confirm_run(row: dict[str, object], args: argparse.Namespace) -> tuple[bool, bool]:
    complete_cycles = int(row["complete_cycle_count"])
    target_cycles = int(row["target_cycles_N"])
    timeout_count = int(row["timeout_event_count"])
    if complete_cycles < target_cycles or timeout_count > 0:
        reasons = []
        if complete_cycles < target_cycles:
            reasons.append(f"incomplete cycles {complete_cycles}/{target_cycles}")
        if timeout_count > 0:
            reasons.append(f"timeouts={timeout_count}")
        print(f"[INVALID] {row['trial_label']}: {', '.join(reasons)}; acceptance disabled")
        if bool(args.no_prompt) or bool(args.auto_accept):
            return False, True
        answer = input("Invalid acquisition. [Enter,r=rerun / q=quit]: ").strip().lower()
        return False, answer == "q"
    if bool(args.no_prompt) or bool(args.auto_accept):
        return True, False
    if args.acquire_only:
        print(
            "[ACQUIRED]",
            f"{row['trial_label']} status={row['status']}",
            f"cycles={row['complete_cycle_count']}/{row['target_cycles_N']}",
            f"timeouts={row['timeout_event_count']}",
        )
        answer = input("Accept acquisition? [y=accept / Enter,r=rerun / q=quit]: ").strip().lower()
        if answer == "y":
            return True, False
        if answer == "q":
            return False, True
        return False, False
    print(
        "[CHECK]",
        f"{row['trial_label']} status={row['status']}",
        f"cycles={row['complete_cycle_count']}/{row['target_cycles_N']}",
        f"timeouts={row['timeout_event_count']}",
        f"speed={float(row['window_mean_speed_m_s']):.3f}m/s",
        f"cycles_speed=[{row['cycle_mean_speeds_m_s']}]m/s",
        f"cycles_closure=[{row['cycle_speed_closures_pct']}]%",
        f"cycles_cot=[{row['cycle_cot_j_kg_m']}]",
        f"cot={float(row['window_cot_j_kg_m']):.3f}",
    )
    answer = input("Accept this run and continue? [y=accept / Enter,r=rerun / q=quit]: ").strip().lower()
    if answer == "y":
        return True, False
    if answer == "q":
        return False, True
    return False, False


def run_one(
    hw: HardwareInterface,
    spec: MultiCycleSpec,
    output_dir: Path,
    repeat_index: int,
    pool_region: dict[str, float],
    mass_kg: float,
    args: argparse.Namespace,
) -> dict[str, object]:
    label = f"{spec.schedule_id}_{spec.strategy}_rep{repeat_index:02d}_{datetime.now().strftime('%H%M%S')}"
    print(
        f"[RUN] {label}: f={spec.freq:.2f}Hz amp={spec.amp:.2f} "
        f"strategy={spec.strategy} cycles={spec.cycles}"
    )
    if not args.no_prompt:
        input("Place fish at start, then press Enter...")

    t_values: list[float] = []
    vision_t_values: list[float] = []
    sensor_t_values: list[float] = []
    sensor_timestamp_values: list[float] = []
    cycle_values: list[int] = []
    phase_values: list[int] = []
    position_values: list[tuple[float, float]] = []
    speed_values: list[float] = []
    fd_speed_values: list[float] = []
    heading_values: list[float] = []
    power_values: list[float] = []
    filtered_power_values: list[float] = []
    current_values: list[float] = []
    pwm_values: list[float] = []
    pwm_us_values: list[float] = []
    battery_values: list[float] = []
    tracking_values: list[bool] = []
    udp_values: list[bool] = []
    vision_age_values: list[float] = []
    sensor_age_values: list[float] = []
    imu_values: list[tuple[float, float, float]] = []
    events: list[tuple[float, str, int]] = []
    fd_history: deque[tuple[float, tuple[float, float]]] = deque(maxlen=30)

    hw.prepare_trial_state()
    hw.begin_trial_io()
    status = "success"
    cycle_index = 0
    planned_start = float(args.pre_wait)
    startup_budget = float(args.startup_timeout) + float(spec.max_coast_s)
    total_duration = (planned_start + startup_budget
                      + spec.cycles * spec.planned_cycle_duration_s
                      + float(args.post_wait))
    hard_deadline = total_duration + float(args.max_extra_s)
    state_name = "idle"
    burst_start = math.inf
    coast_start = math.inf
    time_burst_end = math.inf
    record_end = math.inf

    def begin_cycle(now: float) -> None:
        nonlocal state_name, burst_start, coast_start, time_burst_end
        state_name = "burst"
        burst_start = now
        coast_start = math.inf
        events.append((now, "burst_start", cycle_index))
        if spec.strategy == "time_switch":
            time_burst_end = now + spec.burst_duration_s
            start_time_burst(hw, spec)
        else:
            time_burst_end = math.inf
            start_threshold_burst(hw, spec)
        print(f"[BURST] {label} cycle {cycle_index}/{spec.cycles}")

    try:
        ready_timeout_s = max(
            5.0,
            float(hw.config.get("vision_ready_timeout_s", 1.5)),
        )
        ready_frames = int(hw.config.get("vision_ready_frames", 3))
        ready = hw.wait_for_tracking_ready(
            timeout_s=ready_timeout_s,
            consecutive_frames=ready_frames,
        )
        while not ready:
            status = "tracking_not_ready"
            print("[WARN] tracking is not ready; motion has not started")
            if args.no_prompt:
                raise RuntimeError("tracking not ready; motion was not started")
            input("Restore marker tracking, then press Enter to retry...")
            ready = hw.wait_for_tracking_ready(
                timeout_s=ready_timeout_s,
                consecutive_frames=ready_frames,
            )
        status = "success"
        hw.send_servo_config()
        hw.send_ping_command()
        if not hw.wait_for_fresh_sensor(float(hw.config.get("command_settle_timeout_s", 0.5))):
            hw.send_ping_command()
            if not hw.wait_for_fresh_sensor(float(hw.config.get("command_settle_timeout_s", 0.5))):
                print("[WARN] no fresh telemetry before start")
        hw.send_coast_command()

        wall_start = time.perf_counter()
        next_ping = 0.0
        for state in hw.stream_state():
            now = float(state["t"])
            if now >= next_ping:
                hw.send_ping_command()
                next_ping = now + 0.05
            if not args.ignore_timeouts and time.perf_counter() - wall_start >= hard_deadline:
                status = "timeout"
                break

            position = tuple(float(value) for value in state["position_world"])
            fd_speed = update_fd_speed(fd_history, float(state["vision_t"]), position)
            instant_speed = float(state["vx_body"])

            if state_name == "idle" and now >= planned_start:
                state_name = "startup"
                burst_start = now
                events.append((now, "startup_start", 0))
                start_threshold_burst(
                    hw,
                    spec,
                    freq=spec.startup_freq,
                    amp=spec.startup_amp,
                )
                print(
                    f"[STARTUP] {label} f={spec.startup_freq:.2f}Hz "
                    f"amp={spec.startup_amp:.2f} to {spec.startup_target_speed:.3f}m/s "
                    f"using {spec.startup_speed_source} speed, then switch without coasting"
                )

            phase_code = 0
            if state_name == "startup":
                phase_code = 1
                startup_speed = fd_speed if spec.startup_speed_source == "fd" else instant_speed
                reached = math.isfinite(startup_speed) and startup_speed >= spec.startup_target_speed
                timed_out = not args.ignore_timeouts and now - burst_start >= float(args.startup_timeout)
                if reached:
                    events.append((now, f"startup_reached_Ui_{spec.startup_speed_source}_speed", 0))
                    events.append((now, "cycle_boundary", 0))
                    cycle_index = 1
                    burst_start = now
                    events.append((now, "burst_start", cycle_index))
                    if spec.strategy == "time_switch":
                        if (
                            not math.isclose(spec.startup_freq, spec.freq)
                            or not math.isclose(spec.startup_amp, spec.amp)
                        ):
                            start_time_burst(hw, spec)
                            events.append((now, "startup_frequency_switch", cycle_index))
                        state_name = "burst"
                        time_burst_end = now + spec.burst_duration_s
                        print(
                            f"[BURST] {label} cycle 1/{spec.cycles} continued from startup "
                            f"for {spec.burst_duration_s:.3f}s"
                        )
                    else:
                        state_name = "startup_cycle_burst"
                        print(f"[BURST] {label} cycle 1/{spec.cycles} continued from startup")
                elif timed_out:
                    events.append((now, "startup_timeout", 0))
                    status = "timeout"
                    break
            elif state_name == "startup_cycle_burst":
                phase_code = 1
                reached = math.isfinite(instant_speed) and instant_speed >= spec.speed_switch_uf
                timed_out = not args.ignore_timeouts and now - burst_start >= spec.max_burst_s
                if reached or timed_out:
                    events.append((now, f"burst_target_{'instant_speed' if reached else 'timeout'}", cycle_index))
                    stop_motion(hw)
                    state_name = "coast"
                    coast_start = now
                    events.append((now, "coast_start", cycle_index))
            elif state_name == "burst":
                phase_code = 1
                if spec.strategy == "time_switch":
                    stop_ready = now >= time_burst_end
                    reason = "time"
                else:
                    stop_ready = math.isfinite(instant_speed) and instant_speed >= spec.speed_switch_uf
                    reason = "instant_speed"
                timed_out = not args.ignore_timeouts and now - burst_start >= spec.max_burst_s
                if stop_ready or timed_out:
                    events.append((now, f"burst_target_{reason if stop_ready else 'timeout'}", cycle_index))
                    stop_motion(hw)
                    state_name = "coast"
                    coast_start = now
                    events.append((now, "coast_start", cycle_index))
            elif state_name == "coast":
                phase_code = 2
                coast_elapsed = now - coast_start
                if spec.strategy == "time_switch":
                    trigger_ready = coast_elapsed >= spec.time_coast_s
                    reason = "time"
                else:
                    trigger_ready = (
                        math.isfinite(instant_speed)
                        and instant_speed <= spec.speed_switch_ui
                    )
                    reason = "instant_speed"
                timed_out = not args.ignore_timeouts and coast_elapsed >= spec.max_coast_s
                if trigger_ready or timed_out:
                    events.append((now, f"coast_trigger_{reason if trigger_ready else 'timeout'}", cycle_index))
                    events.append((now, "trough", cycle_index))
                    events.append((now, "cycle_boundary", cycle_index))
                    if cycle_index >= spec.cycles:
                        state_name = "post"
                        record_end = now + float(args.post_wait)
                    else:
                        cycle_index += 1
                        begin_cycle(now)

            if out_of_bounds(position, pool_region):
                if state_name == "post" and cycle_index >= spec.cycles:
                    print(f"[INFO] post-cycle boundary stop at t={now:.2f}s pos={position}")
                    break
                status = "boundary"
                print(f"[WARN] boundary stop at t={now:.2f}s pos={position}")
                break
            if not bool(state["tracking_ok"]):
                status = "tracking_loss"
                print(f"[WARN] tracking stop at t={now:.2f}s")
                break
            sensor_age = float(state.get("sensor_age_s", float("inf")))
            if not bool(state["udp_ok"]) and sensor_age > float(hw.config.get("sensor_timeout_s", 0.6)):
                status = "udp_loss"
                print(f"[WARN] udp stop at t={now:.2f}s")
                break

            t_values.append(now)
            vision_t_values.append(float(state["vision_t"]))
            sensor_t_values.append(float(state["sensor_t"]))
            sensor_timestamp_values.append(float(state["sensor_timestamp_ms"]))
            cycle_values.append(min(cycle_index, spec.cycles))
            phase_values.append(phase_code)
            position_values.append(position)
            speed_values.append(instant_speed)
            fd_speed_values.append(fd_speed)
            heading_values.append(float(state["heading"]))
            power_values.append(float(state["P"]))
            filtered_power_values.append(float(state.get("P_filtered", state["P"])))
            current_values.append(float(state.get("current", float("nan"))))
            pwm_values.append(float(state["pwm_cmd"]))
            pwm_us_values.append(float(state.get("pwm_us", float("nan"))))
            battery_values.append(float(state["battery_voltage"]))
            tracking_values.append(bool(state["tracking_ok"]))
            udp_values.append(bool(state["udp_ok"]))
            vision_age_values.append(float(state["vision_age_s"]))
            sensor_age_values.append(sensor_age)
            imu_values.append(tuple(float(value) for value in state["imu_accel_body"]))

            if now >= record_end or (not args.ignore_timeouts and now >= total_duration):
                break
    finally:
        hw.send_coast_command()
        hw.emergency_stop()
        hw.end_trial_io()

    timeout_event_count = sum("timeout" in str(event[1]) for event in events)
    if status == "success" and timeout_event_count:
        status = "completed_with_timeout"

    raw_path = output_dir / "raw_data" / f"{label}.npz"
    np.savez_compressed(
        raw_path,
        run_id=np.asarray(f"{spec.schedule_id}_{spec.strategy}"),
        candidate_id=np.asarray(spec.candidate_id),
        strategy=np.asarray(spec.strategy),
        repeat_index=np.asarray(repeat_index, dtype=np.int64),
        status=np.asarray(status),
        freq=np.asarray(spec.freq, dtype=np.float64),
        amp=np.asarray(spec.amp, dtype=np.float64),
        startup_freq=np.asarray(spec.startup_freq, dtype=np.float64),
        startup_amp=np.asarray(spec.startup_amp, dtype=np.float64),
        startup_target_speed=np.asarray(spec.startup_target_speed, dtype=np.float64),
        startup_speed_source=np.asarray(spec.startup_speed_source),
        startup_timeout_s=np.asarray(args.startup_timeout, dtype=np.float64),
        cycle_start_speed_Ui=np.asarray(spec.cycle_start_speed, dtype=np.float64),
        speed_switch_Uf=np.asarray(spec.speed_switch_uf, dtype=np.float64),
        speed_switch_Ui=np.asarray(spec.speed_switch_ui, dtype=np.float64),
        time_burst_beats=np.asarray(spec.time_burst_beats, dtype=np.int64),
        time_burst_duration_s=np.asarray(spec.burst_duration_s, dtype=np.float64),
        time_coast_s=np.asarray(spec.time_coast_s, dtype=np.float64),
        min_coast_s=np.asarray(spec.min_coast_s, dtype=np.float64),
        max_coast_s=np.asarray(spec.max_coast_s, dtype=np.float64),
        max_burst_s=np.asarray(spec.max_burst_s, dtype=np.float64),
        target_cycles_N=np.asarray(spec.cycles, dtype=np.int64),
        ref_mean_speed_m_s=np.asarray(spec.ref_mean_speed, dtype=np.float64),
        ref_cycle_period_s=np.asarray(spec.ref_cycle_period, dtype=np.float64),
        metric_distance=np.asarray(args.metric_distance),
        closure_window_s=np.asarray(args.closure_window_s, dtype=np.float64),
        t=np.asarray(t_values, dtype=np.float64),
        vision_t=np.asarray(vision_t_values, dtype=np.float64),
        sensor_t=np.asarray(sensor_t_values, dtype=np.float64),
        sensor_timestamp_ms=np.asarray(sensor_timestamp_values, dtype=np.float64),
        cycle=np.asarray(cycle_values, dtype=np.int64),
        phase=np.asarray(phase_values, dtype=np.int64),
        position_world=np.asarray(position_values, dtype=np.float64),
        speed=np.asarray(speed_values, dtype=np.float64),
        fd_speed=np.asarray(fd_speed_values, dtype=np.float64),
        heading=np.asarray(heading_values, dtype=np.float64),
        power=np.asarray(power_values, dtype=np.float64),
        filtered_power=np.asarray(filtered_power_values, dtype=np.float64),
        current=np.asarray(current_values, dtype=np.float64),
        pwm_cmd=np.asarray(pwm_values, dtype=np.float64),
        pwm_us=np.asarray(pwm_us_values, dtype=np.float64),
        battery_voltage=np.asarray(battery_values, dtype=np.float64),
        tracking_ok=np.asarray(tracking_values, dtype=bool),
        udp_ok=np.asarray(udp_values, dtype=bool),
        vision_age_s=np.asarray(vision_age_values, dtype=np.float64),
        sensor_age_s=np.asarray(sensor_age_values, dtype=np.float64),
        imu_accel=np.asarray(imu_values, dtype=np.float64),
        events=np.asarray(events, dtype=object),
    )

    t_arr = np.asarray(t_values, dtype=np.float64)
    vision_t_arr = np.asarray(vision_t_values, dtype=np.float64)
    sensor_t_arr = np.asarray(sensor_t_values, dtype=np.float64)
    position_arr = np.asarray(position_values, dtype=np.float64)
    fd_speed_arr = np.asarray(fd_speed_values, dtype=np.float64)
    power_arr = np.asarray(power_values, dtype=np.float64)
    full_distance = path_length(position_arr) if position_arr.shape[0] >= 2 else float("nan")
    full_duration = float(t_arr[-1] - t_arr[0]) if t_arr.size >= 2 else float("nan")
    full_energy = integrate(power_arr, sensor_t_arr) if sensor_t_arr.size >= 2 else float("nan")
    full_speed = full_distance / full_duration if math.isfinite(full_duration) and full_duration > 0.0 else float("nan")
    full_cot = full_energy / max(mass_kg * full_distance, 1e-12) if math.isfinite(full_distance) else float("nan")
    cycle_count, window_start, window_end, window_distance, window_speed, window_power, window_cot = complete_cycle_metrics(
        events,
        vision_t_arr,
        sensor_t_arr,
        position_arr,
        power_arr,
        mass_kg,
    )
    per_cycle_speeds = cycle_mean_speeds(events, vision_t_arr, position_arr)
    per_cycle_closures = cycle_speed_closures_pct(
        events, vision_t_arr, fd_speed_arr, float(args.closure_window_s)
    )
    per_cycle_cots: list[float] = []
    if args.metric_distance == "fd":
        fd_metrics = fd_cycle_metrics(
            events, vision_t_arr, sensor_t_arr, fd_speed_arr, power_arr,
            mass_kg, float(args.closure_window_s),
        )
        per_cycle_speeds = [item["speed"] for item in fd_metrics]
        per_cycle_closures = [item["closure"] for item in fd_metrics]
        per_cycle_cots = [item["cot"] for item in fd_metrics]
        if fd_metrics:
            cycle_count = len(fd_metrics)
            window_start = fd_metrics[0]["start"]
            window_end = fd_metrics[-1]["end"]
            window_distance = sum(item["distance"] for item in fd_metrics)
            window_energy = sum(item["energy"] for item in fd_metrics)
            window_duration = window_end - window_start
            window_speed = window_distance / window_duration
            window_power = window_energy / window_duration
            window_cot = window_energy / max(mass_kg * window_distance, 1e-12)

    row = {
        "trial_label": label,
        "run_id": f"{spec.schedule_id}_{spec.strategy}",
        "candidate_id": spec.candidate_id,
        "strategy": spec.strategy,
        "repeat": repeat_index,
        "attempt": 0,
        "accepted": False,
        "status": status,
        "freq": spec.freq,
        "amp": spec.amp,
        "cycle_start_speed_Ui": spec.cycle_start_speed,
        "speed_switch_Uf": spec.speed_switch_uf,
        "speed_switch_Ui": spec.speed_switch_ui,
        "time_burst_beats": spec.time_burst_beats,
        "time_burst_duration_s": spec.burst_duration_s,
        "time_coast_s": spec.time_coast_s,
        "target_cycles_N": spec.cycles,
        "timeout_event_count": timeout_event_count,
        "complete_cycle_count": cycle_count,
        "window_start_s": window_start,
        "window_end_s": window_end,
        "window_displacement_m": window_distance,
        "window_mean_speed_m_s": window_speed,
        "metric_distance": args.metric_distance,
        "cycle_mean_speeds_m_s": ";".join(f"{value:.6f}" for value in per_cycle_speeds),
        "cycle_speed_closures_pct": ";".join(f"{value:.2f}" for value in per_cycle_closures),
        "cycle_cot_j_kg_m": ";".join(f"{value:.6f}" for value in per_cycle_cots),
        "window_mean_power_w": window_power,
        "window_cot_j_kg_m": window_cot,
        "full_displacement_m": full_distance,
        "full_mean_speed_m_s": full_speed,
        "full_cot_j_kg_m": full_cot,
        "max_fd_speed_m_s": float(np.nanmax(fd_speed_values)) if fd_speed_values else float("nan"),
        "median_vision_age_s": float(np.nanmedian(vision_age_values)) if vision_age_values else float("nan"),
        "max_vision_age_s": float(np.nanmax(vision_age_values)) if vision_age_values else float("nan"),
        "median_sensor_age_s": float(np.nanmedian(sensor_age_values)) if sensor_age_values else float("nan"),
        "max_sensor_age_s": float(np.nanmax(sensor_age_values)) if sensor_age_values else float("nan"),
        "samples": len(t_values),
        "raw_data_path": str(raw_path),
    }
    print(f"[DONE] {label}: status={status} cycles={cycle_count}/{spec.cycles} raw={raw_path}")
    return row


def planned_rows(run_ids: list[str], plan: dict[str, MultiCycleSpec]) -> list[dict[str, object]]:
    rows = []
    for run_id in run_ids:
        spec = plan[run_id]
        rows.append(
            {
                "run_id": run_id,
                "schedule_id": spec.schedule_id,
                "candidate_id": spec.candidate_id,
                "strategy": spec.strategy,
                "freq": spec.freq,
                "amp": spec.amp,
                "cycle_start_speed_Ui": spec.cycle_start_speed,
                "speed_switch_Uf": spec.speed_switch_uf,
                "speed_switch_Ui": spec.speed_switch_ui,
                "time_burst_beats": spec.time_burst_beats,
                "time_burst_duration_s": spec.burst_duration_s,
                "time_coast_s": spec.time_coast_s,
                "target_cycles_N": spec.cycles,
                "startup_freq": spec.startup_freq,
                "startup_amp": spec.startup_amp,
                "startup_target_speed": spec.startup_target_speed,
                "startup_speed_source": spec.startup_speed_source,
                "notes": spec.notes,
            }
        )
    return rows


def main() -> None:
    args = parse_args()
    strategies = [str(item).strip() for item in args.strategies]
    config = load_config(args.config)
    plan_order, plan = load_plan_csv(args.plan_csv, strategies)
    if args.cycles is not None:
        if not 1 <= int(args.cycles) <= 10:
            raise ValueError("--cycles must be between 1 and 10")
        plan = {key: replace(spec, cycles=int(args.cycles)) for key, spec in plan.items()}
    selected_candidates = set(args.candidates or [plan[key].candidate_id for key in plan_order])
    run_ids = [key for key in plan_order if plan[key].candidate_id in selected_candidates]
    if not run_ids:
        raise ValueError("no runs selected")

    output_dir = make_output_dir(args, config)
    write_csv(output_dir / "planned_runs.csv", planned_rows(run_ids, plan))
    print(f"[INFO] output: {output_dir}")
    print("[INFO] plan:", ", ".join(run_ids), f"repeat={int(args.repeat)}")
    if args.dry_run:
        print("[INFO] dry run only; no hardware commands sent")
        return

    hw = HardwareInterface(config["hardware"])
    if not hw.connect():
        raise RuntimeError("failed to connect hardware interface")
    pool_region = {} if args.ignore_boundary else effective_pool_region(config)
    if args.x_stop_max is not None:
        pool_region["x_max"] = float(args.x_stop_max)
    rows: list[dict[str, object]] = []
    try:
        for repeat_index in range(1, max(1, int(args.repeat)) + 1):
            for run_id in run_ids:
                attempt = 1
                while True:
                    row = run_one(
                        hw,
                        plan[run_id],
                        output_dir,
                        repeat_index,
                        pool_region,
                        float(args.fish_mass_kg),
                        args,
                    )
                    row["attempt"] = attempt
                    accepted, stop_requested = confirm_run(row, args)
                    row["accepted"] = accepted
                    rows.append(row)
                    write_csv(output_dir / "summary.csv", rows)
                    if accepted:
                        break
                    if stop_requested:
                        print("[INFO] stop requested after current run")
                        return
                    attempt += 1
                    print(f"[INFO] rerun {run_id} repeat {repeat_index}, attempt {attempt}")
    finally:
        hw.close()
    write_csv(output_dir / "summary.csv", rows)
    print(f"[INFO] summary: {output_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
