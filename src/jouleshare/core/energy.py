"""Active GPU energy from NVML power samples, and the idle power it is measured against."""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean, median


def summarize_power(samples: list[dict]) -> dict:
    powers = [float(s["power_w"]) for s in samples if "power_w" in s]
    if not powers:
        return {
            "num_samples": 0,
            "mean_power_w": 0.0,
            "median_power_w": 0.0,
            "min_power_w": 0.0,
            "max_power_w": 0.0,
        }
    return {
        "num_samples": len(powers),
        "mean_power_w": mean(powers),
        "median_power_w": median(powers),
        "min_power_w": min(powers),
        "max_power_w": max(powers),
    }


def _clean_active_power(
    samples: list[dict],
    idle_power_w: float,
    timestamp_key: str,
) -> list[tuple[float, float]]:
    clean = sorted(
        (
            (float(s[timestamp_key]), float(s["power_w"]) - idle_power_w)
            for s in samples
            if timestamp_key in s and "power_w" in s
        ),
        key=lambda x: x[0],
    )
    return clean


def _interpolate_power(t: float, t0: float, p0: float, t1: float, p1: float) -> float:
    if t1 <= t0:
        return p0
    weight = (t - t0) / (t1 - t0)
    return p0 + (p1 - p0) * weight


def integrate_active_energy_j(
    samples: list[dict],
    idle_power_w: float,
    *,
    timestamp_key: str = "timestamp",
    start_time: float | None = None,
    end_time: float | None = None,
    max_gap_sec: float = 5.0,
) -> float:
    clean = _clean_active_power(samples, idle_power_w, timestamp_key)
    if len(clean) < 2:
        return 0.0
    if start_time is None:
        start_time = clean[0][0]
    if end_time is None:
        end_time = clean[-1][0]
    if end_time <= start_time:
        return 0.0
    energy = 0.0
    for (t0, p0), (t1, p1) in zip(clean, clean[1:]):
        dt = t1 - t0
        if dt <= 0 or dt > max_gap_sec:
            continue
        seg_start = max(t0, start_time)
        seg_end = min(t1, end_time)
        if seg_end <= seg_start:
            continue
        p_start = _interpolate_power(seg_start, t0, p0, t1, p1)
        p_end = _interpolate_power(seg_end, t0, p0, t1, p1)
        energy += 0.5 * (p_start + p_end) * (seg_end - seg_start)
    return energy


def read_idle_power_w(idle_power_json: str | None, idle_power_w: float | None) -> float:
    """Idle power in W, given directly or as the mean of a jouleshare.measurement.idle output."""
    if idle_power_w is not None:
        return float(idle_power_w)
    if idle_power_json:
        return float(json.loads(Path(idle_power_json).read_text())["mean_power_w"])
    raise SystemExit("Missing idle power. Pass --idle-power-json or --idle-power-w.")
