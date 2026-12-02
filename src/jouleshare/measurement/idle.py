"""Measure the idle power of a GPU before any model is loaded on it.

    python -m jouleshare.measurement.idle --gpu-id 0 --output runs/demo/idle_gpu0.json

The mean of the samples is the idle power that subset energies are measured against.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from jouleshare.core.energy import summarize_power
from jouleshare.measurement.nvml import NvmlPowerMonitor


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure the idle power of one GPU.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--duration-sec", type=float, default=30)
    parser.add_argument("--interval-ms", type=int, default=100)
    args = parser.parse_args()

    print(f"Measuring idle GPU power for {args.duration_sec:.1f}s...")
    with NvmlPowerMonitor(gpu_id=args.gpu_id, interval_ms=args.interval_ms) as mon:
        time.sleep(args.duration_sec)
    if not mon.samples:
        raise SystemExit(f"NVML returned no power samples. stderr={mon.stderr_text!r}")

    summary = summarize_power(mon.samples)
    summary.update(
        {
            "gpu_id": args.gpu_id,
            "duration_sec": args.duration_sec,
            "interval_ms": args.interval_ms,
            "samples": mon.samples,
        }
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    print(
        f"Idle power mean={summary['mean_power_w']:.2f} W, "
        f"median={summary['median_power_w']:.2f} W, samples={summary['num_samples']}"
    )


if __name__ == "__main__":
    main()
