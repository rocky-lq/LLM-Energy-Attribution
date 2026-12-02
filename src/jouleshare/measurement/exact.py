"""Measure the active GPU energy of every subset of each request group.

For a group of n requests, v(S) is the active GPU energy of serving only the requests in S.
It is measured for all 2^n - 1 non-empty subsets, under one of two serving regimes:

  --regime static      each subset is served as one static batch (offline ``LLM.generate``).
                       Records go to sweep_records.jsonl and power traces to power/.
  --regime continuous  each subset is replayed on one persistent ``AsyncLLMEngine``, with
                       request i arriving at i * --arrival-gap-sec, under continuous batching.
                       Records go to cb_records.jsonl.

Active energy is the NVML power above the idle power, integrated over time. Then run
``python -m jouleshare.core.shapley --run-dir <output-dir>`` for the per-request attribution.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from statistics import mean

from jouleshare.core.energy import integrate_active_energy_j, read_idle_power_w, summarize_power
from jouleshare.measurement.engines import ArrivalRequest, AsyncContinuousRunner, VllmBatchRunner
from jouleshare.measurement.nvml import NvmlPowerMonitor
from jouleshare.utils import append_jsonl, read_jsonl, write_jsonl

PAD_SEC = 0.2  # power is also sampled for this long before and after each run


def load_static_runner(args, warmup_prompts: list[str]) -> VllmBatchRunner:
    runner = VllmBatchRunner(
        model_path=args.model_path,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        apply_chat_template=not args.no_chat_template,
    )
    # Warm up kernels and CUDA graphs before measured runs.
    runner.generate(warmup_prompts, max_tokens=min(16, args.max_tokens),
                    temperature=args.temperature, ignore_eos=args.ignore_eos)
    time.sleep(1.0)
    return runner


def load_continuous_runner(args, warmup_prompt: str) -> AsyncContinuousRunner:
    runner = AsyncContinuousRunner(
        model_path=args.model_path,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        apply_chat_template=not args.no_chat_template,
    )
    # Warm up kernels and CUDA graphs before measured replays.
    runner.replay([ArrivalRequest("warmup", warmup_prompt, 0.0)], max_tokens=8, temperature=0.0, ignore_eos=True)
    time.sleep(1.0)
    return runner


def measure_static_batch(runner: VllmBatchRunner, prompts: list[str], args, idle_power_w: float) -> dict:
    """Serve ``prompts`` as one static batch and integrate active GPU energy over the run."""
    time.sleep(args.sleep_between_runs_sec)
    with NvmlPowerMonitor(gpu_id=args.gpu_id, interval_ms=args.power_interval_ms) as mon:
        time.sleep(PAD_SEC)
        start_wall, start = time.time(), time.monotonic()
        result = runner.generate(prompts, max_tokens=args.max_tokens,
                                 temperature=args.temperature, ignore_eos=args.ignore_eos)
        end, end_wall = time.monotonic(), time.time()
        time.sleep(PAD_SEC)
    if not mon.samples:
        raise SystemExit(f"NVML returned no samples. stderr={mon.stderr_text!r}")
    power = summarize_power(mon.samples)
    return {
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "duration_sec": end - start,
        "generation_start_monotonic": start,
        "generation_end_monotonic": end,
        "generation_start_wall": start_wall,
        "generation_end_wall": end_wall,
        "energy_j": integrate_active_energy_j(mon.samples, idle_power_w),
        "mean_power_w": power["mean_power_w"],
        "median_power_w": power["median_power_w"],
        "num_power_samples": power["num_samples"],
        "samples": mon.samples,
    }


def measure_continuous_replay(
    runner: AsyncContinuousRunner, arrivals: list[ArrivalRequest], args, idle_power_w: float
) -> dict:
    """Replay ``arrivals`` under continuous batching and integrate active GPU energy over the replay."""
    with NvmlPowerMonitor(gpu_id=args.gpu_id, interval_ms=args.power_interval_ms) as mon:
        time.sleep(PAD_SEC)
        res = runner.replay(arrivals, max_tokens=args.max_tokens,
                            temperature=args.temperature, ignore_eos=args.ignore_eos)
        time.sleep(PAD_SEC)
    if not mon.samples:
        raise SystemExit(f"NVML returned no samples. stderr={mon.stderr_text!r}")
    power = summarize_power(mon.samples)
    return {
        "energy_j": integrate_active_energy_j(
            mon.samples, idle_power_w, timestamp_key="timestamp_monotonic",
            start_time=res.start_monotonic, end_time=res.end_monotonic,
        ),
        "duration_sec": res.duration_sec,
        "timings": res.timings,
        "mean_power_w": power["mean_power_w"],
        "median_power_w": power["median_power_w"],
        "num_power_samples": power["num_samples"],
    }


def measured_keys(records_path: Path) -> set[tuple]:
    """(group, mask, repeat) of every static record, or (group, mask) of every continuous record."""
    if not records_path.exists():
        return set()
    return {
        (row["group_id"], int(row["mask"])) + ((int(row["repeat"]),) if "repeat" in row else ())
        for row in read_jsonl(records_path)
    }


def over_budget(start: float, group_durations: list[float], budget_sec: float | None) -> bool:
    """True if the next group, at the mean duration of the groups so far, would exceed the budget."""
    if budget_sec is None or not group_durations:
        return False
    return time.monotonic() - start + mean(group_durations) > budget_sec


def sweep_static(args, groups: list[dict], prompts: dict[str, str], idle_power_w: float, run_dir: Path) -> None:
    records_path = run_dir / "sweep_records.jsonl"
    done = measured_keys(records_path) if args.resume else set()

    def complete(group: dict) -> bool:
        n = len(group["request_ids"])
        return all((group["group_id"], m, r) in done for m in range(1, 1 << n) for r in range(args.repeats))

    if all(complete(g) for g in groups):
        print(f"All {len(groups)} groups already measured.")
        return
    print("Loading vLLM (static batch runner)...", flush=True)
    runner = load_static_runner(args, [prompts[rid] for rid in groups[0]["request_ids"][:2]])

    sweep_start = time.monotonic()
    group_durations: list[float] = []
    for group_index, group in enumerate(groups):
        gid = group["group_id"]
        if complete(group):
            print(f"Skipping complete group {gid}")
            continue
        if over_budget(sweep_start, group_durations, args.time_budget_sec):
            print(f"Stopping before group {gid}: time budget of {args.time_budget_sec:.0f}s reached")
            break
        group_start = time.monotonic()
        request_ids = group["request_ids"]
        n = len(request_ids)
        print(f"Group {group_index + 1}/{len(groups)} {gid} n={n}", flush=True)
        for mask in range(1, 1 << n):
            selected_ids = [request_ids[i] for i in range(n) if mask & (1 << i)]
            for rep in range(args.repeats):
                if (gid, mask, rep) in done:
                    continue
                print(f"  mask={mask:0{n}b} rep={rep} num={len(selected_ids)}", flush=True)
                out = measure_static_batch(runner, [prompts[rid] for rid in selected_ids], args, idle_power_w)
                power_rel = Path("power") / f"group_{gid}" / f"mask_{mask:0{n}b}_rep_{rep}.jsonl"
                write_jsonl(out.pop("samples"), run_dir / power_rel)
                append_jsonl(records_path, {
                    "run_id": args.run_id,
                    "group_id": gid,
                    "group_index": group_index,
                    "mask": mask,
                    "request_ids": selected_ids,
                    "repeat": rep,
                    "num_requests": len(selected_ids),
                    "input_tokens": out["input_tokens"],
                    "output_tokens": out["output_tokens"],
                    "duration_sec": out["duration_sec"],
                    "generation_start_monotonic": out["generation_start_monotonic"],
                    "generation_end_monotonic": out["generation_end_monotonic"],
                    "generation_start_wall": out["generation_start_wall"],
                    "generation_end_wall": out["generation_end_wall"],
                    "idle_power_w": idle_power_w,
                    "energy_j": out["energy_j"],
                    "mean_power_w": out["mean_power_w"],
                    "median_power_w": out["median_power_w"],
                    "num_power_samples": out["num_power_samples"],
                    "samples_path": str(power_rel),
                    "created_at_monotonic": time.monotonic(),
                })
        group_durations.append(time.monotonic() - group_start)
        print(f"Completed group {gid} in {group_durations[-1]:.1f}s", flush=True)
    print(f"Records: {records_path}")


def sweep_continuous(args, groups: list[dict], prompts: dict[str, str], idle_power_w: float, run_dir: Path) -> None:
    records_path = run_dir / "cb_records.jsonl"
    done = measured_keys(records_path) if args.resume else set()

    def complete(group: dict) -> bool:
        return all((group["group_id"], m) in done for m in range(1, 1 << len(group["request_ids"])))

    if all(complete(g) for g in groups):
        print(f"All {len(groups)} groups already measured.")
        return
    print("Loading vLLM (async continuous runner)...", flush=True)
    runner = load_continuous_runner(args, next(iter(prompts.values())))

    sweep_start = time.monotonic()
    group_durations: list[float] = []
    for group_index, group in enumerate(groups):
        gid = group["group_id"]
        if complete(group):
            print(f"Skipping complete group {gid}")
            continue
        if over_budget(sweep_start, group_durations, args.time_budget_sec):
            print(f"Stopping before group {gid}: time budget of {args.time_budget_sec:.0f}s reached")
            break
        group_start = time.monotonic()
        request_ids = group["request_ids"]
        n = len(request_ids)
        offsets = [round(i * args.arrival_gap_sec, 4) for i in range(n)]
        print(f"Group {group_index + 1}/{len(groups)} {gid} n={n}", flush=True)
        for mask in range(1, 1 << n):
            if (gid, mask) in done:
                continue
            selected = [i for i in range(n) if mask & (1 << i)]
            arrivals = [ArrivalRequest(request_ids[i], prompts[request_ids[i]], offsets[i]) for i in selected]
            reps = [measure_continuous_replay(runner, arrivals, args, idle_power_w) for _ in range(args.repeats)]
            append_jsonl(records_path, {
                "group_id": gid,
                "mask": mask,
                "n": n,
                "selected_ids": [request_ids[i] for i in selected],
                "energy_j": mean(r["energy_j"] for r in reps),
                "per_request": [
                    {"id": t.request_id, "input_tokens": t.input_tokens, "output_tokens": t.output_tokens}
                    for t in reps[-1]["timings"]
                ],
            })
        group_durations.append(time.monotonic() - group_start)
        print(f"Completed group {gid} in {group_durations[-1]:.1f}s", flush=True)
    print(f"Records: {records_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure the energy of every subset of each request group.")
    parser.add_argument("--regime", choices=["static", "continuous"], required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--prompts-path", required=True)
    parser.add_argument("--groups-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--idle-power-json", help="output of python -m jouleshare.measurement.idle")
    parser.add_argument("--idle-power-w", type=float)
    parser.add_argument("--run-id", help="default: name of the output directory")
    parser.add_argument("--max-groups", type=int, help="measure only the first N groups")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--ignore-eos", action="store_true", help="always generate --max-tokens tokens")
    parser.add_argument("--arrival-gap-sec", type=float, default=0.5, help="continuous: gap between request arrivals")
    parser.add_argument("--sleep-between-runs-sec", type=float, default=0.5, help="static: pause before each run")
    parser.add_argument("--time-budget-sec", type=float, help="stop before a group that would exceed this budget")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--power-interval-ms", type=int, default=100)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--no-chat-template", action="store_true")
    parser.add_argument("--resume", action="store_true", help="skip subsets already in the record file")
    args = parser.parse_args()

    idle_power_w = read_idle_power_w(args.idle_power_json, args.idle_power_w)
    print(f"Using idle power: {idle_power_w:.2f} W")
    run_dir = Path(args.output_dir)
    args.run_id = args.run_id or run_dir.name
    prompts = {row["id"]: row["prompt"] for row in read_jsonl(args.prompts_path)}
    groups = json.loads(Path(args.groups_path).read_text())[: args.max_groups]

    run_dir.mkdir(parents=True, exist_ok=True)
    config = dict(vars(args), idle_power_w=idle_power_w, process_start_wall=time.time())
    (run_dir / "config_effective.json").write_text(json.dumps(config, indent=2))
    sweep = sweep_static if args.regime == "static" else sweep_continuous
    sweep(args, groups, prompts, idle_power_w, run_dir)


if __name__ == "__main__":
    main()
