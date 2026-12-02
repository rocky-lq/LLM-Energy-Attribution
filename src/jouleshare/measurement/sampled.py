"""Sampled-Shapley energy measurement for larger groups (n=16 in the paper).

Exact Shapley enumerates all 2^n-1 coalitions -- intractable past n~8. Castro et
al. (2009) instead estimate

    phi_hat_i = (1/m) * sum_over_permutations [ E(prefix incl. i) - E(prefix) ]

by sampling m random join orders (permutations) and measuring, for each, the
energy of every *prefix coalition* (n measurements per permutation). Cost m*n
instead of 2^n; unbiased; error ~ 1/sqrt(m).

This driver generates the permutation schedule ONCE (seeded, persisted to
``schedule_<group>.json`` before any GPU work), then executes it. Two regimes,
same measurement layer as jouleshare.measurement.exact:

  --regime static     : one static batch per coalition, as in jouleshare.measurement.exact.
  --regime continuous : continuous batching -- each request injected at its fixed
                        arrival offset (index * arrival_gap in the original group
                        order, as in jouleshare.measurement.exact) into a shared
                        AsyncLLMEngine.

Records are written to ``sweep_records.jsonl`` (or a slice file), one row per
measured unit, keyed by (kind, perm_index, prefix_len) so --resume skips only
what is already measured. Antithetic sampling (on by default) pairs each base
permutation with its reversal for variance reduction. --extend-permutations grows
an existing schedule with more seeded permutations, and --schedule-slice splits the
units of a schedule across several jobs::

    python -m jouleshare.measurement.sampled --regime static --model-path Qwen/Qwen2.5-7B-Instruct \\
        --prompts-path data/chat_prompts.jsonl --groups-path data/n16/chat_groups.json \\
        --idle-power-json runs/demo/idle_gpu0.json --output-dir runs/demo_n16/static/chat

Then ``python -m jouleshare.core.sampled_shapley --run-dir <output-dir>`` estimates Shapley.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from statistics import mean, pstdev

from jouleshare.core.energy import read_idle_power_w
from jouleshare.measurement.engines import ArrivalRequest
from jouleshare.measurement.exact import (
    load_continuous_runner,
    load_static_runner,
    measure_continuous_replay,
    measure_static_batch,
)
from jouleshare.utils import read_jsonl


# --------------------------------------------------------------------------- #
# Permutation schedule (deterministic, extend-safe)
# --------------------------------------------------------------------------- #
def build_permutations(n: int, num_permutations: int, antithetic: bool, seed: int) -> list[list[int]]:
    """Generate ``num_permutations`` permutations of range(n), deterministically.

    Streaming-deterministic: the same (seed, antithetic) prefix is identical for
    any larger num_permutations -- this is what makes --extend-permutations safe.
    Antithetic mode pairs each base permutation with its reversal, so bootstrap
    resampling can treat the correlated pair as one unit; it requires an even
    count (rounded up with a warning).
    """
    rng = random.Random(seed)
    perms: list[list[int]] = []
    if antithetic:
        if num_permutations % 2 != 0:
            num_permutations += 1
            print(f"[schedule] antithetic requires even m; bumped to {num_permutations}")
        for _ in range(num_permutations // 2):
            base = list(range(n))
            rng.shuffle(base)
            perms.append(base)
            perms.append(list(reversed(base)))
    else:
        for _ in range(num_permutations):
            base = list(range(n))
            rng.shuffle(base)
            perms.append(base)
    return perms


def schedule_path(run_dir: Path, group_id: str) -> Path:
    return run_dir / f"schedule_{group_id}.json"


def load_or_build_schedule(
    run_dir: Path,
    group: dict,
    *,
    num_permutations: int,
    antithetic: bool,
    seed: int,
    regime: str,
    arrival_gap_sec: float,
    extend_permutations: int | None,
) -> dict:
    """Return (and persist) the permutation schedule for one group.

    On --extend-permutations, regenerate a longer schedule with the SAME seed and
    assert the existing prefix is byte-identical before overwriting, so already
    measured permutations keep their indices.
    """
    gid = group["group_id"]
    request_ids = list(group["request_ids"])
    n = len(request_ids)
    path = schedule_path(run_dir, gid)

    target_m = num_permutations
    if extend_permutations is not None:
        if not path.exists():
            raise SystemExit(f"--extend-permutations needs an existing {path}")
        target_m = int(extend_permutations)

    if path.exists() and extend_permutations is None:
        sched = json.loads(path.read_text())
        if sched["n"] != n or sched["request_ids"] != request_ids:
            raise SystemExit(f"Schedule {path} disagrees with group {gid}; delete to regenerate")
        if sched.get("antithetic") != antithetic or sched.get("seed") != seed:
            raise SystemExit(f"Schedule {path} has different sampling config; delete to regenerate")
        if len(sched["permutations"]) < num_permutations:
            # Requested more than persisted without --extend-permutations: treat as extend.
            target_m = num_permutations
        else:
            return sched

    perms = build_permutations(n, target_m, antithetic, seed)
    if path.exists():
        old = json.loads(path.read_text())
        old_perms = old["permutations"]
        if perms[: len(old_perms)] != old_perms:
            raise SystemExit(
                f"Extending {path} would change existing permutations -- seed/antithetic mismatch"
            )
        print(f"[schedule] {gid}: extend {len(old_perms)} -> {len(perms)} permutations")
    sched = {
        "group_id": gid,
        "n": n,
        "request_ids": request_ids,
        "num_permutations": len(perms),
        "antithetic": antithetic,
        "seed": seed,
        "regime": regime,
        "arrival_gap_sec": arrival_gap_sec if regime == "continuous" else None,
        "permutations": perms,
    }
    path.write_text(json.dumps(sched, indent=2))
    return sched


def prefix_mask(perm: list[int], prefix_len: int) -> int:
    m = 0
    for j in range(prefix_len):
        m |= 1 << perm[j]
    return m


def enumerate_units(sched: dict) -> list[tuple]:
    """Flat, ordered list of measurement units for one group.

    Units: ("singleton", player) for all n Solo baselines, then
    ("prefix", perm_index, prefix_len) for every prefix of every permutation.
    Ordered so --schedule-slice striping stays reproducible.
    """
    n = sched["n"]
    units: list[tuple] = [("singleton", p) for p in range(n)]
    for pi in range(len(sched["permutations"])):
        for k in range(1, n + 1):
            units.append(("prefix", pi, k))
    return units


def unit_key_from_row(row: dict) -> tuple:
    if row["kind"] == "singleton":
        return ("singleton", int(row["player"]))
    return ("prefix", int(row["perm_index"]), int(row["prefix_len"]))


# --------------------------------------------------------------------------- #
# Measurement of one coalition (static batch or continuous-batching replay)
# --------------------------------------------------------------------------- #
def build_static_measurer(args, prompts: dict[str, str], idle_power_w: float):
    runner = load_static_runner(args, list(prompts.values())[:2])

    def measure(selected_ids: list[str]) -> dict:
        out = measure_static_batch(runner, [prompts[rid] for rid in selected_ids], args, idle_power_w)
        return {
            "energy_j": out["energy_j"],
            "duration_sec": out["duration_sec"],
            "input_tokens": list(out["input_tokens"]),
            "output_tokens": list(out["output_tokens"]),
            "mean_power_w": out["mean_power_w"],
            "median_power_w": out["median_power_w"],
            "num_power_samples": out["num_power_samples"],
        }

    return measure


def build_continuous_measurer(args, prompts: dict[str, str], idle_power_w: float, arrivals: dict[str, float]):
    runner = load_continuous_runner(args, next(iter(prompts.values())))

    def measure(selected_ids: list[str]) -> dict:
        reqs = [ArrivalRequest(rid, prompts[rid], arrivals[rid]) for rid in selected_ids]
        out = measure_continuous_replay(runner, reqs, args, idle_power_w)
        by_id = {t.request_id: t for t in out["timings"]}
        return {
            "energy_j": out["energy_j"],
            "duration_sec": out["duration_sec"],
            "input_tokens": [by_id[rid].input_tokens for rid in selected_ids],
            "output_tokens": [by_id[rid].output_tokens for rid in selected_ids],
            "mean_power_w": out["mean_power_w"],
            "median_power_w": out["median_power_w"],
            "num_power_samples": out["num_power_samples"],
        }

    return measure


# --------------------------------------------------------------------------- #
def existing_units(records_path: Path) -> set[tuple]:
    """Set of (group_id, unit_key) already measured. group_id is REQUIRED in the
    key: unit tuples repeat across groups (every group has singleton 0, prefix 0/1,
    ...), so a group-blind set would skip every group after the first."""
    done: set[tuple] = set()
    if not records_path.exists():
        return done
    with records_path.open() as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                done.add((str(row["group_id"]), unit_key_from_row(row)))
    return done


def slice_units(units: list[tuple], schedule_slice: str | None) -> list[tuple]:
    if not schedule_slice:
        return units
    i_str, k_str = schedule_slice.split("/")
    i, k = int(i_str), int(k_str)
    if not (0 <= i < k):
        raise SystemExit(f"--schedule-slice i/k needs 0<=i<k, got {schedule_slice}")
    return units[i::k]


def records_filename(schedule_slice: str | None) -> str:
    if not schedule_slice:
        return "sweep_records.jsonl"
    i_str, k_str = schedule_slice.split("/")
    return f"sweep_records.slice{int(i_str)}of{int(k_str)}.jsonl"


def main() -> None:
    ap = argparse.ArgumentParser(description="Sampled-Shapley energy measurement along random permutations.")
    ap.add_argument("--regime", choices=["static", "continuous"], default="static")
    ap.add_argument("--run-id", help="default: name of the output directory")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--groups-path", required=True)
    ap.add_argument("--prompts-path", required=True)
    ap.add_argument("--group-ids", help="comma-separated subset of group_ids to run")
    ap.add_argument("--num-permutations", type=int, default=200)
    ap.add_argument("--antithetic", action=argparse.BooleanOptionalAction, default=True,
                    help="pair each permutation with its reversal (default: on)")
    ap.add_argument("--seed", type=int, default=20260605)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true",
                    help="write schedule(s) + unit plan only; no GPU, no measurement")
    ap.add_argument("--extend-permutations", type=int,
                    help="grow an existing schedule to M_NEW seeded permutations")
    ap.add_argument("--schedule-slice", help="i/k: run only stripe i of k units")
    ap.add_argument("--arrival-gap-sec", type=float, default=0.5, help="continuous: gap between request arrivals")
    # measurement layer
    ap.add_argument("--model-path")
    ap.add_argument("--gpu-id", type=int, default=0)
    ap.add_argument("--idle-power-json")
    ap.add_argument("--idle-power-w", type=float)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--ignore-eos", action="store_true",
                    help="always generate --max-tokens tokens (default: stop at EOS, as in the exact measurement)")
    ap.add_argument("--power-interval-ms", type=int, default=100)
    ap.add_argument("--sleep-between-runs-sec", type=float, default=0.5, help="static: pause before each run")
    ap.add_argument("--tensor-parallel-size", type=int, default=1)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--no-chat-template", action="store_true")
    args = ap.parse_args()

    run_dir = Path(args.output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    args.run_id = args.run_id or run_dir.name

    all_groups = json.loads(Path(args.groups_path).read_text())
    if args.group_ids:
        wanted = {g.strip() for g in args.group_ids.split(",") if g.strip()}
        all_groups = [g for g in all_groups if g["group_id"] in wanted]
        if not all_groups:
            raise SystemExit(f"No groups match --group-ids {args.group_ids}")

    prompts = {row["id"]: row["prompt"] for row in read_jsonl(args.prompts_path)}

    # Build/persist every schedule first (deterministic, before any GPU work).
    schedules = {}
    for group in all_groups:
        schedules[group["group_id"]] = load_or_build_schedule(
            run_dir, group,
            num_permutations=args.num_permutations, antithetic=args.antithetic, seed=args.seed,
            regime=args.regime, arrival_gap_sec=args.arrival_gap_sec,
            extend_permutations=args.extend_permutations,
        )

    records_path = run_dir / records_filename(args.schedule_slice)
    config_snapshot = {k: v for k, v in vars(args).items()}
    config_snapshot["process_start_wall"] = time.time()
    (run_dir / "config_effective.json").write_text(json.dumps(config_snapshot, indent=2))

    if args.dry_run:
        total = 0
        for gid, sched in schedules.items():
            units = slice_units(enumerate_units(sched), args.schedule_slice)
            total += len(units)
            print(f"[dry-run] {gid}: n={sched['n']} m={sched['num_permutations']} "
                  f"antithetic={sched['antithetic']} units={len(units)} "
                  f"(masks/perm={sched['n']}, singletons={sched['n']})")
        print(f"[dry-run] schedules written under {run_dir}; total planned units={total}")
        return

    idle_power_w = read_idle_power_w(args.idle_power_json, args.idle_power_w)
    print(f"Using idle power: {idle_power_w:.2f} W  regime={args.regime}", flush=True)

    # One persistent runner for all groups in this job (model load is the expensive part).
    measurer = None

    def get_measurer(arrivals: dict[str, float]):
        nonlocal measurer
        if measurer is not None:
            return measurer
        if not args.model_path:
            raise SystemExit("Measurement needs --model-path")
        if args.regime == "static":
            print("Loading vLLM (static batch runner)...", flush=True)
            measurer = build_static_measurer(args, prompts, idle_power_w)
        else:
            print("Loading vLLM (async continuous runner)...", flush=True)
            measurer = build_continuous_measurer(args, prompts, idle_power_w, arrivals)
        return measurer

    # Continuous-batching arrival offset of every request in this job: its index in its group
    # times the arrival gap. Keyed by request id, so one persistent measurer serves all groups.
    all_arrivals = {
        rid: round(i * args.arrival_gap_sec, 4)
        for group in all_groups
        for i, rid in enumerate(group["request_ids"])
    }

    done = existing_units(records_path) if args.resume else set()
    rec_f = records_path.open("a")

    for group in all_groups:
        gid = group["group_id"]
        sched = schedules[gid]
        request_ids = sched["request_ids"]
        n = sched["n"]

        # unit tuples are already in unit_key form: ("singleton",p) / ("prefix",pi,k)
        units = slice_units(enumerate_units(sched), args.schedule_slice)
        pending = [u for u in units if (gid, u) not in done]
        print(f"=== group {gid} n={n} m={sched['num_permutations']} "
              f"units={len(units)} pending={len(pending)} ({time.strftime('%H:%M:%S')}) ===",
              flush=True)
        if not pending:
            continue

        m = get_measurer(all_arrivals)
        fullE_samples: list[float] = []
        t_group = time.monotonic()
        for idx, unit in enumerate(pending):
            if unit[0] == "singleton":
                player = unit[1]
                prefix_len = 1
                perm_index = -1
                mask = 1 << player
                sel = [request_ids[player]]
            else:
                _, perm_index, prefix_len = unit
                player = -1
                perm = sched["permutations"][perm_index]
                mask = prefix_mask(perm, prefix_len)
                sel = [request_ids[j] for j in perm[:prefix_len]]

            out = m(sel)
            row = {
                "run_id": args.run_id, "regime": args.regime,
                "group_id": gid, "kind": unit[0],
                "perm_index": perm_index, "prefix_len": prefix_len, "player": player,
                "mask": mask, "num_requests": len(sel), "request_ids": sel,
                "input_tokens": out["input_tokens"], "output_tokens": out["output_tokens"],
                "energy_j": out["energy_j"], "duration_sec": out["duration_sec"],
                "mean_power_w": out["mean_power_w"], "median_power_w": out["median_power_w"],
                "num_power_samples": out["num_power_samples"],
                "idle_power_w": idle_power_w,
                "created_at_monotonic": time.monotonic(),
            }
            rec_f.write(json.dumps(row, ensure_ascii=False) + "\n")
            rec_f.flush()
            done.add((gid, unit))
            if prefix_len == n:
                fullE_samples.append(out["energy_j"])
            if (idx + 1) % 50 == 0 or idx + 1 == len(pending):
                el = time.monotonic() - t_group
                rate = (idx + 1) / max(el, 1e-9)
                eta = (len(pending) - idx - 1) / max(rate, 1e-9)
                print(f"  {gid} {idx + 1}/{len(pending)} "
                      f"({rate:.2f} units/s, eta {eta / 60:.1f} min)", flush=True)
        if fullE_samples:
            print(f"  {gid} E(N): mean={mean(fullE_samples):.1f}J "
                  f"cv={100 * pstdev(fullE_samples) / max(mean(fullE_samples), 1e-9):.1f}% "
                  f"(n_full={len(fullE_samples)})", flush=True)

    rec_f.close()
    print(f"Records: {records_path}", flush=True)


if __name__ == "__main__":
    main()
