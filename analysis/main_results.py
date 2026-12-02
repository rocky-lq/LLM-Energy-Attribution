"""Main results of the paper, from attributed run directories.

For each batching regime, it reads the attribution (python -m jouleshare.core.shapley) and the
leave-one-group-out JCalib predictions (python -m jouleshare.core.jcalib) of every run, and
computes the normalized L1 error of Token, standalone and JCalib attribution in every group.
It reports their means with bootstrap 95% confidence intervals, paired sign-flip permutation
tests between the methods, the energy saved by batching, and the mean error per workload::

    python analysis/main_results.py --static runs/demo/static/* --continuous runs/demo/continuous/*

The results are printed and written to results/main_results.json, which analysis/figures.py plots.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

METHODS = {"token": "token_abs_error_j", "standalone": "standalone_abs_error_j", "jcalib": "jcalib_abs_error_j"}
WORKLOADS = ["chat", "longbench", "reasoning", "synthetic"]
NUM_RESAMPLES = 20_000


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def load_regime(run_dirs: list[str]) -> tuple[list[dict], dict]:
    """Per-group errors of every run, and the batch and standalone energies of every group."""
    groups = []
    energy = {"batch_j": [], "standalone_j": []}
    for run_dir in map(Path, run_dirs):
        predictions = run_dir / "jcalib" / "per_request_predictions.csv"
        if not predictions.exists():
            raise SystemExit(f"{predictions} not found. Run jouleshare.core.shapley and jouleshare.core.jcalib first.")
        by_group: dict[str, list[dict]] = defaultdict(list)
        for row in csv.DictReader(predictions.open()):
            by_group[row["group_id"]].append(row)
        for group_id, rows in sorted(by_group.items()):
            batch = sum(float(r["shapley_j"]) for r in rows)
            groups.append({
                "run": run_dir.name,
                "group_id": group_id,
                "workload": rows[0]["request_id"].rsplit("_", 1)[0],
                **{m: sum(float(r[col]) for r in rows) / batch for m, col in METHODS.items()},
            })
        for g in json.loads((run_dir / "summary.json").read_text())["groups"]:
            energy["batch_j"].append(g["full_energy_j"])
            energy["standalone_j"].append(g["sum_singleton_energy_j"])
    return groups, energy


def bootstrap_ci(xs: list[float], rng: random.Random) -> tuple[float, float]:
    means = sorted(mean(rng.choices(xs, k=len(xs))) for _ in range(NUM_RESAMPLES))
    return means[int(0.025 * NUM_RESAMPLES)], means[int(0.975 * NUM_RESAMPLES) - 1]


def paired_permutation_p(a: list[float], b: list[float], rng: random.Random) -> float:
    """Two-sided sign-flip permutation test of mean(a - b) = 0."""
    d = [x - y for x, y in zip(a, b)]
    observed = abs(mean(d))
    hits = sum(abs(mean([x if rng.random() < 0.5 else -x for x in d])) >= observed for _ in range(NUM_RESAMPLES))
    return (hits + 1) / (NUM_RESAMPLES + 1)


def regime_results(groups: list[dict], energy: dict, seed: int) -> dict:
    rng = random.Random(seed)
    errors = {m: [g[m] for g in groups] for m in METHODS}
    result = {
        "num_groups": len(groups),
        "mean_l1": {m: mean(xs) for m, xs in errors.items()},
        "ci95": {m: bootstrap_ci(xs, rng) for m, xs in errors.items()},
        "differences": {},
        "mean_batch_energy_j": mean(energy["batch_j"]),
        "mean_standalone_energy_j": mean(energy["standalone_j"]),
        "batching_saving": 1.0 - mean(energy["batch_j"]) / mean(energy["standalone_j"]),
        "per_workload": {
            wl: {m: mean([g[m] for g in groups if g["workload"] == wl]) for m in METHODS}
            for wl in WORKLOADS if any(g["workload"] == wl for g in groups)
        },
    }
    for a, b in (("token", "standalone"), ("jcalib", "token"), ("jcalib", "standalone")):
        result["differences"][f"{a}-{b}"] = {
            "mean": mean(errors[a]) - mean(errors[b]),
            "p": paired_permutation_p(errors[a], errors[b], rng),
        }
    return result


def print_regime(name: str, r: dict) -> None:
    print(f"\n== {name}: {r['num_groups']} groups ==")
    for m in METHODS:
        lo, hi = r["ci95"][m]
        print(f"  {m:<10} mean L1 {r['mean_l1'][m]:.3f}  95% CI [{lo:.3f}, {hi:.3f}]")
    for pair, d in r["differences"].items():
        print(f"  {pair:<19} mean difference {d['mean']:+.3f}  permutation p = {d['p']:.1e}")
    print(f"  batching saving {100 * r['batching_saving']:.0f}%  "
          f"({r['mean_batch_energy_j']:.0f} J batched vs {r['mean_standalone_energy_j']:.0f} J one at a time)")
    print("  per workload (Token / standalone / JCalib):")
    for wl, v in r["per_workload"].items():
        print(f"    {wl:<10} {v['token']:.3f} / {v['standalone']:.3f} / {v['jcalib']:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Main results of the paper from attributed run directories.")
    ap.add_argument("--static", nargs="*", default=[], help="static-batching run directories")
    ap.add_argument("--continuous", nargs="*", default=[], help="continuous-batching run directories")
    ap.add_argument("--seed", type=int, default=20260605, help="seed of the bootstrap and permutation tests")
    ap.add_argument("--output", default="results/main_results.json")
    args = ap.parse_args()
    if not args.static and not args.continuous:
        raise SystemExit("Pass run directories with --static and/or --continuous")

    results = {}
    for name, run_dirs in (("static", args.static), ("continuous", args.continuous)):
        if run_dirs:
            groups, energy = load_regime(run_dirs)
            results[name] = regime_results(groups, energy, args.seed)
            print_regime(name, results[name])
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
