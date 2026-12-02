"""Exact Shapley attribution of measured subset energies.

Run on a measurement directory, it computes the exact Shapley, token-proportional and
standalone-proportional charge of every request and writes attribution/<group>.csv,
summary.json and REPORT.md into it::

    python -m jouleshare.core.shapley --run-dir runs/demo/qwen25_7b_chat

Static runs (sweep_records.jsonl) and continuous-batching runs (cb_records.jsonl) are
recognized from their record file.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean


def exact_shapley(energy_by_mask: dict[int, float], n: int) -> list[float]:
    full_mask = (1 << n) - 1
    missing = [m for m in range(0, full_mask + 1) if m not in energy_by_mask]
    if missing:
        raise ValueError(f"Missing energy values for masks: {missing[:10]}")
    fact = [math.factorial(i) for i in range(n + 1)]
    denom = fact[n]
    phi = [0.0 for _ in range(n)]
    for i in range(n):
        bit = 1 << i
        for mask in range(0, full_mask + 1):
            if mask & bit:
                continue
            size = mask.bit_count()
            weight = fact[size] * fact[n - size - 1] / denom
            marginal = energy_by_mask[mask | bit] - energy_by_mask[mask]
            phi[i] += weight * marginal
    return phi


def token_proportional(full_energy: float, token_counts: list[int]) -> list[float]:
    total = sum(token_counts)
    if total <= 0:
        return [full_energy / len(token_counts) for _ in token_counts]
    return [full_energy * c / total for c in token_counts]


def standalone_proportional(full_energy: float, standalone: list[float]) -> list[float]:
    total = sum(standalone)
    if total <= 0:
        return [full_energy / len(standalone) for _ in standalone]
    return [full_energy * e / total for e in standalone]


ATTRIBUTION_COLUMNS = [
    "group_id",
    "request_id",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "standalone_energy_j",
    "shapley_j",
    "token_prop_j",
    "standalone_prop_j",
]


def attribute_group(
    group_id: str,
    request_ids: list[str],
    energy_by_mask: dict[int, float],
    input_tokens: list[int],
    output_tokens: list[int],
) -> tuple[list[dict], dict]:
    """Exact Shapley, Token and standalone charges of one group, and its error summary.

    ``energy_by_mask`` maps every subset bitmask (bit i = request i) to its energy, with 0 -> 0.0.
    """
    n = len(request_ids)
    full_mask = (1 << n) - 1
    phi = exact_shapley(energy_by_mask, n)
    full_energy = energy_by_mask[full_mask]
    singleton = [energy_by_mask[1 << i] for i in range(n)]
    total_tokens = [int(i) + int(o) for i, o in zip(input_tokens, output_tokens)]
    token_base = token_proportional(full_energy, total_tokens)
    standalone_base = standalone_proportional(full_energy, singleton)

    rows = [
        {
            "group_id": group_id,
            "request_id": request_ids[i],
            "input_tokens": input_tokens[i],
            "output_tokens": output_tokens[i],
            "total_tokens": total_tokens[i],
            "standalone_energy_j": singleton[i],
            "shapley_j": phi[i],
            "token_prop_j": token_base[i],
            "standalone_prop_j": standalone_base[i],
        }
        for i in range(n)
    ]

    scale = max(full_energy, 1e-12)
    efficiency_error = abs(sum(phi) - full_energy)
    token_errors = [abs(a - b) for a, b in zip(phi, token_base)]
    standalone_errors = [abs(a - b) for a, b in zip(phi, standalone_base)]
    summary = {
        "group_id": group_id,
        "n": n,
        "full_energy_j": full_energy,
        "sum_singleton_energy_j": sum(singleton),
        "batching_saving": 1.0 - full_energy / max(sum(singleton), 1e-12),
        "efficiency_error_j": efficiency_error,
        "efficiency_relative_error": efficiency_error / scale,
        "shapley_vs_token_l1": sum(token_errors) / scale,
        "shapley_vs_standalone_l1": sum(standalone_errors) / scale,
        "max_token_abs_error_j": max(token_errors),
        "max_token_relative_error": max(token_errors) / scale,
        "max_standalone_abs_error_j": max(standalone_errors),
        "max_standalone_relative_error": max(standalone_errors) / scale,
    }
    return rows, summary


def write_attribution(run_dir: Path, rows_by_group: dict[str, list[dict]], summaries: list[dict]) -> dict:
    """Write attribution/<group>.csv, summary.json and REPORT.md into ``run_dir``."""
    if not summaries:
        raise SystemExit("No complete groups available for Shapley computation.")
    attr_dir = run_dir / "attribution"
    attr_dir.mkdir(parents=True, exist_ok=True)
    for group_id, rows in rows_by_group.items():
        with (attr_dir / f"{group_id}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=ATTRIBUTION_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)

    summary = {
        "num_groups": len(summaries),
        "mean_batching_saving": mean(s["batching_saving"] for s in summaries),
        "mean_efficiency_relative_error": mean(s["efficiency_relative_error"] for s in summaries),
        "mean_shapley_vs_token_l1": mean(s["shapley_vs_token_l1"] for s in summaries),
        "mean_shapley_vs_standalone_l1": mean(s["shapley_vs_standalone_l1"] for s in summaries),
        "max_token_relative_error": max(s["max_token_relative_error"] for s in summaries),
        "max_standalone_relative_error": max(s["max_standalone_relative_error"] for s in summaries),
        "groups": summaries,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    report = [
        "# JouleShare Run Report",
        "",
        f"- Complete groups: {summary['num_groups']}",
        f"- Mean batching saving: {summary['mean_batching_saving']:.4f}",
        f"- Mean Shapley efficiency relative error: {summary['mean_efficiency_relative_error']:.3e}",
        f"- Mean Shapley vs token L1: {summary['mean_shapley_vs_token_l1']:.4f}",
        f"- Mean Shapley vs standalone L1: {summary['mean_shapley_vs_standalone_l1']:.4f}",
        f"- Max token baseline per-request relative error: {summary['max_token_relative_error']:.4f}",
        f"- Max standalone baseline per-request relative error: {summary['max_standalone_relative_error']:.4f}",
        "",
        "## Groups",
    ]
    for s in summaries:
        report.append(
            f"- {s['group_id']}: full={s['full_energy_j']:.2f} J, "
            f"sum_singleton={s['sum_singleton_energy_j']:.2f} J, "
            f"saving={s['batching_saving']:.4f}, "
            f"eff_err={s['efficiency_relative_error']:.3e}, "
            f"max_token_err={s['max_token_relative_error']:.4f}"
        )
    (run_dir / "REPORT.md").write_text("\n".join(report) + "\n")
    return summary


def latest_static_records(path: Path) -> list[dict]:
    """Static sweep records, keeping the last one written for each (group, mask, repeat)."""
    latest: dict[tuple[str, int, int], dict] = {}
    with path.open() as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                latest[(str(row["group_id"]), int(row["mask"]), int(row["repeat"]))] = row
    return list(latest.values())


def group_request_ids(run_dir: Path) -> dict[str, list[str]]:
    """Request ids of each group, from the groups file named in config_effective.json."""
    config_path = run_dir / "config_effective.json"
    if not config_path.exists():
        return {}
    groups_value = json.loads(config_path.read_text()).get("groups_path")
    if not groups_value:
        return {}
    groups_path = Path(groups_value)
    for candidate in [groups_path, Path.cwd() / groups_path, run_dir / groups_path]:
        if candidate.exists():
            groups = json.loads(candidate.read_text())
            return {str(group["group_id"]): list(group["request_ids"]) for group in groups}
    return {}


def attribute_static_run(run_dir: Path, min_repeats: int = 1) -> tuple[dict, list]:
    """Average repeated measurements of each subset, then attribute every complete group."""
    by_group: dict[str, list[dict]] = defaultdict(list)
    for row in latest_static_records(run_dir / "sweep_records.jsonl"):
        by_group[row["group_id"]].append(row)
    expected_request_ids = group_request_ids(run_dir)

    rows_by_group: dict[str, list[dict]] = {}
    summaries = []
    for group_id, rows in sorted(by_group.items()):
        request_ids = expected_request_ids.get(str(group_id))
        if request_ids is None:
            request_ids = max(rows, key=lambda r: int(r["mask"]).bit_count())["request_ids"]
        full_mask = (1 << len(request_ids)) - 1
        by_mask: dict[int, list[dict]] = defaultdict(list)
        for row in rows:
            by_mask[int(row["mask"])].append(row)
        missing = [m for m in range(1, full_mask + 1) if len(by_mask.get(m, [])) < min_repeats]
        if missing:
            print(f"Skipping {group_id}: incomplete masks {missing[:8]}")
            continue
        energy_by_mask = {0: 0.0}
        for mask in range(1, full_mask + 1):
            energy_by_mask[mask] = mean(float(r["energy_j"]) for r in by_mask[mask])
        full_row = by_mask[full_mask][0]
        rows_by_group[group_id], group_summary = attribute_group(
            group_id, full_row["request_ids"], energy_by_mask, full_row["input_tokens"], full_row["output_tokens"]
        )
        summaries.append(group_summary)
    return rows_by_group, summaries


def attribute_continuous_run(run_dir: Path) -> tuple[dict, list]:
    """Attribute every complete group of a continuous-batching run."""
    by_group: dict[str, dict[int, dict]] = defaultdict(dict)
    with (run_dir / "cb_records.jsonl").open() as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                by_group[r["group_id"]][int(r["mask"])] = r

    rows_by_group: dict[str, list[dict]] = {}
    summaries = []
    for group_id, rows_by_mask in sorted(by_group.items()):
        full_mask = (1 << max(int(r["n"]) for r in rows_by_mask.values())) - 1
        missing = [m for m in range(1, full_mask + 1) if m not in rows_by_mask]
        if missing:
            print(f"Skipping {group_id}: incomplete masks {missing[:8]}")
            continue
        energy_by_mask = {0: 0.0}
        for mask in range(1, full_mask + 1):
            energy_by_mask[mask] = float(rows_by_mask[mask]["energy_j"])
        # The full-group record lists its requests in group order, with their measured token counts.
        per_request = rows_by_mask[full_mask]["per_request"]
        rows_by_group[group_id], group_summary = attribute_group(
            group_id,
            [pr["id"] for pr in per_request],
            energy_by_mask,
            [pr["input_tokens"] for pr in per_request],
            [pr["output_tokens"] for pr in per_request],
        )
        summaries.append(group_summary)
    return rows_by_group, summaries


def main() -> None:
    parser = argparse.ArgumentParser(description="Exact Shapley attribution of one measurement directory.")
    parser.add_argument("--run-dir", required=True, help="directory with sweep_records.jsonl or cb_records.jsonl")
    parser.add_argument("--min-repeats", type=int, default=1, help="static runs: repeats required per subset")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    if (run_dir / "sweep_records.jsonl").exists():
        rows_by_group, summaries = attribute_static_run(run_dir, args.min_repeats)
    elif (run_dir / "cb_records.jsonl").exists():
        rows_by_group, summaries = attribute_continuous_run(run_dir)
    else:
        raise SystemExit(f"{run_dir} has neither sweep_records.jsonl nor cb_records.jsonl")
    summary = write_attribution(run_dir, rows_by_group, summaries)
    print(json.dumps({k: v for k, v in summary.items() if k != "groups"}, indent=2))


if __name__ == "__main__":
    main()
