"""Attribution error as a function of group size, induced from the measured groups of 8.

Every subgroup of a measured group of 8 is itself a group whose subset energies were all
measured, so exact Shapley is known for every group size from 2 to 8 without new runs. For
each size n, this averages the normalized L1 error of Token, standalone and JCalib attribution
over all C(8, n) subgroups of every group. JCalib is fitted leave-one-group-out on the groups
of 8 of all runs of a regime, and applied to the subgroups of the held-out group::

    python analysis/group_size.py --static runs/demo/static/* --continuous runs/demo/continuous/*

The results are printed and written to results/group_size.json, which analysis/figures.py plots.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

from jouleshare.core.jcalib import attribute, fit_ridge, make_examples
from jouleshare.core.shapley import exact_shapley, standalone_proportional, token_proportional
from jouleshare.utils import read_jsonl

GROUP_SIZE = 8
SIZES = list(range(2, GROUP_SIZE + 1))


def measured_groups(run_dir: Path) -> list[dict]:
    """Complete groups of 8 of a static (sweep_records.jsonl) or continuous (cb_records.jsonl) run."""
    energies: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    tokens: dict[str, tuple[list[int], list[int]]] = {}
    full_mask = (1 << GROUP_SIZE) - 1
    if (run_dir / "sweep_records.jsonl").exists():
        for r in read_jsonl(run_dir / "sweep_records.jsonl"):
            energies[r["group_id"]][int(r["mask"])].append(float(r["energy_j"]))
            if int(r["mask"]) == full_mask and len(r["request_ids"]) == GROUP_SIZE:
                tokens[r["group_id"]] = ([int(x) for x in r["input_tokens"]], [int(x) for x in r["output_tokens"]])
    elif (run_dir / "cb_records.jsonl").exists():
        for r in read_jsonl(run_dir / "cb_records.jsonl"):
            energies[r["group_id"]][int(r["mask"])].append(float(r["energy_j"]))
            if int(r["mask"]) == full_mask and int(r["n"]) == GROUP_SIZE:
                pr = r["per_request"]
                tokens[r["group_id"]] = ([int(x["input_tokens"]) for x in pr], [int(x["output_tokens"]) for x in pr])
    else:
        raise SystemExit(f"{run_dir} has neither sweep_records.jsonl nor cb_records.jsonl")

    groups = []
    for group_id, by_mask in sorted(energies.items()):
        if group_id in tokens and all(m in by_mask for m in range(1, full_mask + 1)):
            energy_by_mask = {0: 0.0, **{m: mean(by_mask[m]) for m in range(1, full_mask + 1)}}
            groups.append({"key": f"{run_dir.name}:{group_id}", "energy": energy_by_mask,
                           "input": tokens[group_id][0], "output": tokens[group_id][1]})
    return groups


def subgroup_energies(energy_by_mask: dict[int, float], members: tuple[int, ...]) -> dict[int, float]:
    """Subset energies of a subgroup, re-indexed so that bit b is its b-th member."""
    sub = {0: 0.0}
    for sub_mask in range(1, 1 << len(members)):
        full = 0
        for b, member in enumerate(members):
            if sub_mask & (1 << b):
                full |= 1 << member
        sub[sub_mask] = energy_by_mask[full]
    return sub


def leave_one_group_out_models(groups: list[dict]) -> list[dict]:
    """One JCalib model per group, fitted on the groups of 8 of all the other groups."""
    rows_by_group = {}
    for g in groups:
        phi = exact_shapley(g["energy"], GROUP_SIZE)
        rows_by_group[g["key"]] = [
            {"request_id": str(i), "input_tokens": g["input"][i], "output_tokens": g["output"][i],
             "total_tokens": g["input"][i] + g["output"][i], "shapley_j": phi[i]}
            for i in range(GROUP_SIZE)
        ]
    examples, _ = make_examples(rows_by_group)
    return [fit_ridge([ex for ex in examples if ex["group_id"] != g["key"]], ridge_lambda=1.0) for g in groups]


def errors_by_size(groups: list[dict]) -> dict[str, list[float]]:
    models = leave_one_group_out_models(groups)
    errors = {m: [] for m in ("token", "standalone", "jcalib")}
    for n in SIZES:
        per_size = {m: [] for m in errors}
        for g, model in zip(groups, models):
            for members in combinations(range(GROUP_SIZE), n):
                sub = subgroup_energies(g["energy"], members)
                full = sub[(1 << n) - 1]
                phi = exact_shapley(sub, n)
                inputs = [g["input"][i] for i in members]
                outputs = [g["output"][i] for i in members]
                charges = {
                    "token": token_proportional(full, [a + b for a, b in zip(inputs, outputs)]),
                    "standalone": standalone_proportional(full, [g["energy"][1 << i] for i in members]),
                    "jcalib": attribute(model, [{"input_tokens": a, "output_tokens": b}
                                                for a, b in zip(inputs, outputs)], full),
                }
                for m, c in charges.items():
                    per_size[m].append(sum(abs(x - y) for x, y in zip(c, phi)) / max(full, 1e-12))
        for m in errors:
            errors[m].append(mean(per_size[m]))
    return errors


def main() -> None:
    ap = argparse.ArgumentParser(description="Attribution error versus group size, induced from groups of 8.")
    ap.add_argument("--static", nargs="*", default=[], help="static-batching run directories")
    ap.add_argument("--continuous", nargs="*", default=[], help="continuous-batching run directories")
    ap.add_argument("--output", default="results/group_size.json")
    args = ap.parse_args()
    if not args.static and not args.continuous:
        raise SystemExit("Pass run directories with --static and/or --continuous")

    results = {"group_sizes": SIZES}
    for name, run_dirs in (("static", args.static), ("continuous", args.continuous)):
        if not run_dirs:
            continue
        groups = [g for d in run_dirs for g in measured_groups(Path(d))]
        results[name] = errors_by_size(groups)
        print(f"\n== {name}: {len(groups)} groups of {GROUP_SIZE} ==")
        print("   n  " + "  ".join(f"{n:>5}" for n in SIZES))
        for m, values in results[name].items():
            print(f"  {m:<10} " + "  ".join(f"{v:.3f}" for v in values))
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
