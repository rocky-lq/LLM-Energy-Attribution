"""Build new request groups for the four workloads: chat, LongBench, reasoning and synthetic.

The workloads of the paper are already in data/. This builds new ones from the datasets
fetched by jouleshare.workloads.download. Each workload samples --num-prompts prompts into
<output-root>/<workload>_prompts.jsonl and forms --max-groups groups of --group-size requests
in <output-root>/n<group-size>/<workload>_groups.json, the layout of data/. Groups are
stratified by prompt length, so every group spans the length range of its workload::

    python -m jouleshare.workloads.build --output-root data/custom
    python -m jouleshare.workloads.build --output-root data/custom --group-size 16 --max-groups 2
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from jouleshare.utils import write_jsonl
from jouleshare.workloads.sources import (
    load_chat_prompts,
    load_longbench_prompts,
    load_reasoning_prompts,
    make_balanced_groups,
    make_synthetic_prompts,
)


def expand(path: str) -> str:
    return os.path.expanduser(os.path.expandvars(path))


def write_workload(output_root: Path, name: str, rows: list[dict], group_size: int, max_groups: int) -> dict:
    if not rows:
        raise SystemExit(f"workload={name} produced no prompts")
    groups = make_balanced_groups(rows, group_size=group_size, max_groups=max_groups)
    if not groups:
        raise SystemExit(f"workload={name} has {len(rows)} prompts, fewer than group_size={group_size}")
    groups_dir = output_root / f"n{group_size}"
    groups_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(rows, output_root / f"{name}_prompts.jsonl")
    (groups_dir / f"{name}_groups.json").write_text(json.dumps(groups, ensure_ascii=False, indent=2))
    print(f"[OK] {name}: prompts={len(rows)} groups={len(groups)} x n={group_size}")
    return {"workload": name, "pool": len(rows), "num_groups": len(groups), "n": group_size}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build length-stratified request groups for the four workloads.")
    parser.add_argument("--output-root", required=True, help="e.g. data/custom; data/ itself holds the paper's workloads")
    parser.add_argument("--workloads", default="chat,longbench,reasoning,synthetic")
    parser.add_argument("--num-prompts", type=int, default=80)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--max-groups", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-chars", type=int, default=20)
    parser.add_argument("--max-chat-chars", type=int, default=5000)
    parser.add_argument("--max-longbench-chars", type=int, default=30000)
    parser.add_argument("--max-reasoning-chars", type=int, default=8000)
    parser.add_argument("--sharegpt-path", default="datasets/ShareGPT_V3_unfiltered_cleaned_split.json")
    parser.add_argument("--longbench-path", default="datasets/LongBench")
    parser.add_argument("--gsm8k-path", default="datasets/gsm8k")
    args = parser.parse_args()

    output_root = Path(args.output_root)
    workloads = {w.strip() for w in args.workloads.split(",") if w.strip()}
    loaders = {
        "chat": lambda: load_chat_prompts(
            expand(args.sharegpt_path), args.num_prompts, args.seed, args.min_chars, args.max_chat_chars
        ),
        "longbench": lambda: load_longbench_prompts(
            expand(args.longbench_path), args.num_prompts, args.seed, args.min_chars, args.max_longbench_chars
        ),
        "reasoning": lambda: load_reasoning_prompts(
            expand(args.gsm8k_path), args.num_prompts, args.seed, args.min_chars, args.max_reasoning_chars
        ),
        "synthetic": lambda: make_synthetic_prompts(args.num_prompts, seed=args.seed),
    }
    unknown = sorted(workloads - set(loaders))
    if unknown:
        raise SystemExit(f"Unknown workloads: {unknown}")

    manifest = [
        write_workload(output_root, name, load(), args.group_size, args.max_groups)
        for name, load in loaders.items()
        if name in workloads
    ]
    (output_root / f"n{args.group_size}" / "manifest.json").write_text(json.dumps(
        {"seed": args.seed, "num_prompts": args.num_prompts, "group_size": args.group_size,
         "max_groups": args.max_groups, "workloads": manifest}, indent=2))
    print(f"Wrote {output_root}")


if __name__ == "__main__":
    main()
