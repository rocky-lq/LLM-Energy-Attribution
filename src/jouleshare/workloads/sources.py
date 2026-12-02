"""Prompt sources of the four workloads and the length-stratified request groups."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any, Iterable

USER_ROLES = {"human", "user", "prompter"}


def extract_prompt(example: dict[str, Any]) -> str | None:
    """First user turn of a ShareGPT conversation."""
    conversations = example.get("conversations") or example.get("conversation") or example.get("messages") or []
    if not isinstance(conversations, list):
        return None
    for msg in conversations:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("from", msg.get("role", ""))).lower()
        value = msg.get("value", msg.get("content", ""))
        if role in USER_ROLES and isinstance(value, str) and value.strip():
            return value.strip()
    return None


def read_json_or_jsonl(path: str | Path) -> list[Any]:
    p = Path(path)
    if p.is_dir():
        rows: list[Any] = []
        for child in sorted(p.rglob("*.jsonl")) + sorted(p.rglob("*.json")):
            rows.extend(read_json_or_jsonl(child))
        return rows
    if p.suffix == ".jsonl":
        rows = []
        invalid_lines = 0
        with p.open() as f:
            for line_no, line in enumerate(f, start=1):
                if line.strip():
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError as exc:
                        invalid_lines += 1
                        if invalid_lines <= 5:
                            preview = line.strip()[:160]
                            print(
                                f"WARN: skipping malformed JSONL record in {p}:{line_no}: "
                                f"{exc.msg}. prefix={preview!r}",
                                file=sys.stderr,
                            )
        if invalid_lines > 5:
            print(
                f"WARN: skipped {invalid_lines} malformed JSONL records in {p}; "
                "showed first 5 only.",
                file=sys.stderr,
            )
        return rows
    data = json.loads(p.read_text())
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("data", "train", "validation", "test", "examples"):
            value = data.get(key)
            if isinstance(value, list):
                return value
        return [data]
    return []


def normalize_prompt_rows(
    rows: Iterable[dict[str, Any]],
    workload: str,
    source: str,
    prefix: str,
    min_chars: int,
    max_chars: int,
) -> list[dict[str, Any]]:
    prompts = []
    for idx, row in enumerate(rows):
        prompt = row.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            continue
        prompt = prompt.strip()
        if len(prompt) < min_chars or len(prompt) > max_chars:
            continue
        prompts.append(
            {
                "id": f"{prefix}_{idx:06d}",
                "prompt": prompt,
                "chars": len(prompt),
                "workload": workload,
                "source": source,
                "category": row.get("category", ""),
            }
        )
    return prompts


def require_source(path: str | Path) -> Path:
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"{p} not found. Download it with python -m jouleshare.workloads.download.")
    return p


def load_chat_prompts(
    path: str | Path,
    num_prompts: int,
    seed: int,
    min_chars: int,
    max_chars: int,
) -> list[dict[str, Any]]:
    """First user turn of each ShareGPT conversation."""
    p = require_source(path)
    raw = []
    for row in read_json_or_jsonl(p):
        if not isinstance(row, dict):
            continue
        prompt = extract_prompt(row)
        if prompt is not None:
            raw.append({"prompt": prompt, "category": "chat"})
    prompts = normalize_prompt_rows(raw, "chat", p.name, "chat", min_chars, max_chars)
    rng = random.Random(seed)
    rng.shuffle(prompts)
    return relabel(prompts[:num_prompts], "chat")


def load_longbench_prompts(
    path: str | Path,
    num_prompts: int,
    seed: int,
    min_chars: int,
    max_chars: int,
) -> list[dict[str, Any]]:
    p = require_source(path)
    raw = []
    for row in read_json_or_jsonl(p):
        if not isinstance(row, dict):
            continue
        prompt = row.get("input")
        if not isinstance(prompt, str) or not prompt.strip():
            context = row.get("context") or row.get("document") or row.get("passage")
            question = row.get("question") or row.get("query")
            parts = []
            if isinstance(context, str) and context.strip():
                parts.append(f"Context:\n{context.strip()}")
            if isinstance(question, str) and question.strip():
                parts.append(f"Question:\n{question.strip()}")
            if parts:
                prompt = "\n\n".join(parts) + "\n\nAnswer:"
        if isinstance(prompt, str):
            raw.append({"prompt": prompt, "category": row.get("dataset", row.get("task", "longbench"))})
    prompts = normalize_prompt_rows(raw, "longbench", p.name, "longbench", min_chars, max_chars)
    rng = random.Random(seed)
    rng.shuffle(prompts)
    return relabel(prompts[:num_prompts], "longbench")


def load_reasoning_prompts(
    path: str | Path,
    num_prompts: int,
    seed: int,
    min_chars: int,
    max_chars: int,
) -> list[dict[str, Any]]:
    """GSM8K questions with a step-by-step instruction."""
    p = require_source(path)
    raw = []
    for row in read_json_or_jsonl(p):
        if not isinstance(row, dict):
            continue
        question = row.get("question")
        if not isinstance(question, str) or not question.strip():
            continue
        prompt = (
            "Solve the following problem step by step. "
            "Give the final answer clearly at the end.\n\n"
            f"{question.strip()}"
        )
        raw.append({"prompt": prompt, "category": "gsm8k"})
    prompts = normalize_prompt_rows(raw, "reasoning", p.name, "reasoning", min_chars, max_chars)
    rng = random.Random(seed)
    rng.shuffle(prompts)
    return relabel(prompts[:num_prompts], "reasoning")


def make_synthetic_prompts(num_prompts: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    prompt_lengths = [
        ("short_prompt", 40),
        ("medium_prompt", 220),
        ("long_prompt", 900),
    ]
    output_lengths = [
        ("short_output", "Answer in exactly one concise sentence."),
        ("medium_output", "Answer in exactly five numbered bullets."),
        ("long_output", "Write a detailed answer with twelve numbered steps and a short conclusion."),
    ]
    rows = []
    idx = 0
    while len(rows) < num_prompts:
        p_label, words = prompt_lengths[idx % len(prompt_lengths)]
        o_label, instruction = output_lengths[(idx // len(prompt_lengths)) % len(output_lengths)]
        filler = " ".join(f"fact{rng.randint(0, 9999)}" for _ in range(words))
        prompt = (
            f"{instruction}\n\n"
            f"Use the following synthetic context to answer a planning question.\n"
            f"Context: {filler}\n\n"
            f"Question: What are the key operational implications?"
        )
        rows.append(
            {
                "id": f"synthetic_{idx:06d}",
                "prompt": prompt,
                "chars": len(prompt),
                "workload": "synthetic",
                "source": "synthetic",
                "category": f"{p_label}_{o_label}",
            }
        )
        idx += 1
    rng.shuffle(rows)
    return relabel(rows[:num_prompts], "synthetic")


def relabel(rows: list[dict[str, Any]], prefix: str) -> list[dict[str, Any]]:
    relabeled = []
    for idx, row in enumerate(rows):
        copy = dict(row)
        copy["id"] = f"{prefix}_{idx:06d}"
        copy["chars"] = len(copy["prompt"])
        relabeled.append(copy)
    return relabeled


def make_balanced_groups(rows: list[dict[str, Any]], group_size: int, max_groups: int | None) -> list[dict]:
    """Sort prompts by length into ``group_size`` bins and take one prompt per bin for each group."""
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    usable_groups = len(rows) // group_size
    if max_groups is not None:
        usable_groups = min(usable_groups, max_groups)
    if usable_groups <= 0:
        return []

    sorted_rows = sorted(rows, key=lambda r: int(r.get("chars", len(r.get("prompt", "")))))
    bins = [[] for _ in range(group_size)]
    for idx, row in enumerate(sorted_rows):
        bins[idx * group_size // max(len(sorted_rows), 1)].append(row)
    for idx, bin_rows in enumerate(bins):
        if not bin_rows:
            bins[idx] = sorted_rows[idx::group_size]

    groups = []
    for gidx in range(usable_groups):
        selected = []
        for bidx in range(group_size):
            bucket = bins[bidx]
            selected.append(bucket[gidx % len(bucket)])
        groups.append(
            {
                "group_id": f"g{gidx:02d}",
                "request_ids": [row["id"] for row in selected],
            }
        )
    return groups
