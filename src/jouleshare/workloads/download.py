"""Download the public datasets the workloads are built from: ShareGPT, LongBench and GSM8K."""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path


GSM8K_URLS = {
    "train": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl",
    "test": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl",
}
LONGBENCH_ZIP_URL = "https://huggingface.co/datasets/THUDM/LongBench/resolve/main/data.zip"
SHAREGPT_URL = os.environ.get(
    "SHAREGPT_URL",
    f"{os.environ.get('HF_ENDPOINT', 'https://huggingface.co').rstrip('/')}"
    "/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json",
)


def download(url: str, output: Path, force: bool = False) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and output.stat().st_size > 0 and not force:
        print(f"[SKIP] {output} exists")
        return
    part = output.with_name(output.name + ".part")
    for attempt in range(1, 4):
        try:
            print(f"[GET] {url}" if attempt == 1 else f"[GET] {url} (retry {attempt}/3)")
            req = urllib.request.Request(url, headers={"User-Agent": "jouleshare-dataset-downloader/0.1"})
            with urllib.request.urlopen(req, timeout=120) as resp, part.open("wb") as f:
                shutil.copyfileobj(resp, f)
            part.replace(output)
            break
        except Exception as exc:
            if part.exists():
                part.unlink()
            if attempt == 3:
                raise
            print(f"[WARN] download failed: {exc}", file=sys.stderr)
    print(f"[OK] {output} ({output.stat().st_size / 1024 / 1024:.1f} MiB)")


def ensure_safe_member(root: Path, member_name: str) -> Path:
    target = (root / member_name).resolve()
    root_resolved = root.resolve()
    if root_resolved != target and root_resolved not in target.parents:
        raise ValueError(f"Unsafe archive path: {member_name}")
    return target


def extract_zip(zip_path: Path, output_dir: Path, force: bool = False) -> None:
    if output_dir.exists() and any(output_dir.iterdir()) and not force:
        print(f"[SKIP] {output_dir} already extracted")
        return
    if output_dir.exists() and force:
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            ensure_safe_member(output_dir, member.filename)
        zf.extractall(output_dir)
    print(f"[OK] extracted {zip_path} -> {output_dir}")


def download_gsm8k(datasets_root: Path, force: bool) -> None:
    target = datasets_root / "gsm8k"
    target.mkdir(parents=True, exist_ok=True)
    for split, url in GSM8K_URLS.items():
        download(url, target / f"{split}.jsonl", force=force)


def download_longbench(datasets_root: Path, force: bool) -> None:
    archive = datasets_root / "_archives" / "LongBench_data.zip"
    download(LONGBENCH_ZIP_URL, archive, force=force)
    extract_zip(archive, datasets_root / "LongBench", force=force)


def download_sharegpt(datasets_root: Path, force: bool) -> None:
    """ShareGPT V3 cleaned split; the chat workload uses the first user turn of each conversation."""
    download(SHAREGPT_URL, datasets_root / "ShareGPT_V3_unfiltered_cleaned_split.json", force=force)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download ShareGPT, LongBench and GSM8K.")
    parser.add_argument("--datasets-root", default="datasets")
    parser.add_argument(
        "--benchmarks",
        default="sharegpt,longbench,gsm8k",
        help="Comma-separated: sharegpt,longbench,gsm8k",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    benchmarks = {b.strip().lower() for b in args.benchmarks.split(",") if b.strip()}
    unknown = sorted(benchmarks - {"sharegpt", "gsm8k", "longbench"})
    if unknown:
        raise SystemExit(f"Unknown benchmark names: {unknown}")
    datasets_root = Path(os.path.expanduser(os.path.expandvars(args.datasets_root))).resolve()
    datasets_root.mkdir(parents=True, exist_ok=True)

    if "sharegpt" in benchmarks:
        download_sharegpt(datasets_root, args.force)
    if "gsm8k" in benchmarks:
        download_gsm8k(datasets_root, args.force)
    if "longbench" in benchmarks:
        download_longbench(datasets_root, args.force)

    print("[DONE] dataset download step finished")


if __name__ == "__main__":
    main()
