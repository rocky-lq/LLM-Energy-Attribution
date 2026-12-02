"""JCalib: a ridge model that predicts each request's Shapley energy share from token counts.

Offline, it is fitted on measured Shapley shares. Run on one or more attributed run
directories, it reports leave-one-group-out errors against the Token and standalone rules
and saves the model fitted on all groups::

    python -m jouleshare.core.jcalib --run-dir runs/demo/qwen25_7b_chat

At serving time, ``attribute()`` splits the measured energy of a batch or accounting
window over its requests from their prompt and output token counts.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from statistics import mean


FEATURE_NAMES = [
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "log_input_tokens",
    "log_output_tokens",
    "log_total_tokens",
    "input_token_share",
    "output_token_share",
    "total_token_share",
    "input_over_group_mean",
    "output_over_group_mean",
    "total_over_group_mean",
]


def read_csv(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_summary(run_dir: Path) -> dict:
    summary_path = run_dir / "summary.json"
    if not summary_path.exists():
        raise SystemExit(f"Missing summary.json: {summary_path}")
    return json.loads(summary_path.read_text())


def load_group_rows(run_dir: Path, summary: dict) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {}
    for group in summary.get("groups", []):
        group_id = str(group["group_id"])
        path = run_dir / "attribution" / f"{group_id}.csv"
        if not path.exists():
            raise SystemExit(f"Missing attribution CSV for {group_id}: {path}")
        rows = read_csv(path)
        if not rows:
            raise SystemExit(f"Empty attribution CSV for {group_id}: {path}")
        groups[group_id] = rows
    if not groups:
        raise SystemExit("No complete groups found in summary.json")
    return groups


def fnum(row: dict, key: str) -> float:
    value = row.get(key, 0.0)
    if value in ("", None):
        return 0.0
    return float(value)


def group_full_energy(rows: list[dict]) -> float:
    value = sum(fnum(row, "shapley_j") for row in rows)
    if value <= 0.0:
        raise ValueError("group has non-positive Shapley total energy")
    return value


def feature_vector(row: dict, rows: list[dict]) -> list[float]:
    input_tokens = fnum(row, "input_tokens")
    output_tokens = fnum(row, "output_tokens")
    total_tokens = fnum(row, "total_tokens")
    group_size = float(len(rows))

    input_sum = sum(fnum(r, "input_tokens") for r in rows)
    output_sum = sum(fnum(r, "output_tokens") for r in rows)
    total_sum = sum(fnum(r, "total_tokens") for r in rows)
    input_mean = input_sum / max(group_size, 1.0)
    output_mean = output_sum / max(group_size, 1.0)
    total_mean = total_sum / max(group_size, 1.0)

    return [
        input_tokens,
        output_tokens,
        total_tokens,
        math.log1p(input_tokens),
        math.log1p(output_tokens),
        math.log1p(total_tokens),
        input_tokens / max(input_sum, 1.0),
        output_tokens / max(output_sum, 1.0),
        total_tokens / max(total_sum, 1.0),
        input_tokens / max(input_mean, 1.0),
        output_tokens / max(output_mean, 1.0),
        total_tokens / max(total_mean, 1.0),
    ]


def make_examples(groups: dict[str, list[dict]]) -> tuple[list[dict], list[str]]:
    examples = []
    for group_id, rows in groups.items():
        full_energy = group_full_energy(rows)
        for row in rows:
            examples.append(
                {
                    "group_id": group_id,
                    "request_id": row["request_id"],
                    "features": feature_vector(row, rows),
                    "target_share": fnum(row, "shapley_j") / full_energy,
                    "full_energy_j": full_energy,
                    "row": row,
                }
            )
    return examples, list(FEATURE_NAMES)


def standardize_train(features: list[list[float]]) -> tuple[list[float], list[float]]:
    width = len(features[0])
    means = [mean(row[i] for row in features) for i in range(width)]
    stds = []
    for i in range(width):
        var = mean((row[i] - means[i]) ** 2 for row in features)
        std = math.sqrt(var)
        stds.append(std if std > 1e-12 else 1.0)
    return means, stds


def standardize(row: list[float], means: list[float], stds: list[float]) -> list[float]:
    return [(value - means[i]) / stds[i] for i, value in enumerate(row)]


def solve_linear_system(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    n = len(rhs)
    aug = [list(matrix[i]) + [rhs[i]] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            raise ValueError("singular normal equation matrix")
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
        denom = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= denom
        for row in range(n):
            if row == col:
                continue
            factor = aug[row][col]
            if abs(factor) < 1e-15:
                continue
            for j in range(col, n + 1):
                aug[row][j] -= factor * aug[col][j]
    return [aug[i][n] for i in range(n)]


def fit_ridge(
    examples: list[dict],
    ridge_lambda: float,
) -> dict:
    raw_features = [ex["features"] for ex in examples]
    means, stds = standardize_train(raw_features)
    x_rows = [[1.0] + standardize(ex["features"], means, stds) for ex in examples]
    y = [float(ex["target_share"]) for ex in examples]
    width = len(x_rows[0])
    xtx = [[0.0 for _ in range(width)] for _ in range(width)]
    xty = [0.0 for _ in range(width)]
    for x, target in zip(x_rows, y):
        for i in range(width):
            xty[i] += x[i] * target
            for j in range(width):
                xtx[i][j] += x[i] * x[j]
    for i in range(1, width):
        xtx[i][i] += ridge_lambda
    beta = solve_linear_system(xtx, xty)
    return {"beta": beta, "means": means, "stds": stds}


def predict_score(model: dict, features: list[float]) -> float:
    x = [1.0] + standardize(features, model["means"], model["stds"])
    return sum(b * value for b, value in zip(model["beta"], x))


def normalize_group_predictions(
    scores: list[float],
    full_energy_j: float,
    min_score: float,
) -> list[float]:
    clipped = [max(score, min_score) for score in scores]
    total = sum(clipped)
    if total <= 0.0:
        return [full_energy_j / len(scores) for _ in scores]
    return [full_energy_j * score / total for score in clipped]


def group_baseline_metrics(rows: list[dict], pred_key: str, full_energy_j: float) -> tuple[float, float]:
    errors = [abs(fnum(row, pred_key) - fnum(row, "shapley_j")) for row in rows]
    return sum(errors) / max(full_energy_j, 1e-12), max(errors) / max(full_energy_j, 1e-12)


def make_folds(group_ids: list[str]) -> list[tuple[str, list[str], list[str]]]:
    """Leave-one-group-out folds. A single group can only be fitted and scored in-sample."""
    if len(group_ids) == 1:
        return [("fit_all", group_ids, group_ids)]
    return [
        (f"holdout_{gid}", [other for other in group_ids if other != gid], [gid])
        for gid in group_ids
    ]


def evaluate(
    groups: dict[str, list[dict]],
    ridge_lambda: float,
    min_score: float,
) -> tuple[dict, list[dict]]:
    examples, feature_names = make_examples(groups)
    by_group_examples: dict[str, list[dict]] = {}
    for ex in examples:
        by_group_examples.setdefault(ex["group_id"], []).append(ex)

    group_ids = sorted(groups)
    folds = make_folds(group_ids)
    prediction_rows = []
    group_metrics = []
    fit_times = []
    predict_times = []

    for fold_name, train_group_ids, test_group_ids in folds:
        train_examples = [
            ex for gid in train_group_ids for ex in by_group_examples.get(gid, [])
        ]
        if not train_examples:
            continue
        fit_start = time.perf_counter()
        model = fit_ridge(train_examples, ridge_lambda)
        fit_times.append(time.perf_counter() - fit_start)

        for group_id in test_group_ids:
            test_examples = by_group_examples[group_id]
            rows = groups[group_id]
            full_energy = group_full_energy(rows)
            predict_start = time.perf_counter()
            scores = [predict_score(model, ex["features"]) for ex in test_examples]
            preds = normalize_group_predictions(scores, full_energy, min_score)
            predict_times.append(time.perf_counter() - predict_start)

            jcalib_errors = []
            token_errors = []
            standalone_errors = []
            for ex, pred in zip(test_examples, preds):
                row = ex["row"]
                shapley = fnum(row, "shapley_j")
                token = fnum(row, "token_prop_j")
                standalone = fnum(row, "standalone_prop_j")
                jcalib_error = abs(pred - shapley)
                token_error = abs(token - shapley)
                standalone_error = abs(standalone - shapley)
                jcalib_errors.append(jcalib_error)
                token_errors.append(token_error)
                standalone_errors.append(standalone_error)
                prediction_rows.append(
                    {
                        "fold": fold_name,
                        "train_groups": ",".join(train_group_ids),
                        "group_id": group_id,
                        "request_id": row["request_id"],
                        "input_tokens": row["input_tokens"],
                        "output_tokens": row["output_tokens"],
                        "total_tokens": row["total_tokens"],
                        "shapley_j": shapley,
                        "jcalib_j": pred,
                        "token_prop_j": token,
                        "standalone_prop_j": standalone,
                        "jcalib_abs_error_j": jcalib_error,
                        "token_abs_error_j": token_error,
                        "standalone_abs_error_j": standalone_error,
                    }
                )
            token_l1, token_max = group_baseline_metrics(rows, "token_prop_j", full_energy)
            standalone_l1, standalone_max = group_baseline_metrics(rows, "standalone_prop_j", full_energy)
            jcalib_sum = sum(preds)
            group_metrics.append(
                {
                    "fold": fold_name,
                    "group_id": group_id,
                    "full_energy_j": full_energy,
                    "jcalib_l1": sum(jcalib_errors) / max(full_energy, 1e-12),
                    "jcalib_max_relative_error": max(jcalib_errors) / max(full_energy, 1e-12),
                    "jcalib_efficiency_relative_error": abs(jcalib_sum - full_energy) / max(full_energy, 1e-12),
                    "token_l1": token_l1,
                    "token_max_relative_error": token_max,
                    "standalone_l1": standalone_l1,
                    "standalone_max_relative_error": standalone_max,
                }
            )

    if not group_metrics:
        raise SystemExit("No evaluable folds were produced")

    num_predictions = len(prediction_rows)
    mean_jcalib_l1 = mean(g["jcalib_l1"] for g in group_metrics)
    mean_token_l1 = mean(g["token_l1"] for g in group_metrics)
    mean_standalone_l1 = mean(g["standalone_l1"] for g in group_metrics)
    summary = {
        "fold_mode": "fit_all" if len(group_ids) == 1 else "leave_one_group_out",
        "ridge_lambda": ridge_lambda,
        "feature_names": feature_names,
        "num_groups": len(group_ids),
        "num_predictions": num_predictions,
        "num_folds": len(folds),
        "mean_jcalib_l1": mean_jcalib_l1,
        "mean_token_l1": mean_token_l1,
        "mean_standalone_l1": mean_standalone_l1,
        "jcalib_vs_token_l1_improvement": (mean_token_l1 - mean_jcalib_l1) / max(mean_token_l1, 1e-12),
        "jcalib_vs_standalone_l1_improvement": (
            mean_standalone_l1 - mean_jcalib_l1
        ) / max(mean_standalone_l1, 1e-12),
        "max_jcalib_relative_error": max(g["jcalib_max_relative_error"] for g in group_metrics),
        "max_token_relative_error": max(g["token_max_relative_error"] for g in group_metrics),
        "max_standalone_relative_error": max(g["standalone_max_relative_error"] for g in group_metrics),
        "mean_jcalib_efficiency_relative_error": mean(
            g["jcalib_efficiency_relative_error"] for g in group_metrics
        ),
        "mean_fit_time_ms": 1000.0 * mean(fit_times) if fit_times else 0.0,
        "mean_predict_time_ms_per_group": 1000.0 * mean(predict_times) if predict_times else 0.0,
        "predict_time_ms_per_request": (
            1000.0 * sum(predict_times) / max(num_predictions, 1)
        ),
        "groups": group_metrics,
    }
    return summary, prediction_rows


def write_report(path: Path, runs: list[str], summary: dict) -> None:
    lines = [
        "# JCalib Report",
        "",
        f"- Runs: {', '.join(runs)}",
        f"- Fold mode: {summary['fold_mode']}",
        f"- Groups: {summary['num_groups']}",
        f"- Predictions: {summary['num_predictions']}",
        f"- Mean JCalib L1 vs Shapley: {summary['mean_jcalib_l1']:.4f}",
        f"- Mean token L1 vs Shapley: {summary['mean_token_l1']:.4f}",
        f"- Mean standalone L1 vs Shapley: {summary['mean_standalone_l1']:.4f}",
        f"- JCalib vs token L1 improvement: {summary['jcalib_vs_token_l1_improvement']:.4f}",
        f"- JCalib max per-request relative error: {summary['max_jcalib_relative_error']:.4f}",
        f"- Mean efficiency relative error: {summary['mean_jcalib_efficiency_relative_error']:.3e}",
        f"- Prediction time per request: {summary['predict_time_ms_per_request']:.6f} ms",
        "",
        "## Groups",
    ]
    for group in summary["groups"]:
        lines.append(
            f"- {group['group_id']}: jcalib_l1={group['jcalib_l1']:.4f}, "
            f"token_l1={group['token_l1']:.4f}, "
            f"standalone_l1={group['standalone_l1']:.4f}, "
            f"jcalib_max_err={group['jcalib_max_relative_error']:.4f}"
        )
    path.write_text("\n".join(lines) + "\n")


def save_model(path: Path, model: dict, ridge_lambda: float, min_score: float, num_groups: int, num_requests: int) -> None:
    path.write_text(json.dumps({
        "feature_names": FEATURE_NAMES,
        "ridge_lambda": ridge_lambda,
        "min_score": min_score,
        "num_train_groups": num_groups,
        "num_train_requests": num_requests,
        "means": model["means"],
        "stds": model["stds"],
        "beta": model["beta"],
    }, indent=2))


def load_model(path: str | Path) -> dict:
    """Load a model saved by this module (``<output-dir>/model.json``), e.g. one in ``models/``."""
    model = json.loads(Path(path).read_text())
    if model.get("feature_names") != FEATURE_NAMES:
        raise ValueError(f"{path} was fitted on different features than this version of JCalib")
    return model


def attribute(model: dict, requests: list[dict], batch_energy_j: float) -> list[float]:
    """Split the measured energy of one batch or accounting window over its requests.

    Each request is a dict with ``input_tokens`` and ``output_tokens``. The returned
    charges, in joules and in the order of ``requests``, sum to ``batch_energy_j``.
    """
    rows = [
        {
            "input_tokens": r["input_tokens"],
            "output_tokens": r["output_tokens"],
            "total_tokens": r["input_tokens"] + r["output_tokens"],
        }
        for r in requests
    ]
    scores = [predict_score(model, feature_vector(row, rows)) for row in rows]
    return normalize_group_predictions(scores, batch_energy_j, model.get("min_score", 1e-9))


def load_runs(run_dirs: list[Path]) -> dict[str, list[dict]]:
    """Attribution rows of every group, keyed by group id (prefixed by the run when pooling)."""
    groups: dict[str, list[dict]] = {}
    for run_dir in run_dirs:
        for group_id, rows in load_group_rows(run_dir, load_summary(run_dir)).items():
            groups[group_id if len(run_dirs) == 1 else f"{run_dir}:{group_id}"] = rows
    return groups


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit and evaluate JCalib on attributed run directories.")
    parser.add_argument("--run-dir", nargs="+", required=True,
                        help="run directories with attribution/ and summary.json; several are pooled")
    parser.add_argument("--output-dir", help="default: <run-dir>/jcalib for a single run")
    parser.add_argument("--ridge-lambda", type=float, default=1.0)
    parser.add_argument("--min-score", type=float, default=1e-9)
    args = parser.parse_args()

    run_dirs = [Path(d) for d in args.run_dir]
    if args.output_dir:
        output_dir = Path(args.output_dir)
    elif len(run_dirs) == 1:
        output_dir = run_dirs[0] / "jcalib"
    else:
        raise SystemExit("--output-dir is required when pooling several run directories")

    groups = load_runs(run_dirs)
    jcalib_summary, prediction_rows = evaluate(groups, ridge_lambda=args.ridge_lambda, min_score=args.min_score)
    jcalib_summary["runs"] = [d.name for d in run_dirs]
    examples, _ = make_examples(groups)
    model = fit_ridge(examples, args.ridge_lambda)

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(jcalib_summary, indent=2))
    write_csv(
        output_dir / "per_request_predictions.csv",
        prediction_rows,
        [
            "fold",
            "train_groups",
            "group_id",
            "request_id",
            "input_tokens",
            "output_tokens",
            "total_tokens",
            "shapley_j",
            "jcalib_j",
            "token_prop_j",
            "standalone_prop_j",
            "jcalib_abs_error_j",
            "token_abs_error_j",
            "standalone_abs_error_j",
        ],
    )
    write_report(output_dir / "REPORT.md", jcalib_summary["runs"], jcalib_summary)
    save_model(output_dir / "model.json", model, args.ridge_lambda, args.min_score, len(groups), len(examples))
    print(json.dumps({k: v for k, v in jcalib_summary.items() if k != "groups"}, indent=2))
    print(f"Model fitted on all {len(groups)} groups: {output_dir / 'model.json'}")


if __name__ == "__main__":
    main()
