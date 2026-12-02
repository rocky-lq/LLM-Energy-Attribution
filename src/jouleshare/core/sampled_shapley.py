"""Sampled-Shapley estimates for larger groups, measured by jouleshare.measurement.sampled.

For each group, phi_hat is the mean marginal contribution of every request over the
measured permutations (Castro et al., 2009). Against phi_hat it reports the normalized L1
error of Token, standalone and JCalib attribution, with antithetic-aware bootstrap
confidence intervals. The sampling noise floor is the mean L1 between bootstrap estimates
and phi_hat, the error that sampling alone imposes even on a perfect attribution.

JCalib is applied without refitting, by default with the model of the matching regime in
models/, to measure how a calibration fitted on groups of 8 transfers to larger groups::

    python -m jouleshare.core.sampled_shapley --run-dir runs/demo_n16/static/chat

Results go to <run-dir>/sampled_stats/summary.json and REPORT.md.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from statistics import mean, median

from jouleshare.core.jcalib import attribute, load_model
from jouleshare.core.shapley import standalone_proportional, token_proportional

# JCalib model applied to each regime unless --model is given (paths relative to the repository root)
DEFAULT_MODELS = {"static": "models/jcalib_static.json", "continuous": "models/jcalib_continuous.json"}


# --------------------------------------------------------------------------- #
# Load measurements
# --------------------------------------------------------------------------- #
def load_records(run_dir: Path) -> dict[tuple, dict]:
    """Merge every sweep_records*.jsonl (slices concat, subdirs recursed), latest per unit.

    rglob, so one --run-dir can span per-group subdirectories (e.g. static/chat/{g00,g01})
    and the slice files of --schedule-slice.
    """
    latest: dict[tuple, dict] = {}
    files = sorted(run_dir.rglob("sweep_records*.jsonl"))
    if not files:
        raise SystemExit(f"No sweep_records*.jsonl under {run_dir}")
    for path in files:
        with path.open() as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                gid = str(row["group_id"])
                if row["kind"] == "singleton":
                    key = (gid, "singleton", int(row["player"]))
                else:
                    key = (gid, "prefix", int(row["perm_index"]), int(row["prefix_len"]))
                latest[key] = row
    return latest


def load_schedules(run_dir: Path) -> dict[str, dict]:
    scheds = {}
    for path in sorted(run_dir.rglob("schedule_*.json")):
        sched = json.loads(path.read_text())
        gid = str(sched["group_id"])
        if gid in scheds and scheds[gid]["request_ids"] != sched["request_ids"]:
            raise SystemExit(
                f"Duplicate group_id {gid} with different request_ids under {run_dir}; "
                "scope --run-dir to one (regime, workload) so group ids stay unique"
            )
        scheds[gid] = sched
    if not scheds:
        raise SystemExit(f"No schedule_*.json under {run_dir}")
    return scheds


# --------------------------------------------------------------------------- #
# Estimator
# --------------------------------------------------------------------------- #
def per_permutation_marginals(sched: dict, records: dict[tuple, dict]) -> tuple[list[tuple[int, list[float]]], int]:
    """Marginal-contribution vector for each COMPLETE permutation, tagged with its
    permutation index.

    A permutation is complete iff all n prefix energies are present. Returns
    (list of (perm_index, length-n marginal vector), num_incomplete). The index is
    kept so antithetic bootstrap can pair base/reversal by pi//2 even when some
    permutations are missing -- pairing by list position would misalign after a
    skipped permutation.
    """
    gid = sched["group_id"]
    n = sched["n"]
    perms = sched["permutations"]
    indexed: list[tuple[int, list[float]]] = []
    incomplete = 0
    for pi, perm in enumerate(perms):
        prefixE = [0.0] * (n + 1)
        ok = True
        for k in range(1, n + 1):
            rec = records.get((gid, "prefix", pi, k))
            if rec is None:
                ok = False
                break
            prefixE[k] = float(rec["energy_j"])
        if not ok:
            incomplete += 1
            continue
        marg = [0.0] * n
        for k in range(1, n + 1):
            marg[perm[k - 1]] = prefixE[k] - prefixE[k - 1]
        indexed.append((pi, marg))
    return indexed, incomplete


def full_energy_samples(sched: dict, records: dict[tuple, dict]) -> list[float]:
    """Every full-coalition (prefix_len==n) measurement -> E(N) repeatability."""
    gid, n = sched["group_id"], sched["n"]
    out = []
    for pi in range(len(sched["permutations"])):
        rec = records.get((gid, "prefix", pi, n))
        if rec is not None:
            out.append(float(rec["energy_j"]))
    return out


def singleton_energies(sched: dict, records: dict[tuple, dict]) -> list[float | None]:
    gid, n = sched["group_id"], sched["n"]
    out: list[float | None] = []
    for p in range(n):
        rec = records.get((gid, "singleton", p))
        out.append(float(rec["energy_j"]) if rec is not None else None)
    return out


def full_coalition_tokens(sched: dict, records: dict[tuple, dict]) -> dict[str, tuple[int, int]]:
    """Per-request (input, output) tokens from full-coalition replays (median)."""
    gid, n = sched["group_id"], sched["n"]
    acc: dict[str, list[tuple[int, int]]] = {}
    for pi in range(len(sched["permutations"])):
        rec = records.get((gid, "prefix", pi, n))
        if rec is None:
            continue
        for rid, it, ot in zip(rec["request_ids"], rec["input_tokens"], rec["output_tokens"]):
            acc.setdefault(rid, []).append((int(it), int(ot)))
    return {rid: (int(median(i for i, _ in v)), int(median(o for _, o in v))) for rid, v in acc.items()}


def vec_mean(vectors: list[list[float]]) -> list[float]:
    n = len(vectors[0])
    return [mean(v[i] for v in vectors) for i in range(n)]


def normalized_l1(a: list[float], b: list[float], denom: float) -> float:
    return sum(abs(x - y) for x, y in zip(a, b)) / max(denom, 1e-12)


def jcalib_charges(model: dict, request_ids: list[str], tokens: dict[str, tuple[int, int]],
                   full_energy: float) -> list[float]:
    """JCalib charges of a group, from the (input, output) tokens of each request."""
    requests = [{"input_tokens": tokens.get(rid, (0, 0))[0], "output_tokens": tokens.get(rid, (0, 0))[1]}
                for rid in request_ids]
    return attribute(model, requests, full_energy)


# --------------------------------------------------------------------------- #
# Bootstrap (antithetic-aware)
# --------------------------------------------------------------------------- #
def bootstrap_l1(
    indexed_marginals: list[tuple[int, list[float]]],
    baselines: dict[str, list[float]],
    full_energy: float,
    *,
    antithetic: bool,
    num_boot: int,
    seed: int,
) -> dict:
    """Resample permutations (antithetic pairs as blocks) -> distribution of phi_boot.

    For each baseline reports the L1(baseline, phi_boot) distribution (2.5/50/97.5
    pct). The 'noise_floor' is E[ L1(phi_boot, phi_hat) ] / E(N): the L1 that
    sampling noise alone imposes -- a lower bound on any measured estimator L1.
    Antithetic resampling units are base/reversal blocks keyed by pi//2 (a lone
    survivor of an incomplete pair resamples as a singleton block).
    """
    rng = random.Random(seed)
    marginals = [m for _, m in indexed_marginals]
    phi_hat = vec_mean(marginals)

    if antithetic:
        by_pair: dict[int, list[list[float]]] = {}
        for pi, marg in indexed_marginals:
            by_pair.setdefault(pi // 2, []).append(marg)
        blocks = list(by_pair.values())  # each block: base+reversal (2) or lone survivor (1)
    else:
        blocks = [[m] for m in marginals]

    def draw() -> list[list[float]]:
        chosen = [blocks[rng.randrange(len(blocks))] for _ in range(len(blocks))]
        return [m for blk in chosen for m in blk]

    l1_samples: dict[str, list[float]] = {name: [] for name in baselines}
    floor_samples: list[float] = []
    for _ in range(num_boot):
        phi_boot = vec_mean(draw())
        floor_samples.append(normalized_l1(phi_boot, phi_hat, full_energy))
        for name, base in baselines.items():
            l1_samples[name].append(normalized_l1(base, phi_boot, full_energy))

    def pct(xs: list[float], q: float) -> float:
        s = sorted(xs)
        idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
        return s[idx]

    out = {"noise_floor": mean(floor_samples),
           "noise_floor_p95": pct(floor_samples, 0.95)}
    for name, xs in l1_samples.items():
        out[name] = {"median": median(xs), "lo": pct(xs, 0.025), "hi": pct(xs, 0.975)}
    return out


# --------------------------------------------------------------------------- #
def analyze_group(sched: dict, records: dict, jcalib_model: dict, args) -> dict | None:
    gid, n = sched["group_id"], sched["n"]
    request_ids = sched["request_ids"]
    indexed, incomplete = per_permutation_marginals(sched, records)
    if len(indexed) < args.min_permutations:
        print(f"[skip] {gid}: only {len(indexed)} complete permutations "
              f"(< --min-permutations {args.min_permutations})")
        return None

    marginals = [m for _, m in indexed]
    phi_hat = vec_mean(marginals)
    fullE = full_energy_samples(sched, records)
    E_N = mean(fullE) if fullE else sum(phi_hat)
    sum_phi = sum(phi_hat)
    eff_rel_err = abs(sum_phi - E_N) / max(E_N, 1e-12)

    singles = singleton_energies(sched, records)
    have_all_singletons = all(s is not None and s > 0 for s in singles)
    tokens = full_coalition_tokens(sched, records)
    totals = [sum(tokens.get(rid, (0, 0))) for rid in request_ids]

    baselines = {"token": token_proportional(E_N, totals)}
    if have_all_singletons:
        baselines["standalone"] = standalone_proportional(E_N, [float(s) for s in singles])
    baselines["jcalib"] = jcalib_charges(jcalib_model, request_ids, tokens, E_N)

    l1 = {name: normalized_l1(base, phi_hat, E_N) for name, base in baselines.items()}
    boot = bootstrap_l1(indexed, baselines, E_N, antithetic=sched.get("antithetic", False),
                        num_boot=args.num_boot, seed=args.seed)

    fullE_cv = (100.0 * (sample_std(fullE) / mean(fullE)) if len(fullE) > 1 and mean(fullE) > 0 else 0.0)
    return {
        "group_id": gid, "n": n, "regime": sched.get("regime"),
        "num_permutations_complete": len(marginals),
        "num_permutations_incomplete": incomplete,
        "antithetic": sched.get("antithetic", False),
        "E_N_j": E_N, "E_N_num_full_samples": len(fullE), "E_N_cv_pct": fullE_cv,
        "sum_phi_hat_j": sum_phi, "efficiency_relative_error": eff_rel_err,
        "have_all_singletons": have_all_singletons,
        "token_l1": l1["token"],
        "standalone_l1": l1.get("standalone"),
        "jcalib_l1": l1["jcalib"],
        "noise_floor": boot["noise_floor"],
        "noise_floor_p95": boot["noise_floor_p95"],
        "token_l1_ci": boot["token"],
        "standalone_l1_ci": boot.get("standalone"),
        "jcalib_l1_ci": boot["jcalib"],
        "phi_hat_j": phi_hat,
    }


def sample_std(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    mu = mean(xs)
    return math.sqrt(sum((x - mu) ** 2 for x in xs) / (len(xs) - 1))


def aggregate(groups: list[dict]) -> dict:
    def avg(key):
        vals = [g[key] for g in groups if g.get(key) is not None]
        return mean(vals) if vals else None
    return {
        "num_groups": len(groups),
        "mean_token_l1": avg("token_l1"),
        "mean_standalone_l1": avg("standalone_l1"),
        "mean_jcalib_l1": avg("jcalib_l1"),
        "mean_noise_floor": avg("noise_floor"),
        "mean_efficiency_relative_error": avg("efficiency_relative_error"),
        "mean_E_N_cv_pct": avg("E_N_cv_pct"),
    }


def render_markdown(run_dir: Path, per_group: list[dict], agg: dict, model_path: str) -> str:
    lines = [
        f"# Sampled Shapley -- {run_dir.name}",
        "",
        f"JCalib: {model_path}, applied without refitting.",
        "",
        "| group | regime | m (complete/incomplete) | E(N) J | E(N) cv% | eff. err | "
        "Token L1 | Standalone L1 | JCalib L1 [95% CI] | noise floor |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for g in per_group:
        standalone = f"{g['standalone_l1']:.3f}" if g["standalone_l1"] is not None else "-"
        jcell = f"{g['jcalib_l1']:.3f} [{g['jcalib_l1_ci']['lo']:.3f}, {g['jcalib_l1_ci']['hi']:.3f}]"
        lines.append(
            f"| {g['group_id']} | {g['regime']} | "
            f"{g['num_permutations_complete']}/{g['num_permutations_incomplete']} | "
            f"{g['E_N_j']:.0f} | {g['E_N_cv_pct']:.1f} | {g['efficiency_relative_error']:.2e} | "
            f"{g['token_l1']:.3f} | {standalone} | {jcell} | "
            f"{g['noise_floor']:.3f} |"
        )
    lines += [
        "",
        "## Aggregate",
        f"- Token L1: **{fmt(agg['mean_token_l1'])}**",
        f"- Standalone L1: **{fmt(agg['mean_standalone_l1'])}**",
        f"- JCalib L1: **{fmt(agg['mean_jcalib_l1'])}**",
        f"- Sampling noise floor: {fmt(agg['mean_noise_floor'])}",
        f"- Mean efficiency relative error: {fmt(agg['mean_efficiency_relative_error'], sci=True)}",
        f"- Mean E(N) repeatability CV: {fmt(agg['mean_E_N_cv_pct'])}%",
    ]
    return "\n".join(lines) + "\n"


def fmt(x, sci=False):
    if x is None:
        return "-"
    return f"{x:.2e}" if sci else f"{x:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Sampled-Shapley estimates and attribution errors of a sampled run.")
    ap.add_argument("--run-dir", required=True, help="output directory of jouleshare.measurement.sampled")
    ap.add_argument("--model", help="JCalib model.json; default: the model in models/ of the run's regime")
    ap.add_argument("--num-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20260605, help="bootstrap seed")
    ap.add_argument("--min-permutations", type=int, default=1,
                    help="skip a group with fewer complete permutations than this")
    ap.add_argument("--output-dir", help="default: <run-dir>/sampled_stats")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    records = load_records(run_dir)
    schedules = load_schedules(run_dir)
    regimes = {"continuous" if s.get("regime") in ("cb", "continuous") else "static" for s in schedules.values()}
    if not args.model and len(regimes) > 1:
        raise SystemExit(f"{run_dir} mixes regimes {sorted(regimes)}; pass --model or scope --run-dir to one regime")
    model_path = args.model or DEFAULT_MODELS[regimes.pop()]
    if not Path(model_path).exists():
        raise SystemExit(f"{model_path} not found. Run from the repository root or pass --model.")
    jcalib_model = load_model(model_path)

    per_group = []
    for gid in sorted(schedules):
        res = analyze_group(schedules[gid], records, jcalib_model, args)
        if res is not None:
            per_group.append(res)
    if not per_group:
        raise SystemExit("No analyzable groups")

    agg = aggregate(per_group)
    out_dir = Path(args.output_dir) if args.output_dir else run_dir / "sampled_stats"
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {"run_dir": run_dir.name, "jcalib_model": model_path, "aggregate": agg, "groups": per_group}
    (out_dir / "summary.json").write_text(json.dumps(result, indent=2))
    md = render_markdown(run_dir, per_group, agg, model_path)
    (out_dir / "REPORT.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
