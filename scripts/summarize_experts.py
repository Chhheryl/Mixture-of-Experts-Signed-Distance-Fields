"""Summarize the routers x expert-bank results against the global MLP.

Reads every result CSV under an experts directory (per-mesh files like
a3_<slug>.csv and per-seed files like a1_<slug>_seed0.csv), plus the global MLP
and A0 anchor-kernel rows from a reference CSV, and writes one summary row per
(experts, router): mean and std of MAE over all runs, mean surface metrics,
mean parameter count, run count, and how many meshes beat the global MLP.

Usage:
    python scripts/summarize_experts.py \
        --experts-dir results/thingi10k_subset/experts_10k \
        --reference results/thingi10k_subset/final_10k.csv \
        --output results/thingi10k_subset/experts_10k/summary.csv
"""

from __future__ import annotations

import argparse
import csv
import re
import statistics
from collections import defaultdict
from pathlib import Path

RESULT_FILE = re.compile(r"^(a\d|tangent|base)_.+?(_seed\d+)?\.csv$")
SKIP_SUFFIXES = ("_curves.csv", "_linear.csv", "summary.csv")
METRICS = ("shape_chamfer_l1", "shape_hausdorff", "shape_iou")


def read_rows(experts_dir: Path, reference: Path | None) -> list[dict]:
    rows: list[dict] = []
    for path in sorted(experts_dir.glob("*.csv")):
        if path.name.endswith(SKIP_SUFFIXES) or not RESULT_FILE.match(path.name):
            continue
        with path.open() as handle:
            rows.extend(csv.DictReader(handle))
    if reference is not None:
        with reference.open() as handle:
            for row in csv.DictReader(handle):
                if row["method"] == "global_mlp":
                    rows.append({**row, "experts": "-"})
                elif row["method"] == "anchor_kernel":
                    rows.append({**row, "experts": "a0"})
    for row in rows:
        if row["method"] == "global_mlp":
            row["experts"] = "-"
        elif not row.get("experts") or row["experts"] == "tangent":
            row["experts"] = "a0"
    return rows


def dedupe(rows: list[dict]) -> list[dict]:
    seen: dict[tuple, dict] = {}
    for row in rows:
        seen[(row["experts"], row["method"], row["dataset"], row["seed"])] = row
    return list(seen.values())


def mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else float("nan")


def summarize(rows: list[dict]) -> list[dict]:
    mlp_by_mesh: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row["method"] == "global_mlp":
            mlp_by_mesh[row["dataset"]].append(float(row["mae"]))
    mlp_mesh_mean = {mesh: mean(v) for mesh, v in mlp_by_mesh.items()}

    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        groups[(row["experts"], row["method"])].append(row)

    summary = []
    for (experts, method), group in groups.items():
        maes = [float(r["mae"]) for r in group]
        by_mesh: dict[str, list[float]] = defaultdict(list)
        for r in group:
            by_mesh[r["dataset"]].append(float(r["mae"]))
        ratios = [mean(v) / mlp_mesh_mean[m] for m, v in by_mesh.items() if m in mlp_mesh_mean]
        out = {
            "experts": experts,
            "method": method,
            "runs": len(group),
            "meshes": len(by_mesh),
            "parameter_count": round(mean([float(r["parameter_count"]) for r in group])),
            "mae_mean": mean(maes),
            "mae_std": statistics.stdev(maes) if len(maes) > 1 else 0.0,
            "meshes_beating_mlp": sum(ratio < 1 for ratio in ratios),
            "ratio_to_mlp_min": min(ratios) if ratios else float("nan"),
            "ratio_to_mlp_max": max(ratios) if ratios else float("nan"),
            "training_seconds_mean": mean([float(r["training_seconds"]) for r in group]),
        }
        for metric in METRICS:
            values = [float(r[metric]) for r in group if r.get(metric) not in (None, "", "nan")]
            out[f"{metric}_mean"] = mean(values)
        summary.append(out)
    summary.sort(key=lambda r: r["mae_mean"])
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experts-dir", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    summary = summarize(dedupe(read_rows(args.experts_dir, args.reference)))
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    for row in summary:
        print(
            f"{row['experts']:>3} {row['method']:<20} n={row['runs']:>2} "
            f"params={row['parameter_count']:>6} MAE={row['mae_mean']:.4f}±{row['mae_std']:.4f} "
            f"CD={row['shape_chamfer_l1_mean']:.4f} H={row['shape_hausdorff_mean']:.3f} "
            f"IoU={row['shape_iou_mean']:.3f} beats={row['meshes_beating_mlp']}/{row['meshes']} "
            f"ratio={row['ratio_to_mlp_min']:.2f}-{row['ratio_to_mlp_max']:.2f} "
            f"t={row['training_seconds_mean']:.0f}s"
        )


if __name__ == "__main__":
    main()
