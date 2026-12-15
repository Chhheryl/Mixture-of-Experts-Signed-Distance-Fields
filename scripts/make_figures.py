"""Make the report figures from committed results.

Figure 1: Thingi10K MAE by router and expert bank (experts_10k/summary.csv).
Figure 2: Thingi10K validation MAE during training (final_10k and experts_10k curves).
Figure 3: reconstructed ShapeNet airplane (results/shapenet_subset/figure/meshes).
Figure 4: query latency vs K (results/timing/latency_idle.csv).

Usage: python scripts/make_figures.py [--output docs/figures]
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Categorical slots 1-3 (blue, orange, aqua), validated all-pairs for CVD on white.
SERIES = ["#257de0", "#f47230", "#00b894"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
REFERENCE = "#8c8c8c"

plt.rcParams.update({
    "font.size": 9,
    "axes.edgecolor": TEXT_2,
    "axes.labelcolor": TEXT,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def read_csv(path: Path) -> list[dict]:
    with path.open() as handle:
        return list(csv.DictReader(handle))


def latency_vs_k(timing: Path, output: Path) -> None:
    rows = read_csv(timing)
    series = [
        ("Dense learned softmax", lambda r: r["method"] == "learned"),
        ("KD-tree learned, m = 16", lambda r: r["method"] == "kdtree_learned"),
        ("Anchor-kernel cache, R = 256",
         lambda r: r["method"] == "anchor_kernel_linear_cache" and r["R"] == "256"),
    ]
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for (label, keep), color in zip(series, SERIES):
        points = sorted((int(r["K"]), float(r["latency_median_ms"])) for r in rows if keep(r))
        ks, ms = zip(*points)
        ax.plot(ks, ms, color=color, linewidth=2, marker="o", markersize=4.5,
                markeredgecolor="white", markeredgewidth=1)
        ax.annotate(label, (ks[-1], ms[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", color=TEXT, fontsize=8.5)
    mlp = next(float(r["latency_median_ms"]) for r in rows if r["method"] == "global_mlp")
    ax.axhline(mlp, color=REFERENCE, linewidth=1, linestyle=(0, (4, 3)))
    ax.annotate(f"Global MLP ({mlp:.1f} ms)", (32768, mlp), xytext=(0, -11),
                textcoords="offset points", ha="right", color=TEXT_2, fontsize=8)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlim(12, 32768 * 1.3)
    ax.set_xticks([16, 64, 256, 1024, 4096, 32768])
    ax.set_xticklabels(["16", "64", "256", "1,024", "4,096", "32,768"])
    ax.set_yticks([0.3, 1, 3, 10, 30, 100, 300])
    ax.set_yticklabels(["0.3", "1", "3", "10", "30", "100", "300"])
    ax.set_xlabel("Number of experts K")
    ax.set_ylabel("Median time per 4,096 queries (ms)")
    ax.set_title("Query time vs number of experts (A0 experts, idle CPU, 4 threads)",
                 loc="left", fontsize=9.5, color=TEXT)
    fig.savefig(output)
    plt.close(fig)


def error_by_router(summary: Path, output: Path) -> None:
    rows = read_csv(summary)
    routers = [("distance", "Distance"), ("learned", "Learned"),
               ("distance_modulated", "Distance-\nmodulated"), ("anchor_kernel", "Anchor\nkernel")]
    banks = [("a1", "A1 independent MLPs"), ("a2", "A2 shared conditional MLP"),
             ("a3", "A3 separable")]
    value = {(r["experts"], r["method"]): float(r["mae_mean"]) for r in rows}
    mlp = value[("-", "global_mlp")]

    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    width = 0.26
    x = np.arange(len(routers))
    for i, ((bank, label), color) in enumerate(zip(banks, SERIES)):
        heights = [value[(bank, router)] for router, _ in routers]
        ax.bar(x + (i - 1) * (width + 0.02), heights, width, color=color, label=label,
               edgecolor="white", linewidth=1)
    ax.axhline(mlp, color=TEXT_2, linewidth=1.2, linestyle=(0, (4, 3)))
    ax.text(1.01, mlp, f"Global MLP\n{mlp:.4f}", transform=ax.get_yaxis_transform(),
            ha="left", va="center", color=TEXT_2, fontsize=8, clip_on=False)
    best = value[("a1", "anchor_kernel")]
    ax.annotate(f"{best:.4f}", (x[-1] - width - 0.02, best), xytext=(0, 2),
                textcoords="offset points", ha="center", va="bottom", color=TEXT, fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([name for _, name in routers])
    ax.set_ylabel("Test MAE (mean of 10 meshes × 3 seeds)")
    ax.set_ylim(0, 0.0115)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0),
              ncols=3, borderaxespad=0.2, handlelength=1.2, columnspacing=1.2)
    ax.set_title("Thingi10K error by router and expert bank (lower is better)",
                 loc="left", fontsize=9.5, color=TEXT, pad=22)
    fig.savefig(output)
    plt.close(fig)


def training_curves(baseline_curves: Path, experts_dir: Path, output: Path) -> None:
    from collections import defaultdict

    sums: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in read_csv(baseline_curves):
        if row["method"] == "global_mlp":
            sums["mlp"][int(row["step"])].append(float(row["validation_mae"]))
    for path in sorted(experts_dir.glob("a?_*_curves.csv")):
        for row in read_csv(path):
            if row["method"] == "anchor_kernel":
                sums[row["experts"]][int(row["step"])].append(float(row["validation_mae"]))

    def curve(key):
        steps = sorted(step for step in sums[key] if step >= 500)
        return steps, [float(np.mean(sums[key][step])) for step in steps], len(sums[key][steps[-1]])

    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for key, label, color in (("a1", "A1 + anchor kernel", SERIES[0]),
                              ("a2", "A2 + anchor kernel", SERIES[1]),
                              ("a3", "A3 + anchor kernel", SERIES[2])):
        steps, values, runs = curve(key)
        ax.plot(steps, values, color=color, linewidth=1.6, label=f"{label} ({runs} runs)")
    steps, values, runs = curve("mlp")
    ax.plot(steps, values, color=TEXT_2, linewidth=1.6, linestyle=(0, (4, 2)),
            label=f"Global MLP ({runs} runs)")
    ax.set_yscale("log")
    ax.set_yticks([0.005, 0.0075, 0.01, 0.015, 0.02])
    ax.set_yticklabels(["0.005", "0.0075", "0.010", "0.015", "0.020"])
    ax.minorticks_off()
    ax.set_xlim(500, 10_000)
    ax.set_xticks([500, 2500, 5000, 7500, 10_000])
    ax.set_xticklabels(["500", "2,500", "5,000", "7,500", "10,000"])
    ax.set_xlabel("Training step")
    ax.set_ylabel("Validation MAE (mean over runs)")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.set_title("Thingi10K validation error during training (lower is better)",
                 loc="left", fontsize=9.5, color=TEXT)
    fig.savefig(output)
    plt.close(fig)


def _render(ax, mesh, title: str, view=(22, -58)) -> None:
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    vertices = np.asarray(mesh.vertices)[:, [0, 2, 1]]  # ShapeNet is y-up
    faces = np.asarray(mesh.faces)
    triangles = vertices[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
    light = np.array([0.4, -0.5, 0.75])
    light /= np.linalg.norm(light)
    shade = 0.35 + 0.65 * np.abs(normals @ light)
    base = np.array([0.62, 0.68, 0.76])
    colors = np.clip(shade[:, None] * base[None, :], 0, 1)
    collection = Poly3DCollection(triangles, facecolors=colors, edgecolors="none")
    ax.add_collection3d(collection)
    ax.set_xlim(-0.6, 0.6)
    ax.set_ylim(-0.6, 0.6)
    ax.set_zlim(-0.6, 0.6)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(*view)
    ax.set_axis_off()
    ax.set_title(title, fontsize=8.5, color=TEXT, pad=-4)


def airplane(mesh_dir: Path, reference_mesh: Path, results: Path, output: Path) -> None:
    import trimesh

    slug = reference_mesh.stem
    metrics = {(r["experts"], r["method"]): r for r in read_csv(results)}
    panels = [
        (None, None, "Ground truth (repaired)"),
        ("none", "global_mlp", "Global MLP"),
        ("a3", "distance", "A3 + distance"),
        ("tangent", "anchor_kernel", "A0 + anchor kernel"),
        ("tangent", "learned", "A0 + learned softmax"),
    ]
    fig = plt.figure(figsize=(10, 2.6))
    for i, (experts, method, label) in enumerate(panels):
        ax = fig.add_subplot(1, len(panels), i + 1, projection="3d")
        if experts is None:
            mesh = trimesh.load(reference_mesh, force="mesh")
            _render(ax, mesh, label)
            continue
        path = mesh_dir / f"{slug}_{experts}_{method}_seed0.ply"
        mesh = trimesh.load(path, force="mesh")
        row = metrics[(experts, method)]
        _render(ax, mesh, f"{label}\nMAE {float(row['mae']):.4f} · IoU {float(row['shape_iou']):.2f}")
    fig.subplots_adjust(wspace=0, left=0, right=1)
    fig.savefig(output)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    latency_vs_k(Path("results/timing/latency_idle.csv"), args.output / "latency_vs_k.png")
    error_by_router(Path("results/thingi10k_subset/experts_10k/summary.csv"),
                    args.output / "error_by_router.png")
    training_curves(Path("results/thingi10k_subset/final_10k_curves.csv"),
                    Path("results/thingi10k_subset/experts_10k"),
                    args.output / "training_curves.png")
    figure_dir = Path("results/shapenet_subset/figure")
    reference = Path("data/shapenet_subset/meshes/02691156_350d12f5290908c7f446f92b52bbd82a.obj")
    if (figure_dir / "meshes").exists():
        airplane(figure_dir / "meshes", reference,
                 figure_dir / "figure_350d12f5_seed0.csv", args.output / "airplane.png")


if __name__ == "__main__":
    main()
