"""Synthetic, controlled routing and linear-attention comparison harness."""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter

import torch

from moe_sdf.models import (
    DistanceRouter,
    DistanceModulatedRouter,
    KDTreeRetriever,
    LearnedRouter,
    MixtureSDF,
    RetrievedRouter,
    SeparableLinearAttentionSDF,
    SpatialCellRetriever,
    TangentPlaneExperts,
    TopKRouter,
    UniformRouter,
)


def timed_ms(function, repeats, device):
    function()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        function()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        samples.append((perf_counter() - start) * 1000)
    return median(samples)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def index_bytes_estimate(retriever):
    if isinstance(retriever, KDTreeRetriever):
        tree = retriever.tree
        # cKDTree's native node layout is implementation-specific; this estimates
        # its data, index array, and 40 bytes per reported node.
        return int(tree.data.nbytes + tree.indices.nbytes + tree.size * 40)
    total = sys.getsizeof(retriever.cells) + retriever.points.numel() * retriever.points.element_size()
    for cell, members in retriever.cells.items():
        total += sys.getsizeof(cell) + sys.getsizeof(members)
        total += sum(sys.getsizeof(member) for member in members)
    return total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--ks", type=int, nargs="+", default=[16, 32, 64, 128, 256, 512])
    parser.add_argument("--feature-dims", type=int, nargs="+", default=[16, 32, 64])
    parser.add_argument("--cell-size", type=float, default=0.15)
    parser.add_argument("--cell-search-radius", type=int, default=1)
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.manual_seed(2026)
    generator = torch.Generator().manual_seed(2026)
    expert_rows, linear_rows = [], []
    experts = TangentPlaneExperts().to(device)

    for count in args.ks:
        raw_points = torch.randn(count, 3, generator=generator)
        points = torch.nn.functional.normalize(raw_points, dim=-1).to(device)
        normals = points.clone()
        raw_queries = torch.randn(args.batch_size, 3, generator=generator)
        queries = torch.nn.functional.normalize(raw_queries, dim=-1).to(device)

        dense_model = MixtureSDF(experts, DistanceRouter(temperature=0.1)).to(device)
        with torch.no_grad():
            reference = dense_model(queries, points, normals)
        dense_ms = timed_ms(lambda: dense_model(queries, points, normals), args.repeats, device)
        expert_rows.append({
            "K": count, "method": "dense_distance", "candidate_count": count,
            "mae_vs_dense_distance": 0.0, "retrieval_ms": 0.0, "end_to_end_ms": dense_ms,
        })

        for name, router in [
            ("dense_uniform", UniformRouter()),
            ("dense_learned", LearnedRouter(feature_dim=32)),
            ("dense_distance_modulated", DistanceModulatedRouter(feature_dim=32)),
        ]:
            model = MixtureSDF(experts, router.to(device)).to(device).eval()
            with torch.no_grad():
                prediction = model(queries, points, normals)
            expert_rows.append({
                "K": count, "method": name, "candidate_count": count,
                "mae_vs_dense_distance": (prediction - reference).abs().mean().item(),
                "retrieval_ms": 0.0,
                "end_to_end_ms": timed_ms(lambda: model(queries, points, normals), args.repeats, device),
            })

        tree_build_ms = timed_ms(lambda: KDTreeRetriever(points), args.repeats, device)
        cells_build_ms = timed_ms(lambda: SpatialCellRetriever(
            points, args.cell_size, search_radius=args.cell_search_radius
        ), args.repeats, device)
        tree = KDTreeRetriever(points)
        cells = SpatialCellRetriever(points, args.cell_size,
                                     search_radius=args.cell_search_radius)
        for candidate_count in [m for m in [4, 8, 16, 32, 64] if m <= count]:
            methods = [
                ("top_m", TopKRouter(DistanceRouter(0.1), candidate_count), None),
                ("kdtree", RetrievedRouter(DistanceRouter(0.1), tree, candidate_count), tree),
                ("spatial_cells", RetrievedRouter(DistanceRouter(0.1), cells, candidate_count), cells),
            ]
            for name, router, retriever in methods:
                model = MixtureSDF(experts, router).to(device)
                with torch.no_grad():
                    prediction = model(queries, points, normals)
                retrieval_ms = 0.0 if retriever is None else timed_ms(
                    lambda: retriever.retrieve(queries, candidate_count), args.repeats, device
                )
                end_to_end_ms = timed_ms(lambda: model(queries, points, normals), args.repeats, device)
                expert_rows.append({
                    "K": count, "method": name, "candidate_count": candidate_count,
                    "mae_vs_dense_distance": (prediction - reference).abs().mean().item(),
                    "retrieval_ms": retrieval_ms, "end_to_end_ms": end_to_end_ms,
                    "index_build_ms": (tree_build_ms if name == "kdtree" else
                                       cells_build_ms if name == "spatial_cells" else 0.0),
                    "index_bytes_estimate": (index_bytes_estimate(retriever)
                                             if retriever is not None else 0),
                    "fallback_fraction": (getattr(retriever, "last_fallback_fraction", 0.0)
                                          if retriever is not None else 0.0),
                })

        for feature_dim in args.feature_dims:
            for modulation in [0.0, 0.25]:
                learned = LearnedRouter(feature_dim=feature_dim).to(device).eval()
                if modulation:
                    exact_router = DistanceModulatedRouter(
                        feature_dim=feature_dim, modulation_strength=modulation
                    ).to(device).eval()
                    exact_router.load_state_dict(learned.state_dict(), strict=False)
                else:
                    exact_router = learned
                exact_model = MixtureSDF(experts, exact_router).to(device).eval()
                linear = SeparableLinearAttentionSDF(
                    learned, modulation_strength=modulation
                ).to(device).eval()
                with torch.no_grad():
                    linear.build_cache(points, normals)
                    exact_prediction = exact_model(queries, points, normals)
                    linear_prediction = linear(queries)
                linear_rows.append({
                    "K": count, "feature_dim": learned.feature_dim,
                    "distance_modulation": modulation,
                    "cache_build_ms": timed_ms(lambda: linear.build_cache(points, normals), args.repeats, device),
                    "exact_ms": timed_ms(lambda: exact_model(queries, points, normals), args.repeats, device),
                    "linear_query_ms": timed_ms(lambda: linear(queries), args.repeats, device),
                    "approx_mae": (linear_prediction - exact_prediction).abs().mean().item(),
                    "approx_rmse": (linear_prediction - exact_prediction).square().mean().sqrt().item(),
                    "approx_max_abs": (linear_prediction - exact_prediction).abs().max().item(),
                })

    write_csv(args.output_dir / "router_comparison.csv", expert_rows)
    write_csv(args.output_dir / "linear_attention_comparison.csv", linear_rows)
    root = Path(__file__).resolve().parents[1]
    source_files = ["scripts/compare_routers.py", "src/moe_sdf/models.py", "pyproject.toml"]
    source_hashes = {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in source_files
    }
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=root, text=True,
            stderr=subprocess.DEVNULL,
        ).strip())
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    metadata = {
        "seed": 2026,
        "settings": {key: str(value) if isinstance(value, Path) else value
                     for key, value in vars(args).items()},
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "git_revision": revision,
        "git_worktree_dirty": dirty,
        "source_hashes_sha256": source_hashes,
    }
    (args.output_dir / "router_comparison.metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )
    print(f"Wrote {args.output_dir / 'router_comparison.csv'}")
    print(f"Wrote {args.output_dir / 'linear_attention_comparison.csv'}")
    print(f"Wrote {args.output_dir / 'router_comparison.metadata.json'}")


if __name__ == "__main__":
    main()
