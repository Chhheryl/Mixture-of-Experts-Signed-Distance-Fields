"""Inference-latency benchmark for routers and cached linear attention.

Latency does not depend on trained weights, so models are randomly
initialized with fixed seeds. Run on an otherwise idle machine; the metadata
sidecar records the load average, thread count and software versions.
"""
import argparse
import csv
import json
import os
import platform
import statistics
import subprocess
from pathlib import Path
from time import perf_counter

import torch

from moe_sdf.experts import make_bank
from moe_sdf.models import (
    AnchorKernelLinearSDF,
    AnchorKernelRouter,
    DistanceModulatedRouter,
    DistanceRouter,
    KDTreeRetriever,
    LearnedRouter,
    MixtureSDF,
    RetrievedRouter,
    SDFMLP,
    SeparableLinearAttentionSDF,
    SpatialCellRetriever,
    TangentPlaneExperts,
    TopKRouter,
    UniformRouter,
)


def sphere(count, generator):
    points = torch.nn.functional.normalize(torch.randn(count, 3, generator=generator), dim=-1)
    return points * 0.5, points.clone()


def time_call(fn, repeats, warmup):
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        samples = []
        for _ in range(repeats):
            start = perf_counter()
            fn()
            samples.append((perf_counter() - start) * 1000)
    samples.sort()
    return {
        "latency_median_ms": statistics.median(samples),
        "latency_mean_ms": statistics.fmean(samples),
        "latency_p95_ms": samples[min(len(samples) - 1, int(0.95 * len(samples)))],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ks", type=int, nargs="+",
                        default=[16, 32, 64, 128, 256, 512, 1024, 4096, 32768])
    parser.add_argument("--anchor-counts", type=int, nargs="+", default=[16, 64, 256, 1024])
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--top-m", type=int, default=16)
    parser.add_argument("--feature-dim", type=int, default=32)
    parser.add_argument("--cell-size", type=float, default=0.15)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-dense-k", type=int, default=32768)
    parser.add_argument("--max-retrieval-k", type=int, default=4096)
    parser.add_argument("--output", type=Path, default=Path("results/timing/latency_idle.csv"))
    parser.add_argument("--a3", action="store_true",
                        help="also time A3 (separable) experts: the exact anchor-kernel cache "
                             "and dense anchor-kernel / learned attention")
    parser.add_argument("--max-dense-a3-k", type=int, default=4096,
                        help="largest K for dense A3 timing (its [B, K, d] basis product "
                             "needs about B*K*80 bytes)")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    generator = torch.Generator().manual_seed(0)
    queries = torch.randn(args.batch_size, 3, generator=generator) * 0.6
    rows = []

    def record(method, K, R, fn, cache_build_ms=None):
        result = time_call(fn, args.repeats, args.warmup)
        rows.append({"method": method, "K": K, "R": R, "batch_size": args.batch_size,
                     "cache_build_ms": cache_build_ms, **result})
        print(f"{method:28s} K={K:6d} R={R!s:5s} median={result['latency_median_ms']:9.3f} ms",
              flush=True)

    torch.manual_seed(0)
    mlp = SDFMLP().eval()
    record("global_mlp", 0, None, lambda: mlp(queries))

    for K in args.ks:
        points, normals = sphere(K, generator)
        torch.manual_seed(0)
        m = min(args.top_m, K)
        dense = {
            "uniform": UniformRouter(),
            "distance": DistanceRouter(0.1),
            "learned": LearnedRouter(args.feature_dim, 0.1),
            "distance_modulated": DistanceModulatedRouter(args.feature_dim, 0.1, 0.1),
            "anchor_kernel_dense": AnchorKernelRouter(points[torch.randperm(K)[:256]]
                                                      if K >= 256 else
                                                      torch.randn(256, 3, generator=generator) * 0.5),
        }
        if K <= args.max_dense_k:
            for name, router in dense.items():
                model = MixtureSDF(TangentPlaneExperts(), router).eval()
                record(name, K, 256 if name.startswith("anchor") else None,
                       lambda model=model: model(queries, points, normals))
        if K <= args.max_retrieval_k:
            sparse = {
                "top_m_learned": TopKRouter(LearnedRouter(args.feature_dim, 0.1), m),
                "kdtree_learned": RetrievedRouter(LearnedRouter(args.feature_dim, 0.1),
                                                  KDTreeRetriever(points), m),
                "spatial_cells_learned": RetrievedRouter(
                    LearnedRouter(args.feature_dim, 0.1),
                    SpatialCellRetriever(points, args.cell_size, search_radius=1), m),
            }
            for name, router in sparse.items():
                model = MixtureSDF(TangentPlaneExperts(), router).eval()
                record(name, K, None, lambda model=model: model(queries, points, normals))

        elu = SeparableLinearAttentionSDF(dense["learned"]).eval()
        start = perf_counter()
        with torch.no_grad():
            elu.build_cache(points, normals)
        record("elu_linear_cache", K, None, lambda: elu(queries),
               (perf_counter() - start) * 1000)
        for R in args.anchor_counts:
            torch.manual_seed(0)
            router = AnchorKernelRouter(torch.randn(R, 3, generator=generator) * 0.5).eval()
            cached = AnchorKernelLinearSDF(router).eval()
            start = perf_counter()
            with torch.no_grad():
                cached.build_cache(points, normals)
            record("anchor_kernel_linear_cache", K, R, lambda: cached(queries),
                   (perf_counter() - start) * 1000)
            if args.a3:
                torch.manual_seed(0)
                a3 = make_bank("a3", K).eval()
                cached_a3 = AnchorKernelLinearSDF(router, a3).eval()
                start = perf_counter()
                with torch.no_grad():
                    cached_a3.build_cache(points, normals)
                record("a3_anchor_kernel_linear_cache", K, R, lambda: cached_a3(queries),
                       (perf_counter() - start) * 1000)
                if K <= args.max_dense_a3_k:
                    dense_a3 = MixtureSDF(a3, router).eval()
                    record("a3_anchor_kernel_dense", K, R,
                           lambda: dense_a3(queries, points, normals))
        if args.a3 and K <= args.max_dense_a3_k:
            torch.manual_seed(0)
            learned_a3 = MixtureSDF(make_bank("a3", K), dense["learned"]).eval()
            record("a3_learned_dense", K, None,
                   lambda: learned_a3(queries, points, normals))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    metadata = {
        "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "torch": torch.__version__, "python": platform.python_version(),
        "platform": platform.platform(), "processor": platform.processor(),
        "cpu_count": os.cpu_count(), "torch_threads": torch.get_num_threads(),
        "load_average_at_end": os.getloadavg(), "git_revision": revision,
        "git_dirty": dirty,
    }
    args.output.with_suffix(".metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
