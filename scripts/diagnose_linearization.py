"""Why post-hoc linearization of a trained softmax router fails.

Trains the exact softmax ``LearnedRouter`` (tangent-plane experts, analytic
sphere, K=64) exactly as ``train_router_comparisons.py`` does, then compares its
predictions with two K-independent approximations evaluated on the same frozen
router: the elu+1 feature map (``SeparableLinearAttentionSDF``) and FAVOR+
positive orthogonal random features with m features. Writes one CSV row per
approximation and seed.
"""
import argparse
import csv
import math
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_router_comparisons import sphere_data, train_variant  # noqa: E402
from moe_sdf.data import select_experts  # noqa: E402
from moe_sdf.models import (  # noqa: E402
    LearnedRouter, MixtureSDF, SeparableLinearAttentionSDF, TangentPlaneExperts,
)


def favor_features(u, projection, offset):
    logits = u @ projection.T - u.square().sum(-1, keepdim=True) / 2
    return torch.exp(logits - offset(logits))


def orthogonal_projection(count, dim, generator):
    blocks = []
    for _ in range(math.ceil(count / dim)):
        q, _ = torch.linalg.qr(torch.randn(dim, dim, generator=generator))
        blocks.append(q.T * math.sqrt(dim))
    return torch.cat(blocks)[:count]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--feature-counts", type=int, nargs="+", default=[64, 256, 1024, 4096])
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--output", type=Path,
                        default=Path("results/linearization_diagnostic.csv"))
    args = parser.parse_args()
    rows = []
    for seed in args.seeds:
        points, normals, sdf, train_q, val_q, test_q = sphere_data(2048, 4096, 1024, 1024, seed)
        train_y, val_y, test_y = (sdf(q).reshape(-1, 1) for q in (train_q, val_q, test_q))
        expert_points, expert_normals, _ = select_experts(
            points, normals, 64, torch.Generator().manual_seed(seed + 1000))
        torch.manual_seed(seed)
        router = LearnedRouter(feature_dim=32, temperature=0.1)
        model = MixtureSDF(TangentPlaneExperts(), router)
        predict = lambda q: model(q, expert_points, expert_normals)
        train_variant("learned", model, predict, train_q, train_y, val_q, val_y,
                      args.steps, 256, 1e-2, 0.1, 10**9, seed)
        model.eval()
        with torch.no_grad():
            exact = predict(test_q)
            scale = (router.feature_dim ** 0.5 * router.temperature) ** -0.5
            q = router.query_projection(test_q) * scale
            k = router.key_projection(expert_points) * scale
            max_score = (q @ k.T).abs().max().item()
            basis = torch.cat([test_q, torch.ones_like(test_q[:, :1])], -1)
            coefficients = torch.cat(
                [expert_normals, -(expert_normals * expert_points).sum(-1, keepdim=True)], -1)

            def cached(phi_q, phi_k):
                numerator = ((phi_q @ (phi_k.T @ coefficients)) * basis).sum(-1, keepdim=True)
                return numerator / (phi_q @ phi_k.sum(0)).unsqueeze(-1)

            common = {"seed": seed, "exact_mae_vs_truth": (exact - test_y).abs().mean().item(),
                      "max_abs_score": max_score}
            elu = SeparableLinearAttentionSDF(router)
            elu.build_cache(expert_points, expert_normals)
            approx = elu(test_q)
            rows.append({**common, "method": "elu_plus_one", "features": q.shape[1],
                         "mae_vs_exact": (approx - exact).abs().mean().item(),
                         "mae_vs_truth": (approx - test_y).abs().mean().item()})
            for count in args.feature_counts:
                generator = torch.Generator().manual_seed(seed + 77)
                projection = orthogonal_projection(count, q.shape[1], generator)
                phi_q = favor_features(q, projection, lambda a: a.amax(-1, keepdim=True))
                phi_k = favor_features(k, projection, lambda a: a.amax())
                approx = cached(phi_q, phi_k)
                rows.append({**common, "method": "favor_plus", "features": count,
                             "mae_vs_exact": (approx - exact).abs().mean().item(),
                             "mae_vs_truth": (approx - test_y).abs().mean().item()})
        print(f"seed {seed}: max |score| {max_score:.1f}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
