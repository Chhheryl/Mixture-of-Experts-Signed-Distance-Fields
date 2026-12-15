"""Expert placement and per-point curvature (Person A), moved from ``person_a.py``.

Every sampler has the signature ``sampler(points [L, 3], K, seed, curvature [L] | None)
-> indices [K]`` and returns K distinct indices into the surface samples.

| Sampler | Rule | Role |
|---|---|---|
| ``uniform`` | K points uniformly at random, without replacement | control |
| ``fps`` | farthest point sampling | coverage |
| ``kmeans`` | Lloyd's k-means, centroids snapped to the nearest surface point | density |
| ``curvature`` | sample without replacement, pi_i = 1/2 * 1/L + 1/2 * kappa_i / sum kappa | complexity |
| ``curv_fps`` | FPS with distances weighted by (1 + kappa / max kappa) | extension |

``uniform`` with seed s picks the same experts as ``moe_sdf.data.select_experts``
with ``torch.Generator().manual_seed(s)``.
"""
import torch
from scipy.spatial import cKDTree
from torch import Tensor


def surface_variation(points: Tensor, k: int = 16) -> Tensor:
    """Per-point curvature proxy ``lambda_3 / (lambda_1 + lambda_2 + lambda_3)``.

    The eigenvalues are those of the covariance of each point's k nearest
    neighbours: 0 on a flat patch, at most 1/3. Needs only points, not a mesh.
    """
    points = points.detach().cpu()
    _, neighbours = cKDTree(points.numpy()).query(points.numpy(), k=k)
    patch = points[torch.as_tensor(neighbours)]                                         # [L, k, 3]
    patch = patch - patch.mean(1, keepdim=True)
    eigenvalues = torch.linalg.eigvalsh(patch.transpose(1, 2) @ patch)                 # ascending
    return (eigenvalues[:, 0] / eigenvalues.sum(-1)).clamp_min(0)                      # round-off gives -1e-9 on flat faces


def uniform_sampler(points, K, seed, curvature=None):
    """Control: K distinct indices uniformly at random."""
    return torch.randperm(len(points), generator=torch.Generator().manual_seed(seed))[:K]


def fps_sampler(points, K, seed, curvature=None, alpha=0.0):
    """Farthest point sampling; with ``alpha > 0`` distances are weighted by curvature."""
    weight = 1 + alpha * curvature / curvature.max() if alpha > 0 else torch.ones(len(points))
    ids = [int(torch.randint(len(points), (1,), generator=torch.Generator().manual_seed(seed)))]
    min_d = (points - points[ids[0]]).norm(dim=-1)
    for _ in range(K - 1):
        ids.append(int(torch.argmax(weight * min_d)))
        min_d = torch.minimum(min_d, (points - points[ids[-1]]).norm(dim=-1))
    return torch.tensor(ids)


def kmeans_sampler(points, K, seed, curvature=None, iters=30):
    """Lloyd's k-means from a uniform start, then snap each centroid to its nearest surface point."""
    centers = points[uniform_sampler(points, K, seed)].clone()
    for _ in range(iters):
        assign = torch.cdist(points, centers).argmin(1)
        counts = torch.bincount(assign, minlength=K).unsqueeze(1)
        sums = torch.zeros_like(centers).index_add_(0, assign, points)
        centers = torch.where(counts > 0, sums / counts.clamp_min(1), centers)
    return torch.cdist(centers, points).argmin(1)


def curvature_sampler(points, K, seed, curvature, mix=0.5):
    """Sample with probability ``(1 - mix) / L + mix * kappa_i / sum kappa`` (mix = 0.5 proposed)."""
    prob = (1 - mix) / len(points) + mix * curvature / curvature.sum()
    return torch.multinomial(prob, K, replacement=False, generator=torch.Generator().manual_seed(seed))


def curv_fps_sampler(points, K, seed, curvature):
    """Proposed extension: curvature-weighted FPS with alpha = 1."""
    return fps_sampler(points, K, seed, curvature, alpha=1.0)


SAMPLERS = {
    "uniform": uniform_sampler,
    "fps": fps_sampler,
    "kmeans": kmeans_sampler,
    "curvature": curvature_sampler,
    "curv_fps": curv_fps_sampler,
}
CURVATURE_SAMPLERS = frozenset({"curvature", "curv_fps"})
