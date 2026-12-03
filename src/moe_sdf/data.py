from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
import numpy as np
import torch
from torch import Tensor
from .contracts import SDFBatch


class SignedDistanceFn(Protocol):
    def __call__(self, points: Tensor) -> Tensor: ...


@dataclass(frozen=True)
class PipelineConfig:
    surface_samples: int = 20_000
    query_samples: int = 10_000
    near_surface_fraction: float = 0.70
    near_surface_std: float = 0.01
    uniform_extent: float = 1.1
    expert_count: int = 64
    seed: int = 0

    def __post_init__(self):
        if self.surface_samples < 1 or self.query_samples < 1:
            raise ValueError("sample counts must be positive")
        if not 0 <= self.near_surface_fraction <= 1:
            raise ValueError("near_surface_fraction must be in [0, 1]")
        if not 1 <= self.expert_count <= self.surface_samples:
            raise ValueError("expert_count must be between 1 and surface_samples")


def normalize_vertices(vertices: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    center = (vertices.amin(0) + vertices.amax(0)) / 2
    centered = vertices - center
    scale = centered.norm(dim=-1).amax().clamp_min(torch.finfo(vertices.dtype).eps)
    return centered / scale, center, scale


def sample_queries(surface_points: Tensor, count: int, near_fraction: float = .70,
                   near_std: float = .01, uniform_extent: float = 1.1,
                   generator: torch.Generator | None = None) -> Tensor:
    near_count = round(count * near_fraction)
    ids = torch.randint(len(surface_points), (near_count,), generator=generator)
    near = surface_points[ids] + torch.randn(
        near_count, 3, generator=generator, dtype=surface_points.dtype
    ) * near_std
    uniform = (torch.rand(
        count - near_count, 3, generator=generator, dtype=surface_points.dtype
    ) * 2 - 1) * uniform_extent
    return torch.cat((near, uniform))


def select_experts(points: Tensor, normals: Tensor, count: int,
                   generator: torch.Generator | None = None):
    """Reference sampler; Person A can replace it without changing outputs."""
    ids = torch.randperm(len(points), generator=generator)[:count]
    return points[ids], normals[ids], ids


def build_batch(points: Tensor, normals: Tensor, sdf_fn: SignedDistanceFn,
                config: PipelineConfig = PipelineConfig()) -> SDFBatch:
    if len(points) != config.surface_samples:
        raise ValueError(
            f"expected {config.surface_samples} surface points, got {len(points)}"
        )
    gen = torch.Generator().manual_seed(config.seed)
    queries = sample_queries(points, config.query_samples, config.near_surface_fraction,
                             config.near_surface_std, config.uniform_extent, gen)
    expert_points, expert_normals, _ = select_experts(points, normals, config.expert_count, gen)
    return SDFBatch(queries, sdf_fn(queries).reshape(-1, 1), points, normals,
                    expert_points, expert_normals).validate()


def load_mesh_samples(path: str | Path, surface_samples: int = 20_000, seed: int = 0):
    """Load, clean, validate, unit-normalize, and sample a watertight mesh."""
    try:
        import trimesh
    except ImportError as exc:
        raise ImportError("Install dependencies with: pip install -e .") from exc
    mesh = trimesh.load_mesh(path, process=True)
    if not isinstance(mesh, trimesh.Trimesh) or mesh.vertices.size == 0 or mesh.faces.size == 0:
        raise ValueError("path must contain one valid triangular mesh")
    if not mesh.is_watertight:
        raise ValueError("mesh must be watertight for reliable signed distances")
    vertices = torch.as_tensor(np.asarray(mesh.vertices), dtype=torch.float32)
    normalized, center, scale = normalize_vertices(vertices)
    mesh = trimesh.Trimesh(vertices=normalized.numpy(), faces=np.asarray(mesh.faces), process=False)
    rng = np.random.default_rng(seed)
    points_np, face_ids = trimesh.sample.sample_surface(mesh, surface_samples, seed=rng)
    points = torch.as_tensor(points_np, dtype=torch.float32)
    normals = torch.as_tensor(mesh.face_normals[face_ids], dtype=torch.float32)

    def sdf_fn(query: Tensor) -> Tensor:
        values = trimesh.proximity.signed_distance(mesh, query.detach().cpu().numpy())
        # Trimesh is positive-inside; freeze this project as negative-inside.
        return -torch.as_tensor(values.copy(), dtype=query.dtype, device=query.device)
    return points, normals, sdf_fn, {"center": center, "scale": scale, "watertight": True}

