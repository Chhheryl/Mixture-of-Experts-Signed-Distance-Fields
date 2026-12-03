from dataclasses import dataclass
import torch
from torch import Tensor


def _points(name: str, value: Tensor, rows: int | None = None) -> None:
    if value.ndim != 2 or value.shape[1] != 3:
        raise ValueError(f"{name} must have shape [N, 3], got {tuple(value.shape)}")
    if rows is not None and value.shape[0] != rows:
        raise ValueError(f"{name} must have {rows} rows")
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} contains non-finite values")


@dataclass(frozen=True)
class SDFBatch:
    """Frozen sample contract shared by all model variants."""
    query_points: Tensor       # [B, 3]
    signed_distances: Tensor   # [B, 1]
    surface_points: Tensor     # [L, 3]
    surface_normals: Tensor    # [L, 3]
    expert_points: Tensor      # [K, 3]
    expert_normals: Tensor     # [K, 3]

    def validate(self) -> "SDFBatch":
        _points("query_points", self.query_points)
        if self.signed_distances.shape != (len(self.query_points), 1):
            raise ValueError("signed_distances must have shape [B, 1]")
        _points("surface_points", self.surface_points)
        _points("surface_normals", self.surface_normals, len(self.surface_points))
        _points("expert_points", self.expert_points)
        _points("expert_normals", self.expert_normals, len(self.expert_points))
        return self

    def to(self, device: torch.device | str) -> "SDFBatch":
        return SDFBatch(**{k: v.to(device) for k, v in vars(self).items()})

