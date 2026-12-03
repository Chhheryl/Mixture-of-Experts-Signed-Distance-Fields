from abc import ABC, abstractmethod
import torch
from torch import Tensor, nn


class SDFMLP(nn.Module):
    """Frozen 3-128-128-128-1 Softplus baseline."""
    def __init__(self, hidden_dim=128, hidden_layers=3, beta=100.0):
        super().__init__()
        layers, width = [], 3
        for _ in range(hidden_layers):
            layers += [nn.Linear(width, hidden_dim), nn.Softplus(beta=beta)]
            width = hidden_dim
        self.network = nn.Sequential(*layers, nn.Linear(width, 1))

    def forward(self, queries: Tensor) -> Tensor:
        if queries.ndim != 2 or queries.shape[1] != 3:
            raise ValueError("queries must have shape [B, 3]")
        return self.network(queries)


class ExpertBank(nn.Module, ABC):
    """Person A boundary: return expert values [B, K]."""
    @abstractmethod
    def forward(self, queries: Tensor, expert_points: Tensor, expert_normals: Tensor) -> Tensor: ...


class TangentPlaneExperts(ExpertBank):
    def forward(self, queries, expert_points, expert_normals):
        return ((queries[:, None] - expert_points[None]) * expert_normals[None]).sum(-1)


class Router(nn.Module, ABC):
    """Person B boundary: return normalized weights [B, K]."""
    @abstractmethod
    def forward(self, queries: Tensor, expert_points: Tensor) -> Tensor: ...


class DistanceRouter(Router):
    def __init__(self, temperature=.1):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.temperature = temperature

    def forward(self, queries, expert_points):
        return torch.softmax(-torch.cdist(queries, expert_points).square() / self.temperature, -1)


def aggregate_experts(expert_values: Tensor, weights: Tensor) -> Tensor:
    if expert_values.ndim != 2 or weights.shape != expert_values.shape:
        raise ValueError("expert_values and weights must both have shape [B, K]")
    if not torch.allclose(weights.sum(-1), torch.ones_like(weights[:, 0]), atol=1e-5):
        raise ValueError("router weights must sum to one")
    return (expert_values * weights).sum(-1, keepdim=True)


class MixtureSDF(nn.Module):
    def __init__(self, experts: ExpertBank, router: Router):
        super().__init__()
        self.experts, self.router = experts, router

    def forward(self, queries, expert_points, expert_normals):
        return aggregate_experts(self.experts(queries, expert_points, expert_normals),
                                 self.router(queries, expert_points))
