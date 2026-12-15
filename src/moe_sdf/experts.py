"""Learned expert banks A1-A3 (Person A), moved from ``person_a.py``.

Every bank implements the frozen ``ExpertBank`` contract
``forward(queries [B, 3], P [K, 3], N [K, 3]) -> [B, K]`` and starts equal to
the tangent-plane bank A0: the last layer of each correction (and A3's ``c_j``)
is zero-initialised, so any improvement over A0 is learned.

Parameter names are unchanged from ``person_a.py``, so checkpoints saved there
load with ``load_state_dict``. Changes from ``person_a.py``:

- A1 and A2 add ``forward_selected(queries, P, N, indices [B, m]) -> [B, m]``,
  so top-m and retrieval routers evaluate only the m routed experts.
- A3 subclasses ``SeparableExpertBank`` (``query_basis`` / ``expert_coefficients``),
  so ``AnchorKernelLinearSDF`` caches it exactly without an adapter.
  ``factors()`` is kept for existing callers.

| Variant | Class | f_j(x) | Params (K = 64) |
|---|---|---|---|
| A0 | ``TangentPlaneExperts`` (models.py) | n_j^T (x - p_j) | 0 |
| A1 | ``IndependentExperts`` | + one 3-16-16-1 MLP per expert | 22,592 |
| A2 | ``SharedConditionalExperts`` | + shared MLP on (x-p_j, n_j, |x-p_j|, kappa_j, z_j) | 2,913 (width 32) |
| A3 | ``SeparableExperts`` | u(x)^T b_j, u = [x, 1, h(x)], b_j = [n_j, -n_j^T p_j, c_j] | 6,480 |
"""
import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .models import ExpertBank, SeparableExpertBank, TangentPlaneExperts

BETA = 100.0  # Softplus sharpness, same as SDFMLP; the Eikonal loss needs smooth second derivatives.


def zero_last(layer: nn.Linear) -> nn.Linear:
    """Zero-init an output layer so the correction starts at 0 (expert starts as A0)."""
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def tangent(rel: Tensor, normals: Tensor) -> Tensor:
    """Tangent-plane distance ``n^T (x - p)`` for ``rel = x - p`` with matching normals."""
    return (rel * normals).sum(-1)


class IndependentExperts(ExpertBank):
    """A1: one small 3-H-H-1 MLP per expert on ``x - p_j``, added to the tangent plane.

    Parameters grow linearly with K (22.6k at K = 64, H = 16). Expert k's
    weights are stacked along a leading K axis and applied with ``einsum``.
    """

    def __init__(self, K: int, hidden: int = 16):
        super().__init__()
        self.W1 = nn.Parameter(torch.randn(K, 3, hidden) / math.sqrt(3))
        self.b1 = nn.Parameter(torch.zeros(K, hidden))
        self.W2 = nn.Parameter(torch.randn(K, hidden, hidden) / math.sqrt(hidden))
        self.b2 = nn.Parameter(torch.zeros(K, hidden))
        self.w3 = nn.Parameter(torch.zeros(K, hidden))
        self.b3 = nn.Parameter(torch.zeros(K))

    def forward(self, queries, expert_points, expert_normals):
        rel = queries[:, None] - expert_points[None]                                   # [B, K, 3]
        h = F.softplus(torch.einsum("bki,kih->bkh", rel, self.W1) + self.b1, BETA)
        h = F.softplus(torch.einsum("bki,kih->bkh", h, self.W2) + self.b2, BETA)
        return tangent(rel, expert_normals[None]) + torch.einsum("bkh,kh->bk", h, self.w3) + self.b3

    def forward_selected(self, queries, expert_points, expert_normals, expert_indices):
        rel = queries[:, None] - expert_points[expert_indices]                         # [B, m, 3]
        h = F.softplus(torch.einsum("bmi,bmih->bmh", rel, self.W1[expert_indices])
                       + self.b1[expert_indices], BETA)
        h = F.softplus(torch.einsum("bmi,bmih->bmh", h, self.W2[expert_indices])
                       + self.b2[expert_indices], BETA)
        correction = (h * self.w3[expert_indices]).sum(-1) + self.b3[expert_indices]
        return tangent(rel, expert_normals[expert_indices]) + correction               # [B, m]


class SharedConditionalExperts(ExpertBank):
    """A2: one MLP shared by all experts, conditioned on per-expert features.

    Input (24-d): ``x - p_j`` (3), ``n_j`` (3), ``|x - p_j|`` (1), curvature
    ``kappa_j`` (1), learned embedding ``z_j`` (16). The curvatures are passed
    once at construction and stored as a buffer, so ``forward`` keeps the frozen
    signature; rebuild the bank if the expert set changes. ``person_a.py`` used
    width 32 on CPU (the plan proposes 64).
    """

    def __init__(self, expert_curvature: Tensor, embed_dim: int = 16, hidden: int = 64):
        super().__init__()
        self.register_buffer("kappa", expert_curvature.reshape(-1, 1).float())
        self.z = nn.Parameter(0.01 * torch.randn(len(expert_curvature), embed_dim))
        self.net = nn.Sequential(nn.Linear(3 + 3 + 1 + 1 + embed_dim, hidden), nn.Softplus(beta=BETA),
                                 nn.Linear(hidden, hidden), nn.Softplus(beta=BETA),
                                 zero_last(nn.Linear(hidden, 1)))

    def _values(self, rel: Tensor, normals: Tensor, per_expert: Tensor) -> Tensor:
        dist = (rel.square().sum(-1, keepdim=True) + 1e-12).sqrt()                     # +eps: finite grad at x = p_j
        feats = torch.cat([rel, dist, per_expert], -1)                                 # [B, *, 24]
        return tangent(rel, normals) + self.net(feats).squeeze(-1)

    def forward(self, queries, expert_points, expert_normals):
        rel = queries[:, None] - expert_points[None]                                   # [B, K, 3]
        per_expert = torch.cat([expert_normals, self.kappa, self.z], -1)               # [K, 20]
        return self._values(rel, expert_normals[None], per_expert.expand(len(queries), -1, -1))

    def forward_selected(self, queries, expert_points, expert_normals, expert_indices):
        rel = queries[:, None] - expert_points[expert_indices]                         # [B, m, 3]
        per_expert = torch.cat([expert_normals, self.kappa, self.z], -1)[expert_indices]
        return self._values(rel, expert_normals[expert_indices], per_expert)


class SeparableExperts(SeparableExpertBank):
    """A3: separable correction ``f_j(x) = u(x)^T b_j``.

    ``u(x) = [x, 1, h(x)]`` and ``b_j = [n_j, -n_j^T p_j, c_j]``, with a shared
    basis ``h`` and per-expert coefficients ``c_j`` (zero at init). Because
    ``u`` depends only on the query and ``b_j`` only on the expert,
    ``AnchorKernelLinearSDF`` caches the mixture exactly; rebuild its cache
    whenever ``c_j`` changes.
    """

    def __init__(self, K: int, basis_dim: int = 16, hidden: int = 64):
        super().__init__()
        self.basis_dim = 4 + basis_dim
        self.h = nn.Sequential(nn.Linear(3, hidden), nn.Softplus(beta=BETA), nn.Linear(hidden, hidden),
                               nn.Softplus(beta=BETA), nn.Linear(hidden, basis_dim))
        self.c = nn.Parameter(torch.zeros(K, basis_dim))

    def query_basis(self, queries):
        return torch.cat([queries, torch.ones_like(queries[:, :1]), self.h(queries)], -1)

    def expert_coefficients(self, expert_points, expert_normals):
        return torch.cat([expert_normals, -(expert_normals * expert_points).sum(-1, keepdim=True),
                          self.c], -1)

    def factors(self, queries, expert_points, expert_normals):
        """Return ``(u [B, 4+D], b [K, 4+D])`` with expert values ``u @ b.T`` (as in person_a.py)."""
        return self.query_basis(queries), self.expert_coefficients(expert_points, expert_normals)


def make_bank(variant: str, K: int, expert_curvature: Tensor | None = None,
              a2_hidden: int = 32) -> ExpertBank:
    """Build a bank by short name: ``a0`` (tangent), ``a1``, ``a2`` (needs curvature), ``a3``."""
    if variant == "a0":
        return TangentPlaneExperts()
    if variant == "a1":
        return IndependentExperts(K)
    if variant == "a2":
        if expert_curvature is None:
            raise ValueError("a2 needs expert_curvature [K]")
        return SharedConditionalExperts(expert_curvature, hidden=a2_hidden)
    if variant == "a3":
        return SeparableExperts(K)
    raise ValueError(f"unknown expert bank {variant!r}")
