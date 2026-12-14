"""Sparse evaluation for Person A's A1 and A2 expert banks.

Top-m and retrieval routers call ``experts.forward_selected(queries, P, N,
indices)`` with ``indices [B, m]`` and only need those m values per query.
Person A's ``IndependentExperts`` (A1) and ``SharedConditionalExperts`` (A2)
only have ``forward``, so ``MixtureSDF`` evaluated all K experts and then kept
m. These subclasses add ``forward_selected`` with the same parameters and the
same math, without editing ``person_a.py``; ``forward`` is inherited unchanged.
If Person A adopts this, the two methods can move into their classes.
"""
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import person_a  # noqa: E402


class SelectedIndependentExperts(person_a.IndependentExperts):
    """A1 with ``forward_selected``: expert k's MLP runs only on its selected queries."""

    def forward_selected(self, queries, expert_points, expert_normals, expert_indices):
        rel = queries[:, None] - expert_points[expert_indices]                       # [B, m, 3]
        h = F.softplus(torch.einsum("bmi,bmih->bmh", rel, self.W1[expert_indices])
                       + self.b1[expert_indices], person_a.BETA)
        h = F.softplus(torch.einsum("bmi,bmih->bmh", h, self.W2[expert_indices])
                       + self.b2[expert_indices], person_a.BETA)
        correction = (h * self.w3[expert_indices]).sum(-1) + self.b3[expert_indices]
        return (rel * expert_normals[expert_indices]).sum(-1) + correction           # [B, m]


class SelectedSharedConditionalExperts(person_a.SharedConditionalExperts):
    """A2 with ``forward_selected``: the shared MLP runs on B x m pairs instead of B x K."""

    def forward_selected(self, queries, expert_points, expert_normals, expert_indices):
        rel = queries[:, None] - expert_points[expert_indices]                       # [B, m, 3]
        dist = (rel.square().sum(-1, keepdim=True) + 1e-12).sqrt()
        per_expert = torch.cat([expert_normals, self.kappa, self.z], -1)[expert_indices]
        feats = torch.cat([rel, dist, per_expert], -1)                               # [B, m, 24]
        tangent = (rel * expert_normals[expert_indices]).sum(-1)
        return tangent + self.net(feats).squeeze(-1)
