"""Minimal unit tests for Person A's samplers and expert banks (plan §7: each owner
writes a minimal unit test). Fast: synthetic torus, no mesh I/O, no training."""
import sys
from pathlib import Path

import pytest
import torch

for mod in ("pandas", "scipy", "skimage"):          # person_a.py's extra dependencies
    pytest.importorskip(mod)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # person_a.py lives at the repo root
import person_a as pa  # noqa: E402
from moe_sdf.contracts import SDFBatch  # noqa: E402
from moe_sdf.models import DistanceRouter, MixtureSDF, TangentPlaneExperts  # noqa: E402


@pytest.fixture(scope="module")
def torus():
    pts, nrm = pa.analytic_surface_samples(pa.sdf_torus, 1000, seed=0)
    return pts, nrm, pa.surface_variation(pts)


def test_analytic_sdfs_signs_and_eikonal():
    table = pa.stage0_sign_gradient_checks(n=500)
    assert (table.inside_sdf < 0).all() and (table.outside_sdf > 0).all()
    assert (table.max_eikonal_dev < 1e-4).all()
    assert (table.frac_grad_is_outward_normal > 0.99).all()


def test_curvature_is_bounded(torus):
    _, _, kappa = torus
    assert kappa.shape == (1000,) and (kappa >= 0).all() and (kappa <= 1 / 3 + 1e-6).all()


@pytest.mark.parametrize("name", list(pa.SAMPLERS))
def test_samplers_return_distinct_valid_indices(torus, name):
    pts, _, kappa = torus
    ids = pa.SAMPLERS[name](pts, 32, 0, kappa)
    assert ids.shape == (32,) and len(ids.unique()) == 32 and 0 <= ids.min() and ids.max() < len(pts)
    assert torch.equal(ids, pa.SAMPLERS[name](pts, 32, 0, kappa))      # seeded -> reproducible


def test_fps_covers_better_than_uniform(torus):
    pts, _, kappa = torus
    cov = {s: torch.cdist(pts, pts[pa.SAMPLERS[s](pts, 32, 0, kappa)]).min(1).values.max()
           for s in ("uniform", "fps")}
    assert cov["fps"] < cov["uniform"]


@pytest.mark.parametrize("variant", pa.VARIANT_NAMES)
def test_expert_banks_contract_and_zero_init(torus, variant):
    pts, nrm, kappa = torus
    x, P, N = pts[:64] + 0.01 * torch.randn(64, 3), pts[:16], nrm[:16]
    bank = pa.make_bank(variant, 16, kappa[:16])
    out = bank(x, P, N)
    assert out.shape == (64, 16)
    assert torch.allclose(out, TangentPlaneExperts()(x, P, N), atol=1e-6)   # starts equal to A0
    model = MixtureSDF(bank, DistanceRouter(0.01))
    xg = x.clone().requires_grad_(True)
    grad = torch.autograd.grad(model(xg, P, N).sum(), xg)[0]
    assert torch.isfinite(grad).all()


def test_separable_factors_match_explicit_formula(torus):
    pts, nrm, _ = torus
    x, P, N = pts[:64], pts[:16], nrm[:16]
    a3 = pa.SeparableExperts(16, basis_dim=8)
    torch.nn.init.normal_(a3.c)
    u, b = a3.factors(x, P, N)
    assert u.shape == (64, 12) and b.shape == (16, 12)
    explicit = ((x[:, None] - P[None]) * N[None]).sum(-1) + a3.h(x) @ a3.c.T
    assert torch.allclose(u @ b.T, explicit, atol=1e-5)


def test_with_experts_keeps_queries(torus):
    pts, nrm, _ = torus
    q = pts[:50] + 0.01
    batch = SDFBatch(q, pa.sdf_torus(q)[:, None], pts, nrm, pts[:8], nrm[:8]).validate()
    ids = torch.tensor([3, 7, 11])
    new = pa.with_experts(batch, ids)
    assert torch.equal(new.query_points, batch.query_points)
    assert torch.equal(new.expert_points, pts[ids]) and torch.equal(new.expert_normals, nrm[ids])
