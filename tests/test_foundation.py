import math
import pytest
import torch
from moe_sdf.contracts import SDFBatch
from moe_sdf.data import PipelineConfig, build_batch, sample_queries
from moe_sdf.evaluation import evaluate
from moe_sdf.models import DistanceRouter, MixtureSDF, SDFMLP, TangentPlaneExperts, aggregate_experts
from moe_sdf.training import sdf_eikonal_loss


def sphere_surface(count=256):
    points = torch.randn(count, 3, generator=torch.Generator().manual_seed(7))
    points = points / points.norm(dim=-1, keepdim=True)
    return points, points.clone()


def sphere_sdf(points):
    return points.norm(dim=-1) - 1


def test_seeded_query_mix():
    points, _ = sphere_surface()
    a = sample_queries(points, 100, generator=torch.Generator().manual_seed(3))
    b = sample_queries(points, 100, generator=torch.Generator().manual_seed(3))
    assert a.shape == (100, 3) and torch.equal(a, b)


def test_pipeline_contract():
    points, normals = sphere_surface()
    config = PipelineConfig(surface_samples=256, query_samples=80, expert_count=16, seed=2)
    batch = build_batch(points, normals, sphere_sdf, config)
    assert batch.signed_distances.shape == (80, 1)
    assert batch.expert_points.shape == (16, 3)


def test_contract_rejects_shape_drift():
    points, normals = sphere_surface(8)
    with pytest.raises(ValueError, match="signed_distances"):
        SDFBatch(points, torch.zeros(8), points, normals, points, normals).validate()


def test_baseline_shape_and_architecture():
    model = SDFMLP()
    assert model(torch.randn(11, 3)).shape == (11, 1)
    assert sum(isinstance(x, torch.nn.Linear) for x in model.network) == 4


def test_router_expert_aggregator_contracts():
    points, normals = sphere_surface(12)
    queries = torch.randn(7, 3)
    weights = DistanceRouter(.2)(queries, points)
    values = TangentPlaneExperts()(queries, points, normals)
    assert weights.shape == values.shape == (7, 12)
    assert torch.allclose(weights.sum(-1), torch.ones(7))
    assert aggregate_experts(values, weights).shape == (7, 1)


def test_mixture_is_swappable():
    points, normals = sphere_surface(10)
    model = MixtureSDF(TangentPlaneExperts(), DistanceRouter())
    assert model(torch.randn(5, 3), points, normals).shape == (5, 1)


def test_analytic_sphere_eikonal():
    queries = torch.randn(32, 3)
    targets = sphere_sdf(queries).unsqueeze(-1)
    total, sdf, eikonal = sdf_eikonal_loss(lambda x: sphere_sdf(x).unsqueeze(-1),
                                            queries, targets, 1.)
    assert total.item() < 1e-10 and sdf.item() < 1e-10 and eikonal.item() < 1e-10


def test_shared_evaluator():
    queries = torch.randn(20, 3)
    targets = sphere_sdf(queries).unsqueeze(-1)
    record = evaluate(torch.nn.Identity(), lambda x: sphere_sdf(x).unsqueeze(-1),
                      queries, targets, 2)
    assert math.isclose(record.mae, 0., abs_tol=1e-8)
    assert record.parameter_count == 0

