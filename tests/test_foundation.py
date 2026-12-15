import math
import pytest
import torch
from moe_sdf.contracts import SDFBatch
from moe_sdf.data import PipelineConfig, build_batch, sample_queries
from moe_sdf.evaluation import evaluate
from moe_sdf.models import (
    DistanceModulatedRouter,
    DistanceRouter,
    KDTreeRetriever,
    LearnedRouter,
    MixtureSDF,
    SDFMLP,
    SpatialCellRetriever,
    TangentPlaneExperts,
    TopKRouter,
    UniformRouter,
    RetrievedRouter,
    SeparableLinearAttentionSDF,
    aggregate_experts,
)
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


def test_uniform_router_contract():
    weights = UniformRouter()(torch.randn(4, 3), torch.randn(6, 3))
    assert weights.shape == (4, 6)
    assert torch.allclose(weights, torch.full((4, 6), 1 / 6))
    assert torch.allclose(weights.sum(-1), torch.ones(4))


@pytest.mark.parametrize("learnable_modulation", [False, True])
def test_distance_modulated_router_contract_and_gradients(learnable_modulation):
    router = DistanceModulatedRouter(
        feature_dim=8, modulation_strength=0.4,
        learnable_modulation=learnable_modulation,
    )
    queries, expert_points = torch.randn(5, 3), torch.randn(9, 3)
    weights = router(queries, expert_points)

    assert weights.shape == (5, 9)
    assert torch.isfinite(weights).all()
    assert torch.allclose(weights.sum(-1), torch.ones(5))
    (weights * torch.randn_like(weights)).sum().backward()
    assert router.query_projection.weight.grad is not None
    assert router.key_projection.weight.grad is not None
    if learnable_modulation:
        assert router.raw_modulation_strength.grad is not None


@pytest.mark.parametrize("top_m", [4, 8, 16, 32, 64])
def test_topk_router_sparsity_and_normalization(top_m):
    router = TopKRouter(DistanceRouter(), top_m=top_m)
    weights = router(torch.randn(3, 3), torch.randn(64, 3))
    assert weights.shape == (3, 64)
    assert torch.allclose(weights.sum(-1), torch.ones(3))
    assert torch.all((weights > 0).sum(-1) <= top_m)


def test_topk_mixture_matches_selected_dense_reference_and_backpropagates():
    points, normals = sphere_surface(12)
    queries = torch.randn(5, 3, requires_grad=True)
    experts = TangentPlaneExperts()
    dense_router = DistanceRouter(temperature=0.2)
    sparse_router = TopKRouter(DistanceRouter(temperature=0.2), top_m=4)
    model = MixtureSDF(experts, sparse_router)

    dense_weights = dense_router(queries, points)
    selected_weights, selected_indices = torch.topk(dense_weights, 4, dim=-1)
    selected_weights = selected_weights / selected_weights.sum(-1, keepdim=True)
    all_values = experts(queries, points, normals)
    reference = (all_values.gather(1, selected_indices) * selected_weights).sum(-1, keepdim=True)
    prediction = model(queries, points, normals)

    assert torch.allclose(prediction, reference)
    prediction.square().mean().backward()
    assert queries.grad is not None
    assert queries.grad.abs().sum() > 0


def test_topk_router_rejects_invalid_budget():
    with pytest.raises(ValueError, match="top_m"):
        TopKRouter(DistanceRouter(), top_m=0)
    with pytest.raises(ValueError, match="cannot exceed"):
        TopKRouter(DistanceRouter(), top_m=3)(torch.randn(2, 3), torch.randn(2, 3))


@pytest.mark.parametrize("retriever_kind", ["kdtree", "cells"])
def test_retrievers_find_exact_nearest_candidates_and_integrate(retriever_kind):
    points, normals = sphere_surface(40)
    queries = torch.randn(6, 3)
    if retriever_kind == "kdtree":
        retriever = KDTreeRetriever(points)
    else:
        retriever = SpatialCellRetriever(points, cell_size=0.25)
    indices = retriever.retrieve(queries, candidate_count=8)
    reference = torch.cdist(queries, points).topk(8, largest=False).indices
    found_distances = torch.cdist(queries, points).gather(1, indices)
    reference_distances = torch.cdist(queries, points).gather(1, reference)
    assert torch.allclose(found_distances.sort(dim=-1).values,
                          reference_distances.sort(dim=-1).values)

    router = RetrievedRouter(DistanceRouter(), retriever, candidate_count=8)
    model = MixtureSDF(TangentPlaneExperts(), router)
    prediction = model(queries, points, normals)
    weights = router(queries, points)
    assert prediction.shape == (6, 1)
    assert torch.allclose(weights.sum(-1), torch.ones(6))
    assert torch.all((weights > 0).sum(-1) <= 8)


@pytest.mark.parametrize("retriever_kind", ["kdtree", "cells"])
def test_retrieved_router_matches_dense_when_all_experts_are_candidates(retriever_kind):
    points, normals = sphere_surface(16)
    queries = torch.randn(4, 3)
    retriever = (KDTreeRetriever(points) if retriever_kind == "kdtree"
                 else SpatialCellRetriever(points, cell_size=0.2))
    dense = MixtureSDF(TangentPlaneExperts(), DistanceRouter(0.1))
    sparse = MixtureSDF(
        TangentPlaneExperts(), RetrievedRouter(DistanceRouter(0.1), retriever, 16)
    )
    assert torch.allclose(dense(queries, points, normals),
                          sparse(queries, points, normals), atol=1e-6)


def test_spatial_cell_bounded_neighborhood_returns_valid_candidates():
    points, _ = sphere_surface(128)
    queries = torch.randn(12, 3)
    retriever = SpatialCellRetriever(points, cell_size=0.3, search_radius=1)
    indices = retriever.retrieve(queries, candidate_count=8)
    assert indices.shape == (12, 8)
    assert torch.all((indices >= 0) & (indices < len(points)))


@pytest.mark.parametrize("modulation_strength", [0.0, 0.35])
def test_separable_linear_attention_cache_and_query_gradients(modulation_strength):
    points, normals = sphere_surface(32)
    queries = torch.randn(7, 3, requires_grad=True)
    router = LearnedRouter(feature_dim=12, temperature=0.8)
    exact_model = MixtureSDF(TangentPlaneExperts(), router)
    linear_model = SeparableLinearAttentionSDF(
        router, modulation_strength=modulation_strength
    )
    linear_model.build_cache(points, normals)

    approximate = linear_model(queries)
    assert approximate.shape == (7, 1)
    assert torch.isfinite(approximate).all()
    (approximate.square().mean()).backward()
    assert queries.grad is not None
    assert router.query_projection.weight.grad is not None

    if modulation_strength:
        exact_router = DistanceModulatedRouter(
            feature_dim=12, temperature=0.8,
            modulation_strength=modulation_strength,
        )
        exact_router.load_state_dict(router.state_dict(), strict=False)
    else:
        exact_router = router
    exact_output = MixtureSDF(TangentPlaneExperts(), exact_router)(
        queries.detach(), points, normals
    )
    error = (approximate.detach() - exact_output).abs()
    assert torch.isfinite(error).all()
    if modulation_strength:
        q = router.query_projection(queries.detach())
        k = router.key_projection(points)
        direct = q @ k.T / (router.feature_dim**0.5 * router.temperature)
        direct = direct - modulation_strength * torch.cdist(queries.detach(), points).square()
        alpha = (router.feature_dim**0.5 * router.temperature) ** -0.5
        q_aug = torch.cat([
            alpha * q, (2 * modulation_strength) ** 0.5 * queries.detach(),
            torch.ones(queries.shape[0], 1),
        ], dim=-1)
        k_aug = torch.cat([
            alpha * k, (2 * modulation_strength) ** 0.5 * points,
            -modulation_strength * points.square().sum(-1, keepdim=True),
        ], dim=-1)
        augmented = q_aug @ k_aug.T
        # The omitted -lambda*||x||^2 term is constant across experts per query.
        assert torch.allclose(
            torch.softmax(direct, -1), torch.softmax(augmented, -1), atol=1e-6
        )


def test_learned_router_weights_and_projection_gradients():
    router = LearnedRouter(feature_dim=8, temperature=0.7)
    queries = torch.randn(5, 3)
    expert_points = torch.randn(9, 3)

    weights = router(queries, expert_points)

    assert weights.shape == (5, 9)
    assert torch.isfinite(weights).all()
    assert torch.allclose(weights.sum(dim=-1), torch.ones(5))
    (weights * torch.randn_like(weights)).sum().backward()
    assert router.query_projection.weight.grad is not None
    assert router.key_projection.weight.grad is not None


@pytest.mark.parametrize(
    ("queries", "expert_points"),
    [
        (torch.randn(5, 2), torch.randn(9, 3)),
        (torch.randn(5, 3), torch.randn(9, 4)),
        (torch.randn(5, 3, 1), torch.randn(9, 3)),
        (torch.randn(5, 3), torch.randn(9, 3, 1)),
    ],
)
def test_learned_router_rejects_invalid_input_shapes(queries, expert_points):
    with pytest.raises(ValueError):
        LearnedRouter()(queries, expert_points)


def test_mixture_is_swappable():
    points, normals = sphere_surface(10)
    model = MixtureSDF(TangentPlaneExperts(), DistanceRouter())
    assert model(torch.randn(5, 3), points, normals).shape == (5, 1)


def test_learned_router_mixture_shape_and_gradients():
    points, normals = sphere_surface(10)
    model = MixtureSDF(TangentPlaneExperts(), LearnedRouter(feature_dim=8))
    queries = torch.randn(5, 3)

    predictions = model(queries, points, normals)

    assert predictions.shape == (5, 1)
    predictions.square().mean().backward()
    assert model.router.query_projection.weight.grad is not None
    assert model.router.key_projection.weight.grad is not None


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



def test_anchor_kernel_linear_cache_matches_dense_router():
    from moe_sdf.models import AnchorKernelLinearSDF, AnchorKernelRouter
    torch.manual_seed(0)
    points, normals = sphere_surface(40)
    router = AnchorKernelRouter(points[:8], hidden_dim=16, initial_locality=20.0)
    queries = torch.randn(9, 3, requires_grad=True)
    weights = router(queries.detach(), points)
    assert weights.shape == (9, 40)
    assert torch.all(weights >= 0)
    assert torch.allclose(weights.sum(-1), torch.ones(9), atol=1e-5)
    dense = MixtureSDF(TangentPlaneExperts(), router)(queries.detach(), points, normals)
    linear = AnchorKernelLinearSDF(router)
    linear.build_cache(points, normals)
    cached = linear(queries)
    assert cached.shape == (9, 1)
    assert torch.allclose(cached.detach(), dense, atol=1e-5)
    cached.square().mean().backward()
    assert queries.grad is not None and torch.isfinite(queries.grad).all()


def _sphere_reference(count=20_000, seed=0):
    from moe_sdf.evaluation import build_shape_reference
    generator = torch.Generator().manual_seed(seed)
    points = torch.nn.functional.normalize(torch.randn(count, 3, generator=generator), dim=-1)
    return build_shape_reference(points, points.clone(), lambda q: q.norm(dim=-1) - 1.0,
                                 extent=1.1, iou_samples=50_000, seed=seed)


def test_surface_metrics_on_exact_sphere():
    from moe_sdf.evaluation import surface_metrics
    reference = _sphere_reference()
    metrics = surface_metrics(lambda q: q.norm(dim=-1, keepdim=True) - 1.0, reference,
                              resolution=64)
    assert metrics.surface_found
    # 20k random samples on area 4*pi give a sampling floor of ~0.0125.
    assert metrics.chamfer_l1 < 0.015
    assert metrics.hausdorff < 0.05
    assert metrics.normal_consistency > 0.99
    assert metrics.iou > 0.98


def test_surface_metrics_can_save_the_extracted_mesh(tmp_path):
    import trimesh
    from moe_sdf.evaluation import surface_metrics
    reference = _sphere_reference(count=2_000)
    path = tmp_path / "sphere.ply"
    metrics = surface_metrics(lambda q: q.norm(dim=-1, keepdim=True) - 1.0, reference,
                              resolution=32, mesh_path=path)
    mesh = trimesh.load(path)
    assert metrics.surface_found and len(mesh.vertices) == metrics.mesh_vertices
    assert abs(mesh.vertices.__abs__().max() - 1.0) < 0.05
    missing = tmp_path / "missing.ply"
    surface_metrics(lambda q: q.norm(dim=-1, keepdim=True) + 1.0, reference,
                    resolution=16, mesh_path=missing)
    assert not missing.exists()


def test_surface_metrics_detect_wrong_radius_and_missing_surface():
    from moe_sdf.evaluation import surface_metrics
    reference = _sphere_reference()
    shrunk = surface_metrics(lambda q: q.norm(dim=-1, keepdim=True) - 0.8, reference,
                             resolution=48)
    assert abs(shrunk.chamfer_l1 - 0.2) < 0.02
    assert abs(shrunk.iou - 0.512) < 0.02  # (0.8)^3
    empty = surface_metrics(lambda q: torch.ones(len(q), 1), reference, resolution=16)
    assert not empty.surface_found
    assert math.isnan(empty.chamfer_l1) and empty.iou == 0.0


def _make_random_separable(basis_dim=24):
    from moe_sdf.models import SeparableExpertBank

    class RandomSeparableExperts(SeparableExpertBank):
        def __init__(self):
            super().__init__()
            self.basis_dim = basis_dim
            self.query_net = torch.nn.Sequential(torch.nn.Linear(3, 16), torch.nn.Tanh(),
                                                 torch.nn.Linear(16, basis_dim))
            self.code_net = torch.nn.Linear(6, basis_dim)

        def query_basis(self, queries):
            return self.query_net(queries)

        def expert_coefficients(self, expert_points, expert_normals):
            return self.code_net(torch.cat([expert_points, expert_normals], -1))

    return RandomSeparableExperts()


def test_tangent_planes_are_separable_and_match_reference_formula():
    from moe_sdf.models import SeparableExpertBank
    points, normals = sphere_surface(20)
    queries = torch.randn(6, 3)
    experts = TangentPlaneExperts()
    assert isinstance(experts, SeparableExpertBank) and experts.basis_dim == 4
    expected = ((queries[:, None] - points[None]) * normals[None]).sum(-1)
    assert torch.allclose(experts(queries, points, normals), expected, atol=1e-6)
    indices = torch.randint(20, (6, 5))
    assert torch.allclose(experts.forward_selected(queries, points, normals, indices),
                          expected.gather(1, indices), atol=1e-6)


@pytest.mark.parametrize("bank", ["tangent", "random"])
def test_anchor_cache_is_exact_for_any_separable_bank(bank):
    from moe_sdf.models import AnchorKernelLinearSDF, AnchorKernelRouter
    torch.manual_seed(1)
    points, normals = sphere_surface(50)
    experts = TangentPlaneExperts() if bank == "tangent" else _make_random_separable()
    router = AnchorKernelRouter(points[:10], hidden_dim=16, initial_locality=30.0)
    queries = torch.randn(11, 3)
    dense = MixtureSDF(experts, router)(queries, points, normals)
    cached = AnchorKernelLinearSDF(router, experts)
    cached.build_cache(points, normals)
    assert torch.allclose(cached(queries), dense, atol=1e-5)


def test_anchor_cache_rejects_non_separable_experts():
    from moe_sdf.models import AnchorKernelLinearSDF, AnchorKernelRouter, ExpertBank

    class Opaque(ExpertBank):
        def forward(self, queries, expert_points, expert_normals):
            return torch.zeros(len(queries), len(expert_points))

    with pytest.raises(TypeError):
        AnchorKernelLinearSDF(AnchorKernelRouter(torch.randn(4, 3)), Opaque())


@pytest.mark.parametrize("method", ["winding", "floodfill"])
def test_make_watertight_closes_a_holed_sphere(method):
    trimesh = pytest.importorskip("trimesh")
    if method == "winding":
        pytest.importorskip("igl")
    from moe_sdf.watertight import make_watertight
    sphere = trimesh.creation.icosphere(subdivisions=3)
    holed = trimesh.Trimesh(sphere.vertices, sphere.faces[3:], process=False)  # small hole
    assert not holed.is_watertight
    result = make_watertight(holed, resolution=48, surface_samples=50_000, method=method)
    assert result.watertight and result.mesh.is_watertight
    ratio = result.mesh.volume / (4 / 3 * math.pi)
    assert 0.9 < ratio < 1.35  # solid, thickened by the ~1-voxel offset


def test_make_watertight_winding_keeps_solid_with_large_hole():
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("igl")
    from moe_sdf.watertight import make_watertight
    box = trimesh.creation.box()
    open_box = trimesh.Trimesh(box.vertices, box.faces[2:], process=False)  # one side removed
    result = make_watertight(open_box, resolution=48, surface_samples=50_000)
    assert result.watertight
    normalized_solid_volume = (2 / 3 ** 0.5) ** 3
    assert result.mesh.volume > 0.85 * normalized_solid_volume


def test_distance_based_routers_have_finite_second_order_gradients():
    """Eikonal training differentiates through d(weights)/d(query); cdist's
    backward divides by the distance and returned NaN near coincident points."""
    from moe_sdf.models import AnchorKernelRouter, squared_distances
    torch.manual_seed(0)
    points = torch.randn(64, 3)
    queries = torch.cat([points[:40] + 1e-7 * torch.randn(40, 3),
                         torch.randn(24, 3)]).requires_grad_(True)
    assert torch.allclose(squared_distances(queries, points),
                          torch.cdist(queries, points).square(), atol=1e-5)
    routers = [DistanceRouter(0.1), DistanceModulatedRouter(8, 0.1, 1.0, True),
               AnchorKernelRouter(points[:30].clone())]
    for router in routers:
        model = MixtureSDF(TangentPlaneExperts(), router)
        prediction = model(queries, points, torch.nn.functional.normalize(points, dim=-1))
        gradient = torch.autograd.grad(prediction.sum(), queries, create_graph=True)[0]
        loss = (gradient.norm(dim=-1) - 1).square().mean() + prediction.abs().mean()
        parameters = list(router.parameters())
        grads = torch.autograd.grad(loss, [queries] + parameters, allow_unused=True)
        assert all(g is None or torch.isfinite(g).all() for g in grads), type(router).__name__


def test_person_a_separable_experts_are_cached_exactly():
    """Person A's A3 bank, wrapped by FactorizedExperts, keeps the anchor cache exact."""
    import sys
    from pathlib import Path
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    person_a = pytest.importorskip("person_a")
    import torch.nn.functional as F
    from moe_sdf.models import (AnchorKernelLinearSDF, AnchorKernelRouter,
                                FactorizedExperts, SeparableExpertBank)

    torch.manual_seed(0)
    K = 32
    points = F.normalize(torch.randn(K, 3), dim=-1) * 0.5
    normals = F.normalize(points, dim=-1)
    bank = person_a.SeparableExperts(K)
    torch.nn.init.normal_(bank.c, std=0.3)  # non-zero corrections
    experts = FactorizedExperts(bank, K)
    assert isinstance(experts, SeparableExpertBank) and experts.basis_dim == 4 + bank.c.shape[1]
    queries = torch.rand(300, 3) * 2 - 1
    assert torch.allclose(experts(queries, points, normals), bank(queries, points, normals))
    assert torch.allclose(experts(queries, points, normals),
                          experts.query_basis(queries)
                          @ experts.expert_coefficients(points, normals).T, atol=1e-5)
    router = AnchorKernelRouter(torch.randn(64, 3) * 0.5)
    dense = MixtureSDF(experts, router)(queries, points, normals)
    cached = AnchorKernelLinearSDF(router, experts)
    cached.build_cache(points, normals)
    assert torch.allclose(cached(queries), dense, atol=1e-5)


def _import_person_a():
    import sys
    from pathlib import Path
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    return pytest.importorskip("person_a")


def _expert_setup(K=24, seed=0):
    import torch.nn.functional as F
    torch.manual_seed(seed)
    points = F.normalize(torch.randn(K, 3), dim=-1) * 0.5
    return points, F.normalize(points, dim=-1), torch.rand(K) * 0.3


def _perturb(bank):
    with torch.no_grad():  # make the zero-initialised corrections non-zero
        for parameter in bank.parameters():
            parameter.add_(0.1 * torch.randn_like(parameter))
    return bank


@pytest.mark.parametrize("variant", ["a1", "a2", "a3"])
def test_package_expert_banks_match_person_a(variant):
    """moe_sdf.experts reproduces person_a.py exactly and loads its state dicts."""
    person_a = _import_person_a()
    from moe_sdf import experts
    K = 24
    points, normals, curvature = _expert_setup(K)
    original = _perturb({
        "a1": lambda: person_a.IndependentExperts(K),
        "a2": lambda: person_a.SharedConditionalExperts(curvature, hidden=16),
        "a3": lambda: person_a.SeparableExperts(K),
    }[variant]())
    moved = experts.make_bank(variant, K, curvature, a2_hidden=16)
    moved.load_state_dict(original.state_dict())
    queries = torch.rand(50, 3) * 2 - 1
    assert torch.allclose(moved(queries, points, normals), original(queries, points, normals), atol=1e-6)
    if variant == "a3":
        for new, old in zip(moved.factors(queries, points, normals),
                            original.factors(queries, points, normals)):
            assert torch.allclose(new, old)


@pytest.mark.parametrize("variant", ["a1", "a2"])
def test_package_forward_selected_matches_dense(variant):
    """A1/A2 forward_selected equals forward().gather, with finite second-order grads."""
    from moe_sdf import experts
    K, m = 24, 5
    points, normals, curvature = _expert_setup(K)
    bank = _perturb(experts.make_bank(variant, K, curvature, a2_hidden=16))
    queries = (torch.rand(40, 3) * 2 - 1).requires_grad_(True)
    indices = torch.stack([torch.randperm(K)[:m] for _ in range(len(queries))])
    selected = bank.forward_selected(queries, points, normals, indices)
    dense = bank(queries, points, normals).gather(1, indices)
    assert torch.allclose(selected, dense, atol=1e-5)
    gradient = torch.autograd.grad(selected.sum(), queries, create_graph=True)[0]
    gradient.norm(dim=-1).sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in bank.parameters() if p.grad is not None)


def test_package_a3_is_cached_exactly():
    """SeparableExperts is a SeparableExpertBank, so the anchor cache needs no adapter."""
    from moe_sdf import experts
    from moe_sdf.models import AnchorKernelLinearSDF, AnchorKernelRouter, SeparableExpertBank
    K = 32
    points, normals, _ = _expert_setup(K)
    bank = _perturb(experts.SeparableExperts(K))
    assert isinstance(bank, SeparableExpertBank) and bank.basis_dim == 20
    queries = torch.rand(300, 3) * 2 - 1
    router = AnchorKernelRouter(torch.randn(64, 3) * 0.5)
    dense = MixtureSDF(bank, router)(queries, points, normals)
    cached = AnchorKernelLinearSDF(router, bank)
    cached.build_cache(points, normals)
    assert torch.allclose(cached(queries), dense, atol=1e-5)


def test_package_samplers_match_person_a():
    """moe_sdf.sampling reproduces person_a.py's samplers and curvature exactly."""
    person_a = _import_person_a()
    from moe_sdf import sampling
    from moe_sdf.data import select_experts
    import torch.nn.functional as F
    torch.manual_seed(0)
    points = F.normalize(torch.randn(600, 3), dim=-1) * torch.tensor([1.0, 0.6, 0.3])
    curvature = sampling.surface_variation(points)
    assert torch.equal(curvature, person_a.surface_variation(points))
    for name, sampler in sampling.SAMPLERS.items():
        ids = sampler(points, 32, 7, curvature)
        assert torch.equal(ids, person_a.SAMPLERS[name](points, 32, 7, curvature)), name
        assert len(torch.unique(ids)) == 32, name
    reference_ids = select_experts(points, points, 32, torch.Generator().manual_seed(7))[2]
    assert torch.equal(sampling.uniform_sampler(points, 32, 7), reference_ids)
