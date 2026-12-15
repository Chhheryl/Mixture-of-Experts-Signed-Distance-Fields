"""Train/evaluate router variants on analytic spheres or user-supplied watertight meshes."""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import torch
import torch.nn.functional as F

from moe_sdf.data import load_mesh_samples, sample_queries, select_experts
from moe_sdf.evaluation import build_shape_reference, evaluate, surface_metrics
from moe_sdf.models import (
    DistanceModulatedRouter,
    DistanceRouter,
    KDTreeRetriever,
    LearnedRouter,
    MixtureSDF,
    RetrievedRouter,
    SDFMLP,
    SeparableLinearAttentionSDF,
    AnchorKernelLinearSDF,
    AnchorKernelRouter,
    FactorizedExperts,
    SpatialCellRetriever,
    SeparableExpertBank,
    TangentPlaneExperts,
    TopKRouter,
    UniformRouter,
)


# Expert banks selectable with --experts. Each entry builds a bank from the run's
# expert count K and per-expert curvature. A bank that subclasses
# SeparableExpertBank also gets the exact cached anchor-kernel evaluation.
# a1-a3 are Person A's banks from person_a.py at the repo root (README,
# "Person A: work completed"); they start equal to the tangent planes.
def _person_a():
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    import person_a
    return person_a


def _person_a_experts():
    _person_a()
    import person_a_experts
    return person_a_experts


EXPERT_BANKS = {
    "tangent": lambda K, curvature, args: TangentPlaneExperts(),
    # a1/a2 subclasses add forward_selected for top-m / retrieval routers
    # (scripts/person_a_experts.py); forward and parameters are Person A's.
    "a1": lambda K, curvature, args: _person_a_experts().SelectedIndependentExperts(K),
    "a2": lambda K, curvature, args: _person_a_experts().SelectedSharedConditionalExperts(
        curvature, hidden=args.a2_hidden),
    "a3": lambda K, curvature, args: FactorizedExperts(_person_a().SeparableExperts(K), K),
}
NEEDS_CURVATURE = {"a2"}

# Expert placement (--expert-sampler). "reference" is the shared uniform sampler
# in moe_sdf.data.select_experts used by all earlier results; the others are
# Person A's samplers from person_a.SAMPLERS.
EXPERT_SAMPLERS = ("reference", "uniform", "fps", "kmeans", "curvature", "curv_fps")
CURVATURE_SAMPLERS = {"curvature", "curv_fps"}


def sphere_data(surface_count, train_count, validation_count, test_count, seed):
    generator = torch.Generator().manual_seed(seed)
    points = F.normalize(torch.randn(surface_count, 3, generator=generator), dim=-1)
    normals = points.clone()

    def sdf(query):
        return query.norm(dim=-1) - 1.0

    train_q = sample_queries(points, train_count, generator=generator)
    val_q = sample_queries(points, validation_count, generator=generator)
    test_q = sample_queries(points, test_count, generator=generator)
    return points, normals, sdf, train_q, val_q, test_q


def mesh_data(path, surface_count, train_count, validation_count, test_count, seed):
    points, normals, sdf, metadata = load_mesh_samples(path, surface_count, seed)
    generator = torch.Generator().manual_seed(seed + 1)
    train_q = sample_queries(points, train_count, generator=generator)
    val_q = sample_queries(points, validation_count, generator=generator)
    test_q = sample_queries(points, test_count, generator=generator)
    return points, normals, sdf, train_q, val_q, test_q


def balance_penalty(weights):
    """Squared coefficient of variation of mean expert usage; 0 when uniform."""
    usage = weights.mean(0)
    return usage.numel() * usage.square().sum() - 1


def distillation_kl(teacher_weights, student_weights):
    """Mean KL(teacher || student) over a batch of attention rows."""
    tiny = torch.finfo(student_weights.dtype).tiny
    teacher = teacher_weights.detach()
    return (teacher * (teacher.clamp_min(tiny).log()
                       - student_weights.clamp_min(tiny).log())).sum(-1).mean()


def farthest_point_indices(points, count, generator):
    """Greedy farthest-point sampling from a seeded random start."""
    count = min(count, len(points))
    chosen = torch.empty(count, dtype=torch.long)
    chosen[0] = torch.randint(len(points), (1,), generator=generator).item()
    distance = (points - points[chosen[0]]).square().sum(-1)
    for index in range(1, count):
        chosen[index] = distance.argmax()
        distance = torch.minimum(distance, (points - points[chosen[index]]).square().sum(-1))
    return chosen


def train_variant(name, model, prediction_fn, train_q, train_y, val_q, val_y,
                  steps, batch_size, lr, eikonal_weight, eval_interval, seed,
                  balance_fn=None, balance_weight=0.0, distill_fn=None, distill_weight=0.0,
                  expert_lr=None):
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        with torch.no_grad():
            val_mae = (prediction_fn(val_q) - val_y).abs().mean().item()
        return 0.0, [{"step": 0, "train_loss": None, "validation_mae": val_mae}]
    expert_ids = set()
    if expert_lr is not None and hasattr(model, "experts"):
        expert_ids = {id(p) for p in model.experts.parameters() if p.requires_grad}
    groups = [{"params": [p for p in parameters if id(p) not in expert_ids], "lr": lr}]
    if expert_ids:
        groups.append({"params": [p for p in parameters if id(p) in expert_ids], "lr": expert_lr})
    optimizer = torch.optim.Adam([g for g in groups if g["params"]])
    batch_generator = torch.Generator(device=train_q.device).manual_seed(seed + 991)
    model.train()
    start = perf_counter()
    curves = []
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        ids = torch.randint(len(train_q), (min(batch_size, len(train_q)),),
                            device=train_q.device, generator=batch_generator)
        queries = train_q[ids].detach().requires_grad_(eikonal_weight > 0)
        prediction = prediction_fn(queries)
        sdf_loss = F.l1_loss(prediction, train_y[ids])
        if eikonal_weight:
            gradient = torch.autograd.grad(
                prediction, queries, torch.ones_like(prediction), create_graph=True
            )[0]
            eikonal = (gradient.norm(dim=-1) - 1).square().mean()
        else:
            eikonal = sdf_loss.new_zeros(())
        loss = sdf_loss + eikonal_weight * eikonal
        if balance_fn is not None and balance_weight:
            loss = loss + balance_weight * balance_penalty(balance_fn(queries.detach()))
        if distill_fn is not None and distill_weight:
            loss = loss + distill_weight * distill_fn(queries.detach())
        loss.backward()
        optimizer.step()
        if step % eval_interval == 0 or step == 1 or step == steps:
            model.eval()
            with torch.no_grad():
                val_mae = (prediction_fn(val_q) - val_y).abs().mean().item()
            curves.append({"step": step, "train_loss": loss.item(),
                           "validation_mae": val_mae})
            model.train()
    if train_q.is_cuda:
        torch.cuda.synchronize(train_q.device)
    return perf_counter() - start, curves


def append_metrics(rows, dataset, seed, name, model, prediction_fn, test_q, test_y,
                   expert_points, repeats, warmup, training_seconds, peak_memory_bytes):
    record = evaluate(model, prediction_fn, test_q, test_y, timing_repeats=repeats,
                      timing_warmup=warmup)
    weights = None
    if hasattr(model, "router"):
        with torch.no_grad():
            weights = model.router(test_q, expert_points)
    if weights is None:
        entropy, utilization_min, utilization_max, dead_fraction = (None,) * 4
    else:
        safe_weights = weights.clamp_min(torch.finfo(weights.dtype).tiny)
        entropy = (-(weights * safe_weights.log()).sum(-1)).mean().item()
        utilization = weights.mean(0)
        utilization_min = utilization.min().item()
        utilization_max = utilization.max().item()
        dead_fraction = (utilization < 1e-4).float().mean().item()
    retrieval_fallback = getattr(
        getattr(getattr(model, "router", None), "retriever", None),
        "last_fallback_fraction", None
    )
    rows.append({
        "dataset": dataset, "seed": seed, "method": name,
        "training_seconds": training_seconds,
        "peak_cuda_memory_bytes": peak_memory_bytes,
        "attention_entropy": entropy,
        "utilization_min": utilization_min,
        "utilization_max": utilization_max,
        "dead_expert_fraction": dead_fraction,
        "retrieval_fallback_fraction": retrieval_fallback,
        **record.as_dict(),
    })


def tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def source_hashes():
    root = Path(__file__).resolve().parents[1]
    names = ["scripts/train_router_comparisons.py", "src/moe_sdf/models.py",
             "src/moe_sdf/evaluation.py", "src/moe_sdf/data.py", "pyproject.toml",
             "person_a.py", "scripts/person_a_experts.py"]
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in names}


def json_safe(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    return value


def write_run_metadata(path, dataset, seed, args, data, expert_points):
    points, normals, _, train_q, val_q, test_q = data
    config = {
        "dataset": dataset,
        "seed": seed,
        "source_hashes_sha256": source_hashes(),
        "split_hashes_sha256": {
            "train_queries": tensor_hash(train_q),
            "validation_queries": tensor_hash(val_q),
            "test_queries": tensor_hash(test_q),
            "surface_points": tensor_hash(points),
            "surface_normals": tensor_hash(normals),
            "expert_points": tensor_hash(expert_points),
        },
        "settings": json_safe(vars(args)),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    return path


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        if not rows:
            return
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def shape_reference(path, args):
    """Fixed-seed true-surface samples and IoU labels, shared by every method."""
    if path:
        points, normals, sdf, _ = load_mesh_samples(path, args.shape_surface_samples,
                                                    seed=10_000 + args.seed)
    else:
        generator = torch.Generator().manual_seed(10_000 + args.seed)
        points = F.normalize(torch.randn(args.shape_surface_samples, 3,
                                         generator=generator), dim=-1)
        normals = points.clone()
        sdf = lambda query: query.norm(dim=-1) - 1.0
    return build_shape_reference(points, normals, sdf, extent=args.shape_extent,
                                 iou_samples=args.shape_iou_samples,
                                 seed=20_000 + args.seed)


def add_shape_metrics(row, prediction_fn, args, reference, mesh_name=None):
    if reference is None:
        return
    mesh_path = None
    if args.save_meshes is not None and mesh_name is not None:
        args.save_meshes.mkdir(parents=True, exist_ok=True)
        mesh_path = args.save_meshes / f"{mesh_name}.ply"
    metrics = surface_metrics(prediction_fn, reference,
                              resolution=args.shape_resolution,
                              seed=30_000 + args.seed, device=args.device,
                              mesh_path=mesh_path)
    row.update({f"shape_{key}": value for key, value in metrics.as_dict().items()})


def run_dataset(dataset_name, data, args, rows, linear_rows, curve_rows, reference=None):
    points, normals, sdf_fn, train_q, val_q, test_q = data
    train_y = sdf_fn(train_q).reshape(-1, 1)
    val_y = sdf_fn(val_q).reshape(-1, 1)
    test_y = sdf_fn(test_q).reshape(-1, 1)
    expert_count = min(args.expert_count, len(points))
    surface_curvature = None
    if (NEEDS_CURVATURE & set(args.experts)
            or args.expert_sampler in CURVATURE_SAMPLERS):
        surface_curvature = _person_a().surface_variation(points.cpu(),
                                                          k=args.curvature_neighbors)
    if args.expert_sampler == "reference":
        expert_points, expert_normals, expert_ids = select_experts(
            points, normals, expert_count,
            torch.Generator().manual_seed(args.seed + 1000),
        )
    else:
        # Person A's samplers: sampler(points, K, seed, curvature) -> ids [K].
        expert_ids = _person_a().SAMPLERS[args.expert_sampler](
            points.cpu(), expert_count, args.seed + 1000, surface_curvature).long()
        if len(torch.unique(expert_ids)) != expert_count:
            raise RuntimeError(f"{args.expert_sampler} returned duplicate expert indices")
        expert_points, expert_normals = points[expert_ids], normals[expert_ids]
    train_q, val_q, test_q = (x.to(args.device) for x in (train_q, val_q, test_q))
    train_y, val_y, test_y = (x.to(args.device) for x in (train_y, val_y, test_y))
    points, normals = points.to(args.device), normals.to(args.device)
    expert_points, expert_normals = expert_points.to(args.device), expert_normals.to(args.device)
    config_dir = args.output.parent / "run_configs"
    slug = Path(dataset_name).stem if dataset_name != "analytic_sphere" else dataset_name
    run_config_path = write_run_metadata(
        config_dir / f"{slug}_{args.experiment_name}_seed_{args.seed}.json",
        dataset_name, args.seed, args, data, expert_points
    )

    expert_curvature = (None if surface_curvature is None
                        else surface_curvature[expert_ids].to(args.device))

    for expert_name in args.experts:
        make_experts = lambda: EXPERT_BANKS[expert_name](
            len(expert_points), expert_curvature, args)
        for name in args.methods:
            is_global = name.startswith("global_mlp")
            if is_global and expert_name != args.experts[0]:
                continue  # the global MLPs don't use experts; train them once
            row_experts = "none" if is_global else expert_name
            torch.manual_seed(args.seed)
            if torch.device(args.device).type == "cuda":
                torch.cuda.reset_peak_memory_stats(args.device)
            if name == "global_mlp":
                model = SDFMLP().to(args.device)
                prediction_fn = model
            elif name == "global_mlp_small":
                # Parameter-matched to the learned/distance-modulated routers (~200 params).
                model = SDFMLP(hidden_dim=args.small_mlp_hidden).to(args.device)
                prediction_fn = model
            else:
                if name == "uniform":
                    router = UniformRouter()
                elif name == "distance":
                    router = DistanceRouter(temperature=args.temperature)
                elif name == "learned":
                    router = LearnedRouter(feature_dim=args.feature_dim, temperature=args.temperature)
                elif name == "distance_modulated":
                    router = DistanceModulatedRouter(
                        feature_dim=args.feature_dim,
                        temperature=args.temperature,
                        modulation_strength=args.modulation_strength,
                        learnable_modulation=True,
                    )
                elif name in ("anchor_kernel", "anchor_kernel_distill"):
                    anchor_generator = torch.Generator().manual_seed(args.seed + 2000)
                    anchor_count = (max(1, round(args.anchors_per_expert * len(expert_points)))
                                    if args.anchors_per_expert > 0 else args.anchor_count)
                    if args.anchor_init == "experts":
                        # Seed anchors on the expert locations; top up with surface points.
                        extra = max(anchor_count - len(expert_points), 0)
                        extra_ids = torch.randperm(len(points), generator=anchor_generator)[:extra]
                        anchors = torch.cat([expert_points[:anchor_count],
                                             points[extra_ids.to(points.device)]])
                    elif args.anchor_init == "fps":
                        anchor_ids = farthest_point_indices(points.cpu(), anchor_count,
                                                            anchor_generator)
                        anchors = points[anchor_ids.to(points.device)]
                    else:
                        anchor_ids = torch.randperm(len(points), generator=anchor_generator)
                        anchors = points[anchor_ids[:anchor_count].to(points.device)]
                    router = AnchorKernelRouter(anchors,
                                                initial_locality=args.anchor_locality)
                elif name == "top_m_learned":
                    router = TopKRouter(LearnedRouter(feature_dim=args.feature_dim, temperature=args.temperature),
                                        min(args.top_m, len(expert_points)))
                elif name == "kdtree_learned":
                    router = RetrievedRouter(
                        LearnedRouter(feature_dim=args.feature_dim, temperature=args.temperature),
                        KDTreeRetriever(expert_points), min(args.top_m, len(expert_points)),
                    )
                else:
                    router = RetrievedRouter(
                        LearnedRouter(feature_dim=args.feature_dim, temperature=args.temperature),
                        SpatialCellRetriever(expert_points, args.cell_size, search_radius=1),
                        min(args.top_m, len(expert_points)),
                    )
                model = MixtureSDF(make_experts(), router).to(args.device)
                prediction_fn = lambda query, m=model: m(query, expert_points, expert_normals)

            distill_fn, teacher_seconds = None, 0.0
            if name == "anchor_kernel_distill":
                # Teacher: the exact softmax router, trained exactly like "learned".
                torch.manual_seed(args.seed)
                teacher = MixtureSDF(make_experts(),
                                     LearnedRouter(feature_dim=args.feature_dim,
                                                   temperature=args.temperature)).to(args.device)
                teacher_seconds, _ = train_variant(
                    "learned", teacher,
                    lambda query, m=teacher: m(query, expert_points, expert_normals),
                    train_q, train_y, val_q, val_y, args.steps, args.batch_size,
                    args.router_learning_rate, args.eikonal_weight, args.eval_interval, args.seed)
                teacher.eval()
                distill_fn = lambda q, m=model, t=teacher: distillation_kl(
                    t.router(q, expert_points), m.router(q, expert_points))
            training_seconds, curve = train_variant(
                name, model, prediction_fn, train_q, train_y, val_q, val_y,
                args.steps, args.batch_size,
                args.learning_rate if name.startswith("global_mlp")
                else args.method_learning_rates.get(name, args.router_learning_rate),
                args.eikonal_weight,
                args.eval_interval, args.seed,
                balance_fn=(lambda q, m=model: m.router(q, expert_points))
                if name in args.balance_methods else None,
                balance_weight=args.balance_weight,
                distill_fn=distill_fn, distill_weight=args.distill_weight,
                expert_lr=None if is_global else args.expert_learning_rate,
            )
            training_seconds += teacher_seconds
            for item in curve:
                curve_rows.append({"dataset": dataset_name, "seed": args.seed,
                                   "method": name, "experts": row_experts,
                                   "expert_sampler": args.expert_sampler, **item})
            append_metrics(rows, dataset_name, args.seed, name, model,
                           prediction_fn, test_q, test_y, expert_points,
                           args.timing_repeats, args.timing_warmup,
                           training_seconds, None)
            rows[-1]["experts"] = row_experts
            rows[-1]["expert_sampler"] = args.expert_sampler
            rows[-1]["run_config"] = str(run_config_path)
            add_shape_metrics(rows[-1], prediction_fn, args, reference,
                              mesh_name=f"{slug}_{row_experts}_{name}_seed{args.seed}")
            if torch.device(args.device).type == "cuda":
                rows[-1]["peak_cuda_memory_bytes"] = torch.cuda.max_memory_allocated(args.device)

            cacheable = name.startswith("anchor_kernel") and isinstance(model.experts, SeparableExpertBank)
            elu_supported = name == "learned" and isinstance(model.experts, TangentPlaneExperts)
            if cacheable or elu_supported:
                if name == "learned":
                    # Post-hoc elu+1 approximation of a trained softmax router.
                    linear = SeparableLinearAttentionSDF(model.router).to(args.device).eval()
                else:
                    # Exact cached evaluation of the kernel the router was trained with.
                    linear = AnchorKernelLinearSDF(model.router, model.experts)
                    linear = linear.to(args.device).eval()
                cache_start = perf_counter()
                with torch.no_grad():
                    linear.build_cache(expert_points, expert_normals)
                if torch.device(args.device).type == "cuda":
                    torch.cuda.synchronize(args.device)
                cache_build_ms = (perf_counter() - cache_start) * 1000
                exact_fn = lambda query: model(query, expert_points, expert_normals)
                linear_fn = linear
                exact_y = exact_fn(test_q)
                linear_y = linear_fn(test_q)
                record = evaluate(linear, linear_fn, test_q, test_y,
                                  timing_repeats=args.timing_repeats,
                                  timing_warmup=args.timing_warmup)
                linear_rows.append({
                    "dataset": dataset_name, "seed": args.seed,
                    "method": f"{name}_linear_cache",
                    "experts": row_experts,
                    "expert_sampler": args.expert_sampler,
                    "mae": record.mae, "rmse": record.rmse,
                    "eikonal_error": record.eikonal_error,
                    "latency_ms": record.latency_ms,
                    "parameter_count": record.parameter_count,
                    "cache_build_ms": cache_build_ms,
                    "approx_mae_vs_exact": (linear_y - exact_y).abs().mean().item(),
                    "approx_rmse_vs_exact": (linear_y - exact_y).square().mean().sqrt().item(),
                })
                add_shape_metrics(linear_rows[-1], linear_fn, args, reference)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh", type=Path, nargs="*", default=[])
    parser.add_argument("--output", type=Path, default=Path("results/trained_router_comparison.csv"))
    parser.add_argument("--experiment-name", default="router_comparison")
    # spatial_cells_learned is still available but not a default: it costs
    # 0.5-1.3 s per call (results/timing/latency_idle.csv); kdtree_learned
    # gives the same candidates.
    parser.add_argument("--methods", nargs="+", default=[
        "global_mlp", "global_mlp_small", "uniform", "distance", "learned",
        "distance_modulated", "anchor_kernel", "top_m_learned", "kdtree_learned",
    ])
    parser.add_argument("--linear-output", type=Path,
                        default=Path("results/trained_linear_attention.csv"))
    parser.add_argument("--curves-output", type=Path,
                        default=Path("results/training_curves.csv"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3e-3,
                        help="Adam learning rate for the global MLP baseline")
    parser.add_argument("--router-learning-rate", type=float, default=1e-2,
                        help="Adam learning rate for router parameters")
    parser.add_argument("--method-learning-rates", nargs="*", default=["distance_modulated=3e-2"],
                        help="per-method router learning rates, as name=value; defaults "
                             "come from validation tuning at 10k steps (results/tuning/)")
    parser.add_argument("--eikonal-weight", type=float, default=0.1)
    parser.add_argument("--surface-count", type=int, default=2048)
    parser.add_argument("--train-count", type=int, default=4096)
    parser.add_argument("--test-count", type=int, default=1024)
    parser.add_argument("--validation-count", type=int, default=1024)
    parser.add_argument("--expert-count", type=int, default=64)
    parser.add_argument("--top-m", type=int, default=16)
    parser.add_argument("--feature-dim", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--modulation-strength", type=float, default=1.0)
    parser.add_argument("--anchor-count", type=int, default=256)
    parser.add_argument("--anchor-init", choices=["surface", "experts", "fps"], default="surface")
    parser.add_argument("--anchors-per-expert", type=float, default=0.0,
                        help="if > 0, set R = round(ratio * K) instead of --anchor-count")
    parser.add_argument("--distill-weight", type=float, default=1.0,
                        help="KL weight for anchor_kernel_distill")
    parser.add_argument("--balance-weight", type=float, default=0.1,
                        help="weight of the expert-usage load-balancing penalty")
    parser.add_argument("--balance-methods", nargs="*",
                        default=["anchor_kernel", "anchor_kernel_distill"])
    parser.add_argument("--anchor-locality", type=float, default=50.0)
    parser.add_argument("--cell-size", type=float, default=0.15)
    parser.add_argument("--timing-repeats", type=int, default=5)
    parser.add_argument("--timing-warmup", type=int, default=5)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--small-mlp-hidden", type=int, default=8,
                        help="hidden width of global_mlp_small (8 gives 185 parameters)")
    parser.add_argument("--experts", nargs="+", choices=sorted(EXPERT_BANKS),
                        default=["tangent"],
                        help="expert banks to pair with every router: tangent planes, or "
                             "Person A's a1 (independent MLPs), a2 (shared conditional MLP), "
                             "a3 (separable; also evaluated with the exact cache)")
    parser.add_argument("--expert-sampler", choices=EXPERT_SAMPLERS, default="reference",
                        help="how expert points are chosen from the surface samples: the "
                             "shared reference sampler (uniform, default), or Person A's "
                             "uniform / fps / kmeans / curvature / curv_fps")
    parser.add_argument("--expert-learning-rate", type=float, default=None,
                        help="learning rate for expert-bank parameters (default: the router's)")
    parser.add_argument("--a2-hidden", type=int, default=32,
                        help="width of the a2 shared MLP (Person A used 32 on CPU)")
    parser.add_argument("--curvature-neighbors", type=int, default=16,
                        help="k for the surface-variation curvature fed to a2")
    parser.add_argument("--shape-metrics", action="store_true",
                        help="add marching-cubes Chamfer/Hausdorff/normal/IoU metrics")
    parser.add_argument("--shape-resolution", type=int, default=128)
    parser.add_argument("--save-meshes", type=Path, default=None,
                        help="with --shape-metrics, also write each reconstructed surface "
                             "as <mesh>_<experts>_<method>_seed<s>.ply into this directory")
    parser.add_argument("--shape-surface-samples", type=int, default=30_000)
    parser.add_argument("--shape-iou-samples", type=int, default=100_000)
    parser.add_argument("--shape-extent", type=float, default=1.1)
    args = parser.parse_args()
    args.method_learning_rates = {
        key: float(value) for key, value in
        (item.split("=", 1) for item in args.method_learning_rates)
    }
    rows, linear_rows, curve_rows = [], [], []
    paths = args.mesh or [None]
    for path in paths:
        dataset_name = str(path) if path else "analytic_sphere"
        for seed in args.seeds:
            args.seed = seed
            if path:
                data = mesh_data(path, args.surface_count, args.train_count,
                                 args.validation_count, args.test_count, seed)
            else:
                data = sphere_data(args.surface_count, args.train_count,
                                   args.validation_count, args.test_count, seed)
            reference = shape_reference(path, args) if args.shape_metrics else None
            run_dataset(dataset_name, data, args, rows, linear_rows, curve_rows, reference)
    write_rows(args.output, rows)
    write_rows(args.linear_output, linear_rows)
    write_rows(args.curves_output, curve_rows)
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL
        ).strip())
    except (OSError, subprocess.CalledProcessError):
        commit = None
        dirty = None
    metadata = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "device": args.device,
        "git_commit": commit,
        "git_worktree_dirty": dirty,
        "source_hashes_sha256": source_hashes(),
        "settings": json_safe(vars(args)),
    }
    metadata_text = json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    metadata_paths = [args.output.with_suffix(".metadata.json"),
                      args.linear_output.with_suffix(".metadata.json"),
                      args.curves_output.with_suffix(".metadata.json")]
    for metadata_path in metadata_paths:
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.write_text(metadata_text)
    print(f"Wrote {args.output}")
    print(f"Wrote {args.linear_output}")
    print(f"Wrote {args.curves_output}")
    print(f"Wrote {metadata_path}")


if __name__ == "__main__":
    main()
