from dataclasses import asdict, dataclass
from statistics import median
from time import perf_counter
import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class MetricRecord:
    mae: float
    rmse: float
    eikonal_error: float
    latency_ms: float
    parameter_count: int
    latency_median_ms: float
    latency_p95_ms: float

    def as_dict(self):
        return asdict(self)


def evaluate(model: nn.Module, prediction_fn, queries: Tensor, targets: Tensor,
             timing_repeats: int = 10, timing_warmup: int = 5) -> MetricRecord:
    if timing_repeats < 1 or timing_warmup < 0:
        raise ValueError("timing_repeats must be positive and timing_warmup nonnegative")
    model.eval()
    x = queries.detach().requires_grad_(True)
    predictions = prediction_fn(x)
    errors = predictions - targets
    gradient = torch.autograd.grad(predictions, x, torch.ones_like(predictions))[0]
    eikonal = (gradient.norm(dim=-1) - 1).abs().mean()
    detached = queries.detach()
    with torch.inference_mode():
        for _ in range(timing_warmup):
            prediction_fn(detached)
        latencies = []
        for _ in range(timing_repeats):
            if detached.is_cuda:
                torch.cuda.synchronize(detached.device)
            start = perf_counter()
            prediction_fn(detached)
            if detached.is_cuda:
                torch.cuda.synchronize(detached.device)
            latencies.append((perf_counter() - start) * 1000)
    ordered = sorted(latencies)
    p95 = ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]
    return MetricRecord(
        errors.abs().mean().item(), errors.square().mean().sqrt().item(),
        eikonal.item(), sum(latencies) / len(latencies),
        sum(p.numel() for p in model.parameters()), median(latencies), p95,
    )



@dataclass(frozen=True)
class ShapeReference:
    """Ground truth for surface metrics, computed once per shape and reused.

    ``surface_points``/``surface_normals``: ``[N, 3]`` samples of the true surface.
    ``iou_points``: ``[M, 3]`` uniform samples in the padded surface bounding box;
    ``iou_inside``: ``[M]`` booleans, true where the reference SDF is negative.
    """
    surface_points: Tensor
    surface_normals: Tensor
    iou_points: Tensor
    iou_inside: Tensor
    extent: float


@dataclass(frozen=True)
class ShapeMetrics:
    chamfer_l1: float
    chamfer_l2: float
    hausdorff: float
    normal_consistency: float
    iou: float
    surface_found: bool
    mesh_vertices: int
    extraction_seconds: float

    def as_dict(self):
        return asdict(self)


def build_shape_reference(surface_points: Tensor, surface_normals: Tensor, sdf_fn,
                          extent: float = 1.1, iou_samples: int = 100_000,
                          seed: int = 0, chunk_size: int = 4096) -> ShapeReference:
    """Sample uniform IoU points and label them with the reference SDF (< 0 inside).

    Labels are computed in chunks because mesh distance queries (Trimesh) refuse
    very large batches.
    """
    generator = torch.Generator().manual_seed(seed)
    # Uniform samples in the shape's bounding box (padded by 5% per axis, clipped
    # to the grid extent), so IoU stays informative for thin shapes.
    low, high = surface_points.amin(0).cpu().float(), surface_points.amax(0).cpu().float()
    pad = 0.05 * (high - low).clamp_min(1e-3)
    low, high = (low - pad).clamp_min(-extent), (high + pad).clamp_max(extent)
    iou_points = low + torch.rand(iou_samples, 3, generator=generator) * (high - low)
    inside = torch.cat([sdf_fn(iou_points[start:start + chunk_size]).reshape(-1) < 0
                        for start in range(0, iou_samples, chunk_size)])
    return ShapeReference(surface_points.detach().cpu().float(),
                          surface_normals.detach().cpu().float(),
                          iou_points, inside.cpu(), float(extent))


def _predict_chunked(prediction_fn, points: Tensor, chunk_size: int, device) -> Tensor:
    outputs = []
    with torch.no_grad():
        for start in range(0, len(points), chunk_size):
            batch = points[start:start + chunk_size].to(device)
            outputs.append(prediction_fn(batch).reshape(-1).detach().cpu())
    return torch.cat(outputs)


def surface_metrics(prediction_fn, reference: ShapeReference, resolution: int = 128,
                    surface_samples: int | None = None, chunk_size: int = 65_536,
                    seed: int = 0, device="cpu", mesh_path=None) -> ShapeMetrics:
    """Marching-cubes surface metrics for a negative-inside SDF predictor.

    If ``mesh_path`` is given, the extracted surface is also written there (any
    format trimesh can export, e.g. ``.ply``); nothing is written if no surface
    is found.

    Extracts the zero level set on a ``resolution^3`` grid over the reference box,
    samples as many points as the reference holds, and reports symmetric
    Chamfer-L1 (mean distance), Chamfer-L2 (mean squared distance), Hausdorff,
    normal consistency (mean absolute cosine to nearest-neighbor normals, both
    directions) and volumetric IoU. If no zero crossing exists, distances are NaN
    and ``surface_found`` is false; IoU is still reported.

    Chamfer distances include a sampling floor of roughly
    ``0.5 / sqrt(N / area)`` (about 0.0125 for 20k points on the unit sphere), so
    compare methods only at the same ``surface_samples`` and reference.
    """
    import numpy as np
    from scipy.spatial import cKDTree
    from skimage.measure import marching_cubes
    import trimesh

    if resolution < 2:
        raise ValueError("resolution must be at least 2")
    start = perf_counter()
    extent = reference.extent
    axis = torch.linspace(-extent, extent, resolution)
    grid = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
    values = _predict_chunked(prediction_fn, grid, chunk_size, device)
    volume = values.reshape(resolution, resolution, resolution).numpy()

    predicted_inside = _predict_chunked(prediction_fn, reference.iou_points,
                                        chunk_size, device) < 0
    union = (predicted_inside | reference.iou_inside).sum().item()
    intersection = (predicted_inside & reference.iou_inside).sum().item()
    iou = intersection / union if union else float("nan")

    nan = float("nan")
    if not np.isfinite(volume).all() or volume.min() >= 0 or volume.max() <= 0:
        return ShapeMetrics(nan, nan, nan, nan, iou, False, 0, perf_counter() - start)
    spacing = 2 * extent / (resolution - 1)
    vertices, faces, _, _ = marching_cubes(volume, level=0.0, spacing=(spacing,) * 3,
                                           gradient_direction="ascent")
    vertices = vertices - extent
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    if mesh_path is not None and len(mesh.faces):
        mesh.export(mesh_path)
    if len(mesh.faces) == 0 or mesh.area <= 0:
        return ShapeMetrics(nan, nan, nan, nan, iou, False, len(vertices),
                            perf_counter() - start)
    count = surface_samples or len(reference.surface_points)
    predicted_points, face_ids = trimesh.sample.sample_surface(
        mesh, count, seed=np.random.default_rng(seed))
    predicted_normals = mesh.face_normals[face_ids]

    reference_points = reference.surface_points.numpy()
    reference_normals = reference.surface_normals.numpy()
    to_reference, reference_ids = cKDTree(reference_points).query(predicted_points)
    to_prediction, predicted_ids = cKDTree(predicted_points).query(reference_points)
    chamfer_l1 = 0.5 * (to_reference.mean() + to_prediction.mean())
    chamfer_l2 = 0.5 * ((to_reference ** 2).mean() + (to_prediction ** 2).mean())
    hausdorff = max(to_reference.max(), to_prediction.max())
    consistency = 0.5 * (
        np.abs((predicted_normals * reference_normals[reference_ids]).sum(-1)).mean()
        + np.abs((reference_normals * predicted_normals[predicted_ids]).sum(-1)).mean()
    )
    return ShapeMetrics(float(chamfer_l1), float(chamfer_l2), float(hausdorff),
                        float(consistency), iou, True, len(vertices),
                        perf_counter() - start)
