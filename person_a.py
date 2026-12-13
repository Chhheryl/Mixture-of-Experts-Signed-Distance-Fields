"""
person_a.py — Person A's contribution to Project 2 (Mixture-of-Experts SDFs)
============================================================================

Curated from ``Part_A.ipynb``. This module collects every reusable method that
Person A wrote in the notebook so it can be combined with Person B's work
(routers, sparse routing, linear attention, integrated models E3-E7) into the
final combined model.

Where Person A sits in the project (research plan §1, §7)
---------------------------------------------------------
The handout's model replaces a single global SDF network ``MLP(x) ≈ dist(x, S)``
with a mixture of K local experts placed at surface points p_j:

    f(x) = Σ_j a(x, j) · ( n_j^T (x - p_j)  +  MLP_j(x) )
                          └ tangent plane ┘   └ learned correction ┘

*"A owns what experts represent and where they are placed. B owns how experts
are selected, weighted, aggregated, and timed."*  So Person A owns:

  * the bracketed **expert value** (this file's ``ExpertBank`` subclasses A0-A3),
  * the choice of **expert positions {p_j}** (this file's samplers), and
  * the shared **foundation**: mesh pipeline, labels, stage-0 tests, the global
    MLP baseline (E0), and the evaluation / training helpers used for every model.

Person A's hypotheses
---------------------
  * **H1** — does local geometry improve SDF prediction over a global MLP?
  * **H2** — does representative sampling improve reconstruction at fixed K?
  * **H3** — do nonlinear corrections improve first-order experts?

Layout of this file (mirrors the notebook sections)
---------------------------------------------------
  0. Imports, package bootstrap, paths and device
  1. Stage 0: analytic sphere / box / torus SDFs and checks       (notebook §3)
  2. Meshing (Marching Cubes) and surface metrics                 (notebook §3.3)
  3. Mesh-to-training pipeline: normals check, frozen splits      (notebook §4)
  4. Training / evaluation / logging helpers                      (notebook §5)
  5. E0 regular-SDF baseline runner                               (notebook §6)
  6. ShapeNet / Thingi10K preprocessing                           (notebook §8)
  7. Week-1 exit checklist                                        (notebook §9)
  8. Per-point curvature (surface variation)                      (notebook §10)
  9. A1 expert samplers                                           (notebook §11)
 10. Sampling study: coverage + downstream error (H2)             (notebook §12)
 11. A2 expert family: A0 / A1 / A2 / A3 expert banks             (notebook §13)
 12. Expert ablation (H1, H3)                                     (notebook §14)
 13. Error analysis by curvature and coverage                     (notebook §15)
 14. Visualization helper
 15. Smoke test (``python person_a.py``)

Hand-off notes for Person B (plan §9, §10)
------------------------------------------
  * Samplers return indices; ``with_experts(batch, ids)`` installs them into a
    batch, so any sampler can feed any router without changing the contract.
  * ``SharedConditionalExperts`` (A2) receives per-expert curvature in its
    constructor, so the frozen ``ExpertBank.forward(queries, P, N)`` signature
    is unchanged.
  * ``SeparableExperts.factors(x, P, N)`` (A3) returns ``u [B, 4+D]`` and
    ``b [K, 4+D]`` with f_j(x) = u(x)^T b_j. Person B's linear-attention cache is
    S = Σ_j φ(k_j) b_j^T and must be rebuilt whenever the coefficients c_j change.
  * The router used throughout Person A's experiments is always Person B's fixed
    reference ``DistanceRouter`` (plan §7: "Person A can proceed with
    geometry-only experts + fixed distance weights"). Results are therefore a
    *lower bound* on what the experts can do with a learned router.

Nothing here edits the shared files (contracts.py, data.py, models.py,
training.py, evaluation.py). Functions marked **[proposal for shared code]**
probably belong in a shared file and should be agreed with Person B.
"""

from __future__ import annotations

# =============================================================================
# 0. Imports, package bootstrap, paths and device
# =============================================================================
import dataclasses
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import trimesh
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

# --- Package bootstrap -------------------------------------------------------
# In the team repo the shared files live in ``src/moe_sdf/`` and import each
# other with relative imports (e.g. ``from .contracts import SDFBatch``), which
# only works inside a package. In the course folder ("IEOR 4540", which has a
# space in its name and so can't be a package name) the files sit loose next to
# this one. If ``moe_sdf`` isn't importable, register *this* folder as a package
# called ``moe_sdf`` without moving or editing anything — the same trick the
# notebook uses. Either way the imports below are identical to the README's.
_HERE = Path(__file__).resolve().parent
if "moe_sdf" not in sys.modules and importlib.util.find_spec("moe_sdf") is None:
    if (_HERE / "src" / "moe_sdf" / "contracts.py").exists():          # repo root, not pip-installed
        sys.path.insert(0, str(_HERE / "src"))
    elif (_HERE / "contracts.py").exists():
        _spec = importlib.util.spec_from_file_location(
            "moe_sdf", _HERE / "__init__.py", submodule_search_locations=[str(_HERE)])
        _pkg = importlib.util.module_from_spec(_spec)
        sys.modules["moe_sdf"] = _pkg
        _spec.loader.exec_module(_pkg)

from moe_sdf.contracts import SDFBatch  # noqa: E402
from moe_sdf.data import PipelineConfig, build_batch, load_mesh_samples  # noqa: E402
from moe_sdf.models import (  # noqa: E402
    DistanceRouter, ExpertBank, MixtureSDF, SDFMLP, TangentPlaneExperts)
from moe_sdf.training import Trainer  # noqa: E402
from moe_sdf.evaluation import evaluate  # noqa: E402

# --- Device ------------------------------------------------------------------
# CUDA if present, otherwise CPU. Apple MPS is skipped on purpose: the Eikonal
# loss needs second derivatives, and CPU timings are easier to compare.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Paths -------------------------------------------------------------------
# ``data/`` holds meshes and cached splits; ``runs/`` holds checkpoints, JSON run
# records and CSV result tables. Folders are created lazily (on first write),
# so importing this module has no side effects on disk.
DATA_DIR = _HERE / "data"
RUNS_DIR = _HERE / "runs"
MESH_DIR = DATA_DIR / "meshes"
PROCESSED_DIR = DATA_DIR / "processed"
REPAIR_DIR = DATA_DIR / "repaired"


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


# --- Frozen / proposed settings ---------------------------------------------
L_SURFACE = 20_000                                   # surface samples per object (frozen spec)
SPLIT_SIZES = {"train": 100_000, "val": 10_000, "test": 20_000}   # plan §2 (proposed)
SPLIT_SEEDS = {"train": 0, "val": 1, "test": 2}      # frozen: never change for a dataset version
REFERENCE_K = 64                                     # K for the reference (uniform) expert set
GRID_EXTENT = 1.1                                    # Marching Cubes grid covers [-1.1, 1.1]^3
NEAR_SURFACE = 0.02                                  # |true sdf| < 0.02 defines the near-surface stratum
BETA = 100.0                                         # Softplus sharpness, same as SDFMLP
A2_HIDDEN = 32                                       # plan proposes 64; 32 keeps CPU training reasonable

# E0 baseline configuration. Every MoE variant must be trained with this same
# ``fit`` call (same steps, batch, lr, Eikonal weight, cached splits) so that
# comparisons are fair (plan §2: "Do not introduce Eikonal regularization in
# only one side of a comparison").
BASELINE_CFG = dict(model="SDFMLP", hidden_dim=128, hidden_layers=3, beta=100.0,
                    steps=2000, batch_size=8192, lr=1e-3, eikonal_weight=0.1,
                    eval_every=200, seed=0)
TRAIN_KEYS = ("steps", "batch_size", "lr", "eikonal_weight", "eval_every")


# =============================================================================
# 1. Stage 0: analytic sphere / box / torus  (plan §2, "staged validation")
# =============================================================================
# Stage 0 is: "Verify signs, gradients, local tangent approximations, and
# meshing." These three shapes have closed-form SDFs, so every later number
# (labels, meshes, baselines) can be checked against exact ground truth.
# They test complementary things:
#   * sphere — constant curvature; placed off-origin on purpose to test centering;
#   * box    — flat faces with sharp edges: the tangent plane is exact on faces
#              but fails at edges;
#   * torus  — negative (saddle) curvature on its inner ring and not simply
#              connected, which catches inside/outside bugs (the hole is OUTSIDE).
# All SDFs are in ORIGINAL (unnormalized) coordinates, take [N,3] and return [N],
# and follow the project convention: negative inside, positive outside.

SPHERE = dict(center=torch.tensor([0.2, 0.0, 0.0]), radius=0.8)
BOX = dict(half=torch.tensor([0.8, 0.5, 0.3]))
TORUS = dict(R=0.6, r=0.25)


def sdf_sphere(x, center=SPHERE["center"], radius=SPHERE["radius"]):
    """Exact SDF of a sphere: f(x) = ||x - c|| - r."""
    return (x - center.to(x)).norm(dim=-1) - radius


def sdf_box(x, half=BOX["half"]):
    """Exact SDF of an axis-aligned box with half-extents b.

    q = |x| - b;  f(x) = ||max(q, 0)|| + min(max_i q_i, 0).
    The first term is the outside distance, the second the (negative) inside one.
    """
    q = x.abs() - half.to(x)
    return q.clamp_min(0).norm(dim=-1) + q.amax(-1).clamp_max(0)


def sdf_torus(x, R=TORUS["R"], r=TORUS["r"]):
    """Exact SDF of a torus about the z axis: f(x) = ||(sqrt(x²+y²) - R, z)|| - r."""
    ring = torch.stack([x[:, :2].norm(dim=-1) - R, x[:, 2]], -1)
    return ring.norm(dim=-1) - r


ANALYTIC = {"sphere": sdf_sphere, "box": sdf_box, "torus": sdf_torus}

# Known inside/outside points for the sign test (torus: the centre hole is outside).
INSIDE_PT = {"sphere": [0.2, 0, 0], "box": [0, 0, 0], "torus": [0.6, 0, 0]}
OUTSIDE_PT = {"sphere": [1.5, 0, 0], "box": [0, 0, 0.9], "torus": [0, 0, 0]}


def fd_grad(f, x, h=1e-3):
    """Central finite-difference gradient of f: [N,3] -> [N].

    Why not autograd? *Exactly on* the box surface autograd returns a ZERO
    gradient, because the derivatives of ``clamp``/``max`` are degenerate at 0.
    Finite differences handle kinks and surfaces correctly. The same trap applies
    to any target built from min/max (including the handout's non-differentiable
    min_i dist(x, s_i) objective), so surface normals of analytic shapes are
    always computed this way.
    """
    e = torch.eye(3, dtype=x.dtype) * h
    return torch.stack([(f(x + e[i]) - f(x - e[i])) / (2 * h) for i in range(3)], -1)


def stage0_sign_gradient_checks(analytic=ANALYTIC, n=5000, seed=0):
    """Stage-0 test 1: signs and gradients of the analytic SDFs.

    For each shape checks:
      * **sign** — a point known to be inside is negative; one known to be
        outside is positive;
      * **Eikonal** — ||∇f|| = 1 at random points (a true distance function
        satisfies the Eikonal equation; the box is exact except on its
        measure-zero medial set);
      * **gradient = outward normal** — project random points onto the surface
        with x - f(x)∇f(x) and check that stepping along ∇f there goes outside
        and stepping against it goes inside.

    Returns a DataFrame indexed by shape.
    """
    torch.manual_seed(seed)
    rows = []
    for name, f in analytic.items():
        x = (torch.rand(n, 3) * 2.4 - 1.2).requires_grad_(True)
        g = torch.autograd.grad(f(x).sum(), x)[0]
        eik_dev = (g.norm(dim=-1) - 1).abs()
        with torch.no_grad():                                  # one Newton projection onto f = 0
            s = x - f(x)[:, None] * g
        gs = F.normalize(fd_grad(f, s), dim=-1)
        eps = 1e-3
        outward = ((f(s + eps * gs) > 0) & (f(s - eps * gs) < 0)).float().mean()
        rows.append(dict(shape=name,
                         inside_sdf=f(torch.tensor([INSIDE_PT[name]], dtype=torch.float32)).item(),
                         outside_sdf=f(torch.tensor([OUTSIDE_PT[name]], dtype=torch.float32)).item(),
                         max_eikonal_dev=eik_dev.max().item(),
                         frac_grad_is_outward_normal=outward.item()))
    return pd.DataFrame(rows).set_index("shape")


def analytic_surface_samples(f, n, seed=0, newton_steps=30):
    """Sample n points on the zero level set of an analytic SDF, with normals.

    Random points are projected onto the surface with Newton steps
    x <- x - f(x)∇f(x) (exact for a true SDF away from the medial axis). Normals
    use finite differences (see ``fd_grad``). Returns (points [n,3], normals [n,3]).
    """
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 3, generator=g) * 0.6
    for _ in range(newton_steps):
        x = x.detach().requires_grad_(True)
        val = f(x)
        grad = torch.autograd.grad(val.sum(), x)[0]
        x = x - val[:, None] * grad
    x = x.detach()
    nrm = F.normalize(fd_grad(f, x), dim=-1)
    return x, nrm


def tangent_plane_error_curve(analytic=ANALYTIC, radii=None, n=4000, seed=0):
    """Stage-0 test 2: how good is the first-order (tangent-plane) approximation?

    This tests the foundation of the handout's expert term. For a surface point p
    with normal n and a query x = p + δ, Taylor's theorem gives

        f(x) = n^T (x - p) + ½ δ^T ∇²f(p) δ + O(||δ||³),

    so the tangent-plane error should grow QUADRATICALLY with ||δ|| (slope ≈ 2
    on a log-log plot), scaled by curvature — except on a flat face, where it is
    ≈ 0 until x reaches an edge. This is exactly the error the learned
    corrections MLP_j must fix (H3), and why expert *placement* matters (H2): a
    query far from every expert is badly served by every tangent plane.

    Returns a DataFrame with columns (shape, radius, median_abs_error).
    """
    radii = torch.logspace(-3, -0.5, 12) if radii is None else torch.as_tensor(radii)
    torch.manual_seed(seed)
    rows = []
    for name, f in analytic.items():
        p, nrm = analytic_surface_samples(f, n, seed=seed)
        for rad in radii:
            u = F.normalize(torch.randn_like(p), dim=-1)
            x = p + rad * u
            err = ((x - p) * nrm).sum(-1).sub(f(x)).abs().median().item()
            rows.append(dict(shape=name, radius=float(rad), median_abs_error=err))
    return pd.DataFrame(rows)


# =============================================================================
# 2. Meshing (pipeline step 8) and surface metrics  (plan §2, §6)
# =============================================================================
# Surface metrics need a mesh, which we get by running Marching Cubes on a grid
# of SDF values and extracting the 0-level set. Running it on the *exact*
# analytic SDFs first tests the meshing/metric code on its own and sets a
# resolution FLOOR: a trained network can't score better than this at the same
# grid resolution.

@torch.no_grad()
def extract_mesh(fn, res=128, extent=GRID_EXTENT, chunk=65_536, device="cpu"):
    """Marching Cubes on fn: [N,3] -> [N] or [N,1] over a res³ grid on [-extent, extent]³.

    The grid is evaluated in chunks (to bound memory). Returns a
    ``trimesh.Trimesh`` or ``None`` if fn has no zero crossing in the grid.
    Because the SDF is negative inside, the face winding from skimage is flipped
    so trimesh face normals point outward.
    """
    lin = torch.linspace(-extent, extent, res)
    grid = torch.stack(torch.meshgrid(lin, lin, lin, indexing="ij"), -1).reshape(-1, 3)
    vals = torch.cat([fn(grid[i:i + chunk].to(device)).reshape(-1).cpu()
                      for i in range(0, len(grid), chunk)])
    vol = vals.reshape(res, res, res).numpy()
    if not (vol.min() < 0 < vol.max()):
        return None
    step = 2 * extent / (res - 1)
    verts, faces, _, _ = marching_cubes(vol, level=0.0, spacing=(step,) * 3)
    return trimesh.Trimesh(verts - extent, faces[:, ::-1], process=False)


def surface_metrics(mesh, gt_points, gt_normals, gt_distance=None, n_samples=20_000,
                    taus=(0.01, 0.02), seed=0):
    """Reconstructed-surface metrics: Chamfer-L1, F-score@τ, normal consistency.

    * **Chamfer-L1** = ½ (mean_{a∈Ŝ} d(a, S) + mean_{b∈S} d(b, Ŝ)), Ŝ predicted, S true.
    * **F-score@τ** = harmonic mean of precision (predicted samples within τ of
      the true surface) and recall (GT points within τ of the predicted mesh),
      for τ = 0.01, 0.02 in unit-ball units.
    * **Normal consistency** = mean |cos| between matched normals, both directions.

    Why point-to-SURFACE distances: with 20k samples on a unit-sized shape,
    neighbouring samples are ~0.02 apart, so point-cloud Chamfer reports ~0.01
    and F@0.01 ≈ 0.5 *even for a perfect reconstruction* — it measures sampling
    density, not geometry. Here:
      * recall side: GT points -> predicted mesh via ``trimesh.proximity.closest_point``;
      * precision side: predicted samples -> true surface via ``gt_distance``
        (a callable np[N,3] -> np[N] unsigned distance; e.g. ``analytic_distance``
        or ``mesh_distance``). ``None`` falls back to nearest GT sample, which is
        biased upward by sampling density.
    If the report compares to a paper using point-cloud Chamfer, say which is used.
    """
    if mesh is None or len(mesh.faces) == 0:
        return dict(chamfer_l1=float("nan"), **{f"fscore@{t}": 0.0 for t in taus},
                    normal_consistency=float("nan"))
    pts, fid = trimesh.sample.sample_surface(mesh, n_samples, seed=np.random.default_rng(seed))
    nrm = mesh.face_normals[fid]
    gp = np.asarray(gt_points, dtype=np.float64)
    gn = np.asarray(gt_normals, dtype=np.float64)
    _, d_gp, tri = trimesh.proximity.closest_point(mesh, gp)           # recall side
    d_nn, i_pg = cKDTree(gp).query(pts)                                 # nearest GT sample (for normals)
    d_pg = d_nn if gt_distance is None else np.abs(np.asarray(gt_distance(pts)))   # precision side
    out = dict(chamfer_l1=0.5 * (d_pg.mean() + d_gp.mean()))
    for t in taus:
        prec, rec = (d_pg < t).mean(), (d_gp < t).mean()
        out[f"fscore@{t}"] = 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)
    nc1 = np.abs((nrm * gn[i_pg]).sum(-1)).mean()
    nc2 = np.abs((gn * mesh.face_normals[tri]).sum(-1)).mean()
    out["normal_consistency"] = 0.5 * (nc1 + nc2)
    return out


def analytic_distance(f):
    """Wrap an analytic SDF as the unsigned-distance callable ``surface_metrics`` expects."""
    return lambda p: f(torch.as_tensor(p, dtype=torch.float32)).abs().numpy()


def mesh_distance(gt_mesh):
    """Unsigned distance to a ground-truth mesh, for ``surface_metrics``."""
    return lambda p: trimesh.proximity.closest_point(gt_mesh, p)[1]


def meshing_floor(analytic=ANALYTIC, resolutions=(64, 128), n_gt=20_000):
    """Stage-0 test 3: Marching Cubes on the EXACT analytic SDFs.

    Any error here comes only from grid resolution and is the floor that a
    trained network's Chamfer / F-score should be compared against.
    Returns a DataFrame indexed by (shape, grid).
    """
    rows = []
    for name, f in analytic.items():
        gp, gn = analytic_surface_samples(f, n_gt, seed=1)
        for res in resolutions:
            m = extract_mesh(f, res)
            rows.append(dict(shape=name, grid=res, faces=len(m.faces), watertight=m.is_watertight,
                             **surface_metrics(m, gp, gn, analytic_distance(f))))
    return pd.DataFrame(rows).set_index(["shape", "grid"])


# =============================================================================
# 3. Mesh-to-training pipeline, steps 1-7  (plan §2)
# =============================================================================
# | Step | Action                          | Where                                       |
# |------|---------------------------------|---------------------------------------------|
# | 1    | Load and clean mesh             | load_mesh_samples (trimesh, process=True)   |
# | 2    | Watertight + normal orientation | load_mesh_samples + check_normals (below)   |
# | 3    | Center and normalize            | normalize_vertices (bbox center, unit ball) |
# | 4    | Sample surface + normals        | trimesh.sample.sample_surface, L = 20,000   |
# | 5    | Sample queries                  | sample_queries, 70% near / 30% uniform      |
# | 6    | Signed distances                | sdf_fn + label spot checks (below)          |
# | 7    | Split + freeze seeds            | make_splits: 100k/10k/20k, shared experts   |
# | 8    | Extract zero level set          | extract_mesh (section 2)                    |

def build_primitive_meshes():
    """Triangle meshes of the three stage-0 shapes in original coordinates.

    Running them through the REAL mesh pipeline (the code path ShapeNet and
    Thingi10K use) lets the analytic SDF serve as an independent label check.
    """
    return {
        "sphere": trimesh.creation.icosphere(subdivisions=5, radius=SPHERE["radius"])
                         .apply_translation(SPHERE["center"].numpy()),
        "box": trimesh.creation.box(extents=(2 * BOX["half"]).numpy()),
        "torus": trimesh.creation.torus(major_radius=TORUS["R"], minor_radius=TORUS["r"],
                                        major_sections=96, minor_sections=48),
    }


def export_primitive_meshes(mesh_dir=MESH_DIR):
    """Write the stage-0 meshes to ``.obj`` files, exactly as a downloaded dataset would arrive."""
    _ensure_dir(mesh_dir)
    paths = {}
    for name, m in build_primitive_meshes().items():
        paths[name] = mesh_dir / f"{name}.obj"
        m.export(paths[name])
    return paths


def check_normals(points, normals, sdf_fn, eps=2e-3, n=2000, seed=0):
    """Pipeline step 2: fraction of sampled normals that point OUTWARD.

    ``load_mesh_samples`` checks watertightness but not normal orientation. A
    mesh can be closed yet wound inside-out, which flips every n_j and with it
    the sign of every tangent-plane expert (plan §9, "normal orientation
    errors"). Test: stepping a little along the normal must go outside
    (sdf > 0) and stepping against it must go inside (sdf < 0). Expect ~1.0.
    """
    idx = torch.randperm(len(points), generator=torch.Generator().manual_seed(seed))[:n]
    p, nr = points[idx], normals[idx]
    out_ok = sdf_fn(p + eps * nr) > 0
    in_ok = sdf_fn(p - eps * nr) < 0
    return (out_ok & in_ok).float().mean().item()


def make_splits(points, normals, sdf_fn, expert_count=REFERENCE_K,
                sizes=SPLIT_SIZES, seeds=SPLIT_SEEDS):
    """Pipeline steps 5-7: build frozen train / val / test ``SDFBatch`` splits.

    Calls the shared ``build_batch`` once per split, each with its own frozen
    seed. Because ``build_batch`` also draws experts from its seed, the val/test
    splits would otherwise get DIFFERENT experts from train. Experts belong to
    the model, so all splits of one object must share the training experts; we
    overwrite val/test experts with the train ones.

    **[proposal for shared code]** this (or a sampler argument to
    ``build_batch``) belongs in ``data.py``.
    """
    splits = {}
    for split in ("train", "val", "test"):
        cfg = PipelineConfig(surface_samples=len(points), query_samples=sizes[split],
                             expert_count=expert_count, seed=seeds[split])
        splits[split] = build_batch(points, normals, sdf_fn, cfg)
    tr = splits["train"]
    for split in ("val", "test"):
        splits[split] = dataclasses.replace(splits[split], expert_points=tr.expert_points,
                                            expert_normals=tr.expert_normals).validate()
    return splits


def prepare_object(name, mesh_path, force=False, processed_dir=PROCESSED_DIR):
    """Load one mesh, build its frozen splits, and cache them to ``data/processed/<name>.pt``.

    Caching keeps comparisons identical across runs and between teammates and
    avoids re-labelling 130k queries (slow on large meshes). Returns a dict with
    ``name``, ``splits`` (each split stored as a dict of tensors) and ``meta``
    (center / scale for mapping back to original units, source path, sizes,
    seeds, K and labelling time).
    """
    cache = processed_dir / f"{name}.pt"
    if cache.exists() and not force:
        return torch.load(cache, weights_only=False)
    pts, nrm, sdf_fn, meta = load_mesh_samples(mesh_path, surface_samples=L_SURFACE, seed=0)
    t0 = time.perf_counter()
    splits = make_splits(pts, nrm, sdf_fn)
    obj = dict(name=name, splits={k: vars(v) for k, v in splits.items()},
               meta=dict(center=meta["center"], scale=meta["scale"], source=str(mesh_path),
                         split_sizes=SPLIT_SIZES, split_seeds=SPLIT_SEEDS,
                         expert_count=REFERENCE_K, label_seconds=time.perf_counter() - t0))
    _ensure_dir(processed_dir)
    torch.save(obj, cache)
    return obj


def splits_of(obj):
    """Rebuild validated ``SDFBatch`` objects from a cached object dict."""
    return {k: SDFBatch(**v).validate() for k, v in obj["splits"].items()}


def analytic_normalized(name, meta):
    """Carry an analytic SDF into the normalized frame used by the pipeline.

    With x_norm = (x_orig - c)/s, the SDF transforms as
    f_norm(x_norm) = f_orig(s·x_norm + c) / s.
    """
    f, c, s = ANALYTIC[name], meta["center"], meta["scale"]
    return lambda x: f(x * s + c) / s


def label_spot_check(objects):
    """Pipeline step 6: compare trimesh labels with the analytic truth.

    Differences come from (a) tessellation — the icosphere/torus are polygonal,
    so ~1e-3 is expected while the box mesh is exact — or (b) bugs: a sign flip
    or wrong centering/scaling shows up as LARGE errors or sign disagreements
    away from the surface. ``sign_disagree`` (over |sdf| > 0.01) should be 0.
    Only applicable to objects whose name is in ``ANALYTIC``.
    """
    rows = []
    for name, obj in objects.items():
        if name not in ANALYTIC:
            continue
        fn = analytic_normalized(name, obj["meta"])
        for split, b in splits_of(obj).items():
            truth = fn(b.query_points)
            lab = b.signed_distances.squeeze(-1)
            far_from_surface = truth.abs() > 0.01
            rows.append(dict(shape=name, split=split, n=len(lab),
                             mean_abs_diff=(lab - truth).abs().mean().item(),
                             max_abs_diff=(lab - truth).abs().max().item(),
                             sign_disagree=(torch.sign(lab) != torch.sign(truth))[far_from_surface]
                             .float().mean().item(),
                             frac_inside=(lab < 0).float().mean().item()))
    return pd.DataFrame(rows).set_index(["shape", "split"])


def gt_mesh_of(obj):
    """Ground-truth mesh moved into the same normalized frame as the training data."""
    m = trimesh.load_mesh(obj["meta"]["source"], process=True)
    m.apply_translation(-obj["meta"]["center"].numpy())
    m.apply_scale(1 / float(obj["meta"]["scale"]))
    return m


# =============================================================================
# 4. Training / evaluation / logging helpers  (plan §2, §5, §6, §7)
# =============================================================================
# The shared ``Trainer`` performs ONE step and the shared ``evaluate`` covers only
# part of the plan's metric list. These helpers fill both gaps without editing
# the shared files: each one CALLS the shared code (``Trainer.step``,
# ``evaluate``), so the shared loss and metric definitions remain in use.
# **[proposal for shared code]** Person B owns trainer/evaluator; these are a
# concrete starting point for ``training.py`` / ``evaluation.py``.

def fit(model, prediction_fn, train, val, *, steps=2000, batch_size=8192, lr=1e-3,
        eikonal_weight=0.1, eval_every=200, seed=0, device=DEVICE):
    """Mini-batch training loop around the SHARED ``Trainer.step``.

    Adds what the one-step trainer lacks: random mini-batches (seeded),
    periodic validation MAE, best-checkpoint restore (model selection on VAL
    only — test is never touched), and wall-clock training time.

    ``prediction_fn`` is a callable queries [B,3] -> [B,1], so the same loop
    trains ``SDFMLP`` (``prediction_fn = model``) and a mixture
    (``prediction_fn = lambda x: moe(x, P, N)``).

    Returns (history DataFrame, train_seconds).
    """
    g = torch.Generator().manual_seed(seed)
    trainer = Trainer(model, torch.optim.Adam(model.parameters(), lr=lr), eikonal_weight=eikonal_weight)
    xq, yq = train.query_points.to(device), train.signed_distances.to(device)
    xv, yv = val.query_points.to(device), val.signed_distances.to(device)
    hist, best, best_state = [], float("inf"), None
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        idx = torch.randint(len(xq), (batch_size,), generator=g).to(device)
        rec = trainer.step(prediction_fn, xq[idx], yq[idx])
        if step % eval_every == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                val_mae = (prediction_fn(xv) - yv).abs().mean().item()
            hist.append(dict(step=step, train_total=rec.total, train_l1=rec.sdf,
                             train_eikonal=rec.eikonal, val_mae=val_mae))
            if val_mae < best:
                best, best_state = val_mae, {k: v.detach().clone() for k, v in model.state_dict().items()}
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()
    train_seconds = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    return pd.DataFrame(hist), train_seconds


def latency_profile(prediction_fn, batch=4096, warmup=5, repeats=30, device=DEVICE):
    """Latency distribution of one forward pass on a fixed batch.

    Follows plan §5: "warm up, synchronize, use consistent batch sizes, and
    report distributions rather than one timing". Reports median and p95 (ms)
    and throughput (queries / s).
    """
    device = torch.device(device)
    x = (torch.rand(batch, 3) * 2 - 1).to(device)
    times = []
    with torch.inference_mode():
        for _ in range(warmup):
            prediction_fn(x)
        for _ in range(repeats):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t = time.perf_counter()
            prediction_fn(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t) * 1000)
    return dict(latency_median_ms=float(np.median(times)), latency_p95_ms=float(np.percentile(times, 95)),
                throughput_qps=batch / (np.median(times) / 1000), latency_batch=batch)


def full_evaluate(model, prediction_fn, test, gt_mesh, *, mesh_res=128, device=DEVICE):
    """Full evaluation of one trained model on the TEST split.

    Combines:
      * the SHARED ``MetricRecord`` (MAE, RMSE, Eikonal error, latency, params);
      * near-surface vs far strata (|true sdf| < 0.02 is where reconstruction
        quality is decided);
      * median / p95 latency (``latency_profile``);
      * peak memory (GPU only — PyTorch has no CPU equivalent, so CPU reports NaN
        instead of a misleading process-wide number);
      * surface metrics of the Marching Cubes reconstruction against the
        normalized GT mesh.

    Returns (metrics dict, reconstructed mesh or None).
    """
    device = torch.device(device)
    xq, yq = test.query_points.to(device), test.signed_distances.to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    shared = evaluate(model, prediction_fn, xq, yq).as_dict()
    peak = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else float("nan")
    with torch.no_grad():
        err = (prediction_fn(xq) - yq).abs().squeeze(-1)
    near = yq.squeeze(-1).abs() < NEAR_SURFACE
    model.eval()
    mesh = extract_mesh(lambda x: prediction_fn(x), res=mesh_res, device=device)
    out = dict(**shared,
               mae_near=err[near].mean().item(), mae_far=err[~near].mean().item(),
               rmse_near=err[near].square().mean().sqrt().item(),
               peak_memory_mb=peak, **latency_profile(prediction_fn, device=device),
               **surface_metrics(mesh, test.surface_points, test.surface_normals, mesh_distance(gt_mesh)),
               recon_faces=0 if mesh is None else len(mesh.faces),
               recon_watertight=False if mesh is None else bool(mesh.is_watertight))
    return out, mesh


def log_run(name, config, metrics, history, runs_dir=RUNS_DIR):
    """Write one immutable JSON record per run (plan §7 "experiment registry").

    Stores config, metrics, environment (torch version, device, threads) and
    the training history, under ``runs/<timestamp>_<name>.json``.
    """
    record = dict(run=name, time=time.strftime("%Y-%m-%d %H:%M:%S"), config=config, metrics=metrics,
                  env=dict(torch=torch.__version__, device=str(DEVICE), threads=torch.get_num_threads()),
                  history=history.to_dict("records"))
    path = _ensure_dir(runs_dir) / f"{time.strftime('%Y%m%d-%H%M%S')}_{name}.json"
    path.write_text(json.dumps(record, indent=2, default=float))
    return path


# =============================================================================
# 5. E0: regular SDF baseline  (plan §2 "regular SDF baseline")
# =============================================================================

def run_baseline(objects, cfg=BASELINE_CFG, device=DEVICE, runs_dir=RUNS_DIR):
    """Train and fully evaluate the E0 global MLP on every object.

    Plan §2: "Report baseline SDF error, reconstructed surfaces, latency,
    parameter count, peak memory, and training time before evaluating the full
    MoE." One model per object (plan's training unit). Weights are saved to
    ``runs/E0_baseline_<name>_seed<seed>.pt`` and a JSON run record is logged.

    Returns (results {name: metrics}, meshes {name: mesh}, histories {name: df}).
    """
    results, meshes, hists = {}, {}, {}
    for name, obj in objects.items():
        sp = splits_of(obj)
        torch.manual_seed(cfg["seed"])
        model = SDFMLP(cfg["hidden_dim"], cfg["hidden_layers"], cfg["beta"]).to(device)
        hist, secs = fit(model, model, sp["train"], sp["val"], device=device, seed=cfg["seed"],
                         **{k: cfg[k] for k in TRAIN_KEYS})
        metrics, mesh = full_evaluate(model, model, sp["test"], gt_mesh_of(obj), device=device)
        metrics["train_seconds"] = secs
        results[name], meshes[name], hists[name] = metrics, mesh, hist
        torch.save(model.state_dict(), _ensure_dir(runs_dir) / f"E0_baseline_{name}_seed{cfg['seed']}.pt")
        log_run(f"E0_baseline_{name}", dict(cfg, object=name, data=obj["meta"]["source"]), metrics, hist,
                runs_dir=runs_dir)
    return results, meshes, hists


# =============================================================================
# 6. ShapeNet / Thingi10K preprocessing  (plan §2 stages 1-3, §9)
# =============================================================================
# SDF *signs* only make sense for a closed surface, and ``load_mesh_samples``
# refuses open meshes (most raw ShapeNet meshes are open). Plan §9 mitigation:
# "validate; repair or exclude with counts reported." For real ShapeNet use, a
# pre-processed watertight release or ManifoldPlus is more robust than the light
# repair below; either way the counts table is what goes in the report.

def light_repair(path):
    """Try a light repair of an open mesh; return the mesh if now watertight, else None.

    Merges duplicate vertices, drops degenerate / duplicate faces and
    unreferenced vertices, fills small holes and fixes normal winding.
    """
    m = trimesh.load_mesh(path, process=True)
    if not isinstance(m, trimesh.Trimesh) or len(m.faces) == 0:
        return None
    m.merge_vertices()
    m.update_faces(m.nondegenerate_faces())
    m.update_faces(m.unique_faces())
    m.remove_unreferenced_vertices()
    trimesh.repair.fill_holes(m)
    trimesh.repair.fix_normals(m)
    return m if m.is_watertight else None


def preprocess_collection(paths, collection, force=False, repair_dir=REPAIR_DIR):
    """Validate / repair / exclude a list of mesh files and cache the usable ones.

    Rule per file:
      1. **as-is** — if ``load_mesh_samples`` accepts it (watertight), use it;
      2. **light repair** — otherwise ``light_repair``, save to ``data/repaired/`` and retry;
      3. **exclude** — if still open, invalid, or unreadable, skip and RECORD WHY.

    Returns a status table (object, status, reason) so the report can state
    exactly how many meshes were used, repaired and excluded.
    """
    rows = []
    for path in map(Path, paths):
        oid = f"{collection}__{path.parent.name}__{path.stem}"
        status, use = "as_is", path
        try:
            load_mesh_samples(path, surface_samples=1000, seed=0)       # cheap validity probe
        except ValueError as e:
            if "watertight" not in str(e):
                rows.append(dict(object=oid, status="excluded_invalid", reason=str(e)[:60]))
                continue
            repaired = light_repair(path)
            if repaired is None:
                rows.append(dict(object=oid, status="excluded_not_watertight",
                                 reason="still open after light repair"))
                continue
            use = _ensure_dir(repair_dir) / f"{oid}.obj"
            repaired.export(use)
            status = "repaired"
        except Exception as e:                                           # unreadable files etc.
            rows.append(dict(object=oid, status="excluded_load_error",
                             reason=f"{type(e).__name__}: {str(e)[:50]}"))
            continue
        prepare_object(oid, use, force=force)
        rows.append(dict(object=oid, status=status, reason=""))
    return pd.DataFrame(rows)


SUBSET_SEED, PER_CATEGORY = 0, 5
# ShapeNetCore v2 layout: <synset>/<model_id>/models/model_normalized.obj
SHAPENET_SYNSETS = ["02691156", "03001627", "04379243"]   # airplane, chair, table


def pick_subset(paths, k, seed=SUBSET_SEED):
    """Deterministic subset of k paths (fixed seed so both teammates get the same objects)."""
    paths = sorted(paths)
    idx = np.random.default_rng(seed).permutation(len(paths))[:k]
    return [paths[i] for i in sorted(idx)]


def preprocess_shapenet(root, synsets=SHAPENET_SYNSETS, per_category=PER_CATEGORY):
    """Stages 1-2: pick a fixed-seed ShapeNet subset per synset and preprocess it."""
    root = Path(root)
    chosen = []
    for syn in synsets:
        chosen += pick_subset((root / syn).glob("*/models/model_normalized.obj"), per_category)
    return preprocess_collection(chosen, "shapenet")


def preprocess_thingi10k(root, k=15):
    """Stage 3: stress test on a fixed-seed subset of irregular Thingi10K meshes."""
    root = Path(root)
    chosen = pick_subset(list(root.glob("*.stl")) + list(root.glob("*.obj")), k)
    return preprocess_collection(chosen, "thingi10k")


def load_processed_objects(prefixes=("shapenet__", "thingi10k__"), processed_dir=PROCESSED_DIR):
    """Load cached ShapeNet / Thingi10K objects to add to the §10+ study."""
    out = {}
    for pre in prefixes:
        for p in sorted(processed_dir.glob(f"{pre}*.pt")):
            out[p.stem] = torch.load(p, weights_only=False)
    return out


# =============================================================================
# 7. Week-1 exit checklist  (plan §8, priority tier P0)
# =============================================================================

def week1_checks(stage0_signs, floor, loaded, label_check, objects, baseline_meshes, ref_metrics=None):
    """Recompute the stage-0 gates. Plan: "if signs or meshing are unreliable,
    stop architecture work and fix data validity."

    Arguments are the outputs of ``stage0_sign_gradient_checks``,
    ``meshing_floor``, a {name: (points, normals, sdf_fn, ...)} dict from
    ``load_mesh_samples``, ``label_spot_check``, the cached objects,
    ``run_baseline`` meshes, and (optionally) the reference-MoE metrics.
    Returns {check description: bool}.
    """
    checks = {
        "analytic SDFs: correct signs":
            bool(((stage0_signs.inside_sdf < 0) & (stage0_signs.outside_sdf > 0)).all()),
        "analytic SDFs: |∇f| = 1": bool((stage0_signs.max_eikonal_dev < 1e-4).all()),
        "analytic gradient = outward normal": bool((stage0_signs.frac_grad_is_outward_normal > 0.99).all()),
        "meshing floor small (Chamfer@128 < 2e-3)": bool((floor.xs(128, level="grid").chamfer_l1 < 2e-3).all()),
        "mesh normals point outward (>99%)": all(check_normals(*loaded[n][:3]) > 0.99 for n in loaded),
        "pipeline labels: no sign disagreements": bool((label_check.sign_disagree == 0).all()),
        "pipeline labels match analytic (<1e-2)": bool((label_check.max_abs_diff < 1e-2).all()),
        "splits share one expert set": all(torch.equal(splits_of(o)["train"].expert_points,
                                                       splits_of(o)["test"].expert_points)
                                           for o in objects.values()),
        "baseline trained & reconstructed": all(m is not None for m in baseline_meshes.values()),
    }
    if ref_metrics is not None:
        checks["reference MoE plugs into trainer/evaluator"] = bool(np.isfinite(ref_metrics["mae"]))
    return checks


# =============================================================================
# 8. Per-point curvature: surface variation  (plan §3 A1)
# =============================================================================

def surface_variation(points, k=16):
    """Per-point curvature proxy κ_i = λ3 / (λ1 + λ2 + λ3).

    λ1 ≥ λ2 ≥ λ3 are the eigenvalues of the covariance of each point's k nearest
    neighbours. On a flat patch neighbours lie in a plane, so λ3 = 0 and κ = 0;
    the more the patch bends, the larger λ3 (max κ = 1/3). It needs only points,
    not a mesh, so it works the same on every dataset. Used by the curvature
    samplers and as an input feature for A2 experts. Where a value in [0, 1] is
    needed, the plan's normalized κ̃ = κ / max_i κ_i is used.

    Expect: ~constant on the sphere, 0 on box faces with a band along the edges,
    varying around the torus. k = 16 is a proposed setting.
    """
    _, nbr = cKDTree(points.numpy()).query(points.numpy(), k=k)
    nb = points[torch.as_tensor(nbr)]                       # [L, k, 3]
    nb = nb - nb.mean(1, keepdim=True)
    eig = torch.linalg.eigvalsh(nb.transpose(1, 2) @ nb)    # ascending, so eig[:, 0] is λ3
    return (eig[:, 0] / eig.sum(-1)).clamp_min(0)           # clamp: round-off gives -1e-9 on flat faces


def curvature_of_objects(objects):
    """Surface variation of every object's surface points ({name: [L] tensor})."""
    return {name: surface_variation(splits_of(obj)["train"].surface_points) for name, obj in objects.items()}


# =============================================================================
# 9. A1: representative expert samplers  (plan §3 A1)
# =============================================================================
# Each sampler picks K of the L = 20,000 surface points as expert positions p_j.
#
# | Sampler     | Rule                                                        | Role       |
# |-------------|-------------------------------------------------------------|------------|
# | uniform     | K points uniformly at random, without replacement           | control    |
# | fps         | p_{k+1} = argmax_p min_{j≤k} ||p - p_j||                    | coverage   |
# | kmeans      | k-means on surface points, snap centroids to nearest point  | density    |
# | curvature   | sample w/o replacement, π_i = ½·1/L + ½·κ_i/Σκ              | complexity |
# | curv_fps    | p_{k+1} = argmax_p (1 + α κ̃(p)) min_{j≤k} ||p - p_j||, α=1 | extension  |
#
# Shared signature (the plan's sampler contract, "surface points, normals, K,
# seed -> expert indices"): ``sampler(points, K, seed, curvature) -> ids [K]``.
# None of the five uses normals, so they aren't passed.

def uniform_sampler(points, K, seed, curvature=None):
    """Control: K distinct indices uniformly at random."""
    return torch.randperm(len(points), generator=torch.Generator().manual_seed(seed))[:K]


def fps_sampler(points, K, seed, curvature=None, alpha=0.0):
    """Farthest point sampling, optionally curvature-weighted.

    Greedy: start from a random point, then repeatedly add the point with the
    largest (1 + α κ̃) · distance-to-nearest-chosen-expert. With α = 0 this is
    plain FPS, which maximizes spatial coverage (minimizes the largest hole).
    With α = 1 (``curv_fps``) a point at maximum curvature counts as if it were
    twice as far away, biasing experts toward edges and saddles.
    """
    weight = 1 + alpha * curvature / curvature.max() if alpha > 0 else torch.ones(len(points))
    ids = [int(torch.randint(len(points), (1,), generator=torch.Generator().manual_seed(seed)))]
    min_d = (points - points[ids[0]]).norm(dim=-1)          # distance of every point to its nearest expert
    for _ in range(K - 1):
        ids.append(int(torch.argmax(weight * min_d)))
        min_d = torch.minimum(min_d, (points - points[ids[-1]]).norm(dim=-1))
    return torch.tensor(ids)


def kmeans_sampler(points, K, seed, curvature=None, iters=30):
    """Density-aware coverage: Lloyd's k-means, then snap each centroid to its nearest surface point.

    Initialized from a uniform sample. Empty clusters keep their previous
    centre. The final snap (medoid) guarantees experts lie ON the surface and
    therefore have a valid normal.
    """
    centers = points[uniform_sampler(points, K, seed)].clone()
    for _ in range(iters):
        assign = torch.cdist(points, centers).argmin(1)
        counts = torch.bincount(assign, minlength=K).unsqueeze(1)
        sums = torch.zeros_like(centers).index_add_(0, assign, points)
        centers = torch.where(counts > 0, sums / counts.clamp_min(1), centers)
    return torch.cdist(centers, points).argmin(1)


def curvature_sampler(points, K, seed, curvature, mix=0.5):
    """Geometric complexity: sample with probability π_i = (1-mix)/L + mix · κ_i / Σκ.

    Half the probability is spent uniformly (mix = 0.5, proposed): a purely
    curvature-driven sampler would put NO experts on flat faces, where κ = 0.
    """
    prob = (1 - mix) / len(points) + mix * curvature / curvature.sum()
    return torch.multinomial(prob, K, replacement=False, generator=torch.Generator().manual_seed(seed))


def curv_fps_sampler(points, K, seed, curvature):
    """Proposed extension: curvature-weighted FPS with α = 1."""
    return fps_sampler(points, K, seed, curvature, alpha=1.0)


SAMPLERS = {
    "uniform": uniform_sampler,
    "fps": fps_sampler,
    "kmeans": kmeans_sampler,
    "curvature": curvature_sampler,
    "curv_fps": curv_fps_sampler,
}


def with_experts(batch, ids):
    """Install a new expert set (by surface-point indices) into an existing batch.

    Queries and labels stay identical, so swapping samplers is a fully
    controlled change. This is the sampler -> router hand-off for Person B.
    """
    return dataclasses.replace(batch, expert_points=batch.surface_points[ids],
                               expert_normals=batch.surface_normals[ids]).validate()


# =============================================================================
# 10. Sampling study (H2: does representative sampling help at fixed K?)
# =============================================================================
# Plan §3 "sampling evaluation" asks for two kinds of evidence:
#   1. coverage, without any training;
#   2. "most importantly", downstream SDF error at identical K.
# K sweep (16, 64, 256) is the smaller development sweep; add 32, 128, 512 for final runs.

K_SWEEP = (16, 64, 256)
T_GRID = (1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)
DOWNSTREAM_COLS = ["mae", "mae_near", "chamfer_l1", "fscore@0.01", "normal_consistency"]


def coverage_study(objects, curv, samplers=SAMPLERS, k_sweep=K_SWEEP, seed=0):
    """Coverage of each (object, sampler, K) — no training involved.

    Metrics:
      * ``cov_mean`` / ``cov_max`` — mean / max distance from a surface point to
        its nearest expert (lower = better; ``cov_max`` is the largest hole);
      * ``cov_highcurv`` — mean of that distance over the top-10% curvature
        points, i.e. coverage where the tangent plane is worst;
      * ``min_gap`` — smallest expert-expert distance (≈ 0 means redundant experts);
      * ``seconds`` — sampler run time (plan: "sampling runtime").
    """
    rows = []
    for name, obj in objects.items():
        pts = splits_of(obj)["train"].surface_points
        high = curv[name] >= curv[name].quantile(0.9)
        for s, fn in samplers.items():
            for K in k_sweep:
                t0 = time.perf_counter()
                ids = fn(pts, K, seed, curv[name])
                secs = time.perf_counter() - t0
                d = torch.cdist(pts, pts[ids]).min(1).values
                gaps = torch.cdist(pts[ids], pts[ids]).fill_diagonal_(float("inf"))
                rows.append(dict(object=name, sampler=s, K=K, cov_mean=d.mean().item(), cov_max=d.max().item(),
                                 cov_highcurv=d[high].mean().item(), min_gap=gaps.min().item(), seconds=secs))
    return pd.DataFrame(rows)


@torch.no_grad()
def tune_temperature(val, P, N, t_grid=T_GRID, device=DEVICE):
    """Pick the ``DistanceRouter`` temperature with the lowest VALIDATION MAE for A0 experts.

    The best T depends on expert spacing (it shrinks as K grows), so a single
    fixed T would favour one K or one sampler. Test data is never used here.
    T ≤ 1e-4 is effectively hard nearest-expert routing. If the chosen T sits at
    an end of the grid, extend the grid.
    """
    x, y = val.query_points.to(device), val.signed_distances.to(device)
    mae = {T: (MixtureSDF(TangentPlaneExperts(), DistanceRouter(T))(x, P, N) - y).abs().mean().item()
           for T in t_grid}
    return min(mae, key=mae.get)


def downstream_sampling_study(objects, curv, samplers=SAMPLERS, k_sweep=K_SWEEP, seed=0, device=DEVICE):
    """Downstream SDF error of each sampler at identical K (the core H2 test).

    Model: E1 = A0 tangent-plane experts + fixed distance router,
        ŝ(x) = Σ_j softmax_j(-||x - p_j||² / T) · n_j^T (x - p_j).
    It has NO trainable parameters, so the expert set is the only thing that
    changes and training noise can't hide or fake a sampling effect. T is tuned
    per (object, sampler, K) on validation.

    Returns (results DataFrame, tuned_T dict keyed by (object, sampler, K)).
    ``tuned_T`` is reused by the expert ablation.
    """
    rows, tuned_T = [], {}
    for name, obj in objects.items():
        sp, gt = splits_of(obj), gt_mesh_of(obj)
        for s, fn in samplers.items():
            for K in k_sweep:
                ids = fn(sp["train"].surface_points, K, seed, curv[name])
                va, te = with_experts(sp["val"], ids), with_experts(sp["test"], ids)
                P, N = te.expert_points.to(device), te.expert_normals.to(device)
                T = tuned_T[(name, s, K)] = tune_temperature(va, P, N, device=device)
                model = MixtureSDF(TangentPlaneExperts(), DistanceRouter(T)).to(device)
                m, _ = full_evaluate(model, lambda x, P=P, N=N: model(x, P, N), te, gt, device=device)
                rows.append(dict(object=name, sampler=s, K=K, T=T, **{c: m[c] for c in DOWNSTREAM_COLS}))
    return pd.DataFrame(rows), tuned_T


# =============================================================================
# 11. A2: the local expert family  (plan §3 A2)
# =============================================================================
# Every variant returns one value per (query, expert) pair, [B, K] — the frozen
# ``ExpertBank`` contract — as tangent-plane term + learned correction:
#
# | Variant | f_j(x)                                         | Correction                      |
# |---------|------------------------------------------------|---------------------------------|
# | A0      | n_j^T (x - p_j)                                | none (shared TangentPlaneExperts)|
# | A1      | n_j^T (x - p_j) + g_θj(x - p_j)                | one 3-16-16-1 MLP PER expert    |
# | A2      | n_j^T (x - p_j) + g_θ(x-p_j, n_j, ||x-p_j||, κ_j, z_j) | one shared 24-H-H-1 MLP |
# | A3      | n_j^T (x - p_j) + h_θ(x)^T c_j                 | global basis 3-64-64-16 + c_j   |
#
# Design choices:
#   * Every learned variant STARTS EQUAL TO A0: the last layer of each
#     correction (and A3's c_j) is zero-initialized, so any improvement over A0
#     was learned — a clean H3 comparison.
#   * Softplus β = 100 (as in the baseline) because the Eikonal loss needs
#     second derivatives (ReLU's are zero almost everywhere).

def zero_last(layer):
    """Zero-init an output layer so the correction starts at 0 (expert starts as A0)."""
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def tangent(rel, N):
    """First-order (tangent-plane) distance n_j^T (x - p_j) from rel = x - p_j [B,K,3] -> [B,K]."""
    return (rel * N[None]).sum(-1)


class IndependentExperts(ExpertBank):
    """A1 — independent corrections: one small 3-H-H-1 MLP per expert on x - p_j.

    Maximum local flexibility; parameters grow linearly with K (22.6k at K = 64,
    H = 16). All K MLPs run at once: each expert's weights are stacked along a
    leading K axis and ``einsum`` applies expert k's weights to expert k's
    inputs, avoiding a Python loop over experts. Output weights are zero, so
    the bank equals A0 at initialization.
    Plan gate: "if independent experts exceed memory, prioritize shared
    conditional experts" (A2).
    """

    def __init__(self, K, hidden=16):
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
        return tangent(rel, expert_normals) + torch.einsum("bkh,kh->bk", h, self.w3) + self.b3


class SharedConditionalExperts(ExpertBank):
    """A2 — one MLP shared by all experts, conditioned on per-expert features.

    Input (24-d): x - p_j (3), n_j (3), ||x - p_j|| (1), κ_j (1), z_j (16), where
    z_j is a learned expert embedding. Parameter sharing makes it far smaller
    than A1 (≈2.9k params at width 32), but the network runs on every
    (query, expert) pair, so it is the slowest variant on CPU.

    Contract note: ``ExpertBank.forward`` receives only (queries, P, N), so the
    experts' curvatures are passed ONCE at construction and stored as a buffer;
    the frozen contract doesn't change. If the expert set changes, rebuild the
    bank with the new curvatures.

    Width: the plan proposes 64; ``A2_HIDDEN = 32`` is used on CPU. Use 64 on a
    GPU and state the width in the report.
    """

    def __init__(self, expert_curvature, embed_dim=16, hidden=64):
        super().__init__()
        self.register_buffer("kappa", expert_curvature.reshape(-1, 1).float())
        self.z = nn.Parameter(0.01 * torch.randn(len(expert_curvature), embed_dim))
        self.net = nn.Sequential(nn.Linear(3 + 3 + 1 + 1 + embed_dim, hidden), nn.Softplus(beta=BETA),
                                 nn.Linear(hidden, hidden), nn.Softplus(beta=BETA),
                                 zero_last(nn.Linear(hidden, 1)))

    def forward(self, queries, expert_points, expert_normals):
        rel = queries[:, None] - expert_points[None]                                   # [B, K, 3]
        dist = (rel.square().sum(-1, keepdim=True) + 1e-12).sqrt()                     # +eps: finite grad at x = p_j
        per_expert = torch.cat([expert_normals, self.kappa, self.z], -1)               # [K, 3+1+16]
        feats = torch.cat([rel, dist, per_expert.expand(len(queries), -1, -1)], -1)    # [B, K, 24]
        return tangent(rel, expert_normals) + self.net(feats).squeeze(-1)


class SeparableExperts(ExpertBank):
    """A3 — separable correction, written as one factorized product f_j(x) = u(x)^T b_j.

    The geometric term is already separable:
        n_j^T (x - p_j) = [x; 1]^T [n_j; -n_j^T p_j],
    so with a global basis h_θ(x) ∈ R^D and per-expert coefficients c_j ∈ R^D:
        u(x) = [x, 1, h_θ(x)] ∈ R^{4+D},   b_j = [n_j, -n_j^T p_j, c_j] ∈ R^{4+D}.

    This is the factorization in plan §5 and **the hand-off to Person B**: their
    linear-attention cache S = Σ_j φ(k_j) b_j^T is built from ``b`` returned by
    ``factors()``. The cache must be rebuilt whenever c_j changes. c_j starts at
    zero, so the bank equals A0 at initialization. Cheapest learned variant.
    """

    def __init__(self, K, basis_dim=16, hidden=64):
        super().__init__()
        self.h = nn.Sequential(nn.Linear(3, hidden), nn.Softplus(beta=BETA), nn.Linear(hidden, hidden),
                               nn.Softplus(beta=BETA), nn.Linear(hidden, basis_dim))
        self.c = nn.Parameter(torch.zeros(K, basis_dim))

    def factors(self, queries, expert_points, expert_normals):
        """Return (u [B, 4+D], b [K, 4+D]) with expert values = u @ b.T."""
        u = torch.cat([queries, torch.ones_like(queries[:, :1]), self.h(queries)], -1)
        b = torch.cat([expert_normals, -(expert_normals * expert_points).sum(-1, keepdim=True), self.c], -1)
        return u, b

    def forward(self, queries, expert_points, expert_normals):
        u, b = self.factors(queries, expert_points, expert_normals)
        return u @ b.T                                                                 # [B, K]


VARIANT_NAMES = ("A0 geometry only", "A1 independent", "A2 shared conditional", "A3 separable")


def make_bank(variant, K, expert_curvature, a2_hidden=A2_HIDDEN):
    """Factory: build the expert bank for a variant name (see ``VARIANT_NAMES``).

    ``expert_curvature`` ([K] tensor) is only used by A2.
    """
    return {"A0 geometry only": lambda: TangentPlaneExperts(),
            "A1 independent": lambda: IndependentExperts(K),
            "A2 shared conditional": lambda: SharedConditionalExperts(expert_curvature, hidden=a2_hidden),
            "A3 separable": lambda: SeparableExperts(K)}[variant]()


def expert_sanity_checks(batch, n_queries=256):
    """Pre-training checks for every expert variant (run before any ablation).

    For each variant: (1) output shape is [B, K]; (2) with the zero init it
    equals A0 exactly; (3) parameter count at this K (E0 has 33,665). For A3,
    additionally: with non-zero c_j, ``factors()`` must equal the explicit
    formula n_j^T(x - p_j) + h(x)^T c_j — Person B's cache relies on this.

    Returns (DataFrame of per-variant checks, bool A3 factor check).
    """
    x, P, N = batch.query_points[:n_queries], batch.expert_points, batch.expert_normals
    a0 = TangentPlaneExperts()(x, P, N)
    rows = []
    for v in VARIANT_NAMES:
        bank = make_bank(v, len(P), torch.rand(len(P)))
        out = bank(x, P, N)
        rows.append(dict(variant=v, shape=tuple(out.shape),
                         equals_A0_at_init=torch.allclose(out, a0, atol=1e-6),
                         parameters=sum(p.numel() for p in bank.parameters())))
    a3 = SeparableExperts(len(P))
    nn.init.normal_(a3.c)
    explicit = ((x[:, None] - P[None]) * N[None]).sum(-1) + a3.h(x) @ a3.c.T
    a3_ok = torch.allclose(a3(x, P, N), explicit, atol=1e-5)
    return pd.DataFrame(rows).set_index("variant"), a3_ok


# =============================================================================
# 12. Expert ablation (H1, H3)  (plan §6 ladder E0-E2 + sharing variants)
# =============================================================================
# | Run                          | Ladder       | Question                                 |
# |------------------------------|--------------|------------------------------------------|
# | E0 global MLP                | E0           | baseline                                 |
# | A0 + distance router         | E1           | value of first-order local geometry (H1) |
# | A1 + distance router         | E2           | value of nonlinear corrections (H3)      |
# | A2 + distance router         | model in E6  | parameter efficiency                     |
# | A3 + distance router         | model in E7  | cost of making experts separable         |
#
# Held fixed (plan §6, "hold fixed sampling and distance router"): uniform
# experts, K = 64, seed 0; DistanceRouter with the A0-tuned T for that object;
# the same ``fit`` settings as E0. Better sampling only enters at E5 (with B).

ABLATION_VARIANTS = ("E0 global MLP",) + VARIANT_NAMES
ABL_COLS = ["mae", "mae_near", "eikonal_error", "chamfer_l1", "fscore@0.01", "normal_consistency",
            "parameter_count", "latency_median_ms", "train_seconds"]


def run_expert_ablation(objects, curv, tuned_T=None, seeds=(0,), sampler="uniform", K=64,
                        variants=ABLATION_VARIANTS, train_cfg=None, device=DEVICE, runs_dir=RUNS_DIR):
    """Train and evaluate E0 and A0-A3 (each with the fixed distance router).

    E0 is retrained inside the loop so every variant gets identical treatment
    across seeds. A0 has no parameters and is only evaluated. If ``tuned_T``
    lacks the (object, sampler, K) key, the temperature is tuned on validation
    here. Seeds: (0,) for development; the plan asks for (0,1,2,3,4) in the report.

    Returns (per-run DataFrame, trained dict {(object, variant): (model, fn)} for the first seed).
    """
    train_cfg = train_cfg or {k: BASELINE_CFG[k] for k in TRAIN_KEYS}
    tuned_T = {} if tuned_T is None else tuned_T
    rows, trained = [], {}
    for name, obj in objects.items():
        sp, gt = splits_of(obj), gt_mesh_of(obj)
        ids = SAMPLERS[sampler](sp["train"].surface_points, K, 0, curv[name])
        tr, va, te = (with_experts(sp[s], ids) for s in ("train", "val", "test"))
        P, N = tr.expert_points.to(device), tr.expert_normals.to(device)
        T = tuned_T.get((name, sampler, K))
        if T is None:
            T = tuned_T[(name, sampler, K)] = tune_temperature(va, P, N, device=device)
        for seed in seeds:
            for v in variants:
                torch.manual_seed(seed)                       # same initialization for a given seed
                if v == "E0 global MLP":
                    model = SDFMLP().to(device)
                    fn = model
                else:
                    model = MixtureSDF(make_bank(v, K, curv[name][ids]), DistanceRouter(T)).to(device)
                    fn = lambda x, m=model, P=P, N=N: m(x, P, N)
                hist, secs = pd.DataFrame(), 0.0
                if any(p.requires_grad for p in model.parameters()):
                    hist, secs = fit(model, fn, tr, va, seed=seed, device=device, **train_cfg)
                m, _ = full_evaluate(model, fn, te, gt, device=device)
                m["train_seconds"] = secs
                rows.append(dict(object=name, variant=v, seed=seed, **m))
                tag = f"ablation_{name}_{v.split()[0]}_seed{seed}"
                torch.save(model.state_dict(), _ensure_dir(runs_dir) / f"{tag}.pt")
                log_run(tag, dict(train_cfg, object=name, variant=v, seed=seed, sampler=sampler, K=K, T=T),
                        m, hist, runs_dir=runs_dir)
                if seed == seeds[0]:
                    trained[(name, v)] = (model, fn)
    return pd.DataFrame(rows), trained


def summarize_ablation(ablation, cols=ABL_COLS):
    """Mean over seeds per (object, variant); adds std of mae_near / chamfer_l1 with >1 seed.

    Reading guide: H1 — E0 vs expert variants on mae_near / chamfer / F-score at
    comparable cost (params, latency, train time). H3 — A0 vs A1/A2/A3 (all
    start equal to A0, so any gap was learned). High chamfer with low mae_near on
    the box signals spurious fragments from wrong-face tangent planes at edges.
    """
    summary = ablation.groupby(["object", "variant"], sort=False)[cols].mean()
    if ablation["seed"].nunique() > 1:
        summary = summary.join(ablation.groupby(["object", "variant"], sort=False)[["mae_near", "chamfer_l1"]]
                               .std(), rsuffix="_std")
    return summary


# =============================================================================
# 13. Where the errors are: curvature and coverage  (plan §7 "Analysis")
# =============================================================================

def error_by_curvature_and_coverage(objects, curv, trained, sampler="uniform", K=64,
                                    variants=ABLATION_VARIANTS, device=DEVICE):
    """Per-query errors of each trained variant, binned by curvature and coverage.

    For every near-surface test query (|sdf| < 0.02):
      * curvature — κ of the nearest surface sample, binned into 5 equal-width
        bins of κ̃ (quintiles fail on the box, where ~80% of κ is 0);
      * coverage — distance to the nearest expert, binned into quintiles.

    Theory (stage-0 Taylor analysis): a tangent-plane expert's error grows with
    curvature and with the SQUARE of the distance to the expert, so A0 should
    rise steeply in both. A useful correction (H3) flattens these curves;
    better sampling (H2) moves queries out of the high-distance bins.
    Returns a long DataFrame (object, variant, err, curvature_bin, coverage_bin).
    When plotting, skip curvature bins with fewer than ~50 queries.
    """
    rows = []
    for name, obj in objects.items():
        te = splits_of(obj)["test"]
        ids = SAMPLERS[sampler](te.surface_points, K, 0, curv[name])
        x, y = te.query_points, te.signed_distances.squeeze(-1)
        near = y.abs() < NEAR_SURFACE
        _, nearest = cKDTree(te.surface_points.numpy()).query(x[near].numpy())
        curvature = curv[name][nearest].numpy()
        coverage = torch.cdist(x[near], te.surface_points[ids]).min(1).values.numpy()
        for v in variants:
            if (name, v) not in trained:
                continue
            model, fn = trained[(name, v)]
            with torch.no_grad():
                err = (fn(x[near].to(device)).squeeze(-1).cpu() - y[near]).abs().numpy()
            rows.append(pd.DataFrame(dict(
                object=name, variant=v, err=err,
                curvature_bin=np.minimum((curvature / curv[name].max().item() * 5).astype(int), 4),
                coverage_bin=pd.qcut(coverage, 5, labels=False, duplicates="drop"))))
    return pd.concat(rows, ignore_index=True)


# =============================================================================
# 14. Visualization helper
# =============================================================================

def show_mesh(ax, mesh, title):
    """Draw a trimesh on a matplotlib 3-D axis (plan: "inspect reconstructed meshes, not only scalar losses")."""
    if mesh is None:
        ax.set_title(title + " (no surface)")
        return
    ax.plot_trisurf(mesh.vertices[:, 0], mesh.vertices[:, 1], mesh.vertices[:, 2], triangles=mesh.faces,
                    color="lightsteelblue", edgecolor="none", shade=True)
    ax.set_title(title)
    ax.set_box_aspect((1, 1, 1))
    ax.set_axis_off()
    for setlim in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
        setlim(-1, 1)


# =============================================================================
# 15. Smoke test — fast checks only (no training, no disk writes)
# =============================================================================

if __name__ == "__main__":
    torch.manual_seed(0)
    np.random.seed(0)
    print(f"device {DEVICE}")

    # Stage 0: analytic signs / gradients.
    print(stage0_sign_gradient_checks(n=2000))

    # Synthetic batch on the analytic torus (no mesh I/O), to exercise samplers and experts.
    pts, nrm = analytic_surface_samples(sdf_torus, 2000, seed=0)
    q = pts[:256] + 0.01 * torch.randn(256, 3)
    batch = SDFBatch(q, sdf_torus(q).unsqueeze(-1), pts, nrm, pts[:64], nrm[:64]).validate()

    kappa = surface_variation(pts)
    for s, fn in SAMPLERS.items():
        ids = fn(pts, 64, 0, kappa)
        assert ids.shape == (64,) and len(ids.unique()) == 64 and ids.max() < len(pts), s
    print("all samplers return 64 distinct indices")

    table, a3_ok = expert_sanity_checks(batch)
    print(table)
    print("A3 factors() match the explicit formula:", a3_ok)
