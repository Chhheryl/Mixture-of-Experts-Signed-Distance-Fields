# Mixture-of-Experts Signed Distance Fields

Data Mining, Fall 2026, Project 2. Cheryl Yan and Ian Dickinson.

We replace the global MLP that regresses a signed distance field (SDF) with a mixture of K local experts placed at points sampled from the surface. Each expert is a tangent plane `n_jᵀ(x − p_j)` plus an optional learned correction, and an attention router combines them:

```
ŝ(x) = Σ_j a(x, j) · ( MLP_j(x) + n_jᵀ(x − p_j) )
```

**The report is [`docs/report.md`](docs/report.md) ([PDF](docs/report.pdf)).** It has the method, the protocol, all results and the limitations. In short:

- With independent per-expert MLPs (A1), the mixture beats a tuned global MLP on all 10 Thingi10K meshes (MAE 0.0049 vs 0.0075). Separable corrections (A3) come within about 10% of the MLP on Thingi10K and 32% on ShapeNet airplanes.
- The *anchor kernel* is a router whose attention kernel factorizes exactly. With separable experts, its cached form answers queries in time independent of K (about 2.2 ms per 4,096 queries from K = 16 to 32,768).
- Learned routing beats distance weighting only with flat experts. Farthest-point and k-means expert placement beat uniform sampling for flat experts, but not measurably with learned corrections.

## Repository layout

| Path | Contents |
|---|---|
| `src/moe_sdf/` | The package: data pipeline and contracts (`data.py`, `contracts.py`), expert banks (`experts.py`), samplers and curvature (`sampling.py`), routers, anchor kernel and baselines (`models.py`), training (`training.py`), evaluation and surface metrics (`evaluation.py`), ShapeNet watertighting (`watertight.py`) |
| `scripts/train_router_comparisons.py` | Main experiment script: trains the global MLPs and every router × expert-bank combination on one or more meshes and writes per-run CSVs with metadata sidecars |
| `scripts/` | Run scripts for the full comparisons, learning-rate tuning, data preparation, latency benchmark, summaries and figures |
| `results/` | Every result in the report, as CSVs with a `.metadata.json` sidecar (settings, source-file and data-split hashes) and `run_configs/` |
| `docs/` | Report (Markdown and PDF), figures, router notes |
| `person_a.py`, `Part_A.ipynb`, `runs/` | Development studies on analytic shapes (sphere, box, torus): pipeline checks, sampling and coverage study, expert ablation, error analysis |
| `data/thingi10k_subset/` | The 10 Thingi10K evaluation meshes and their manifest (with licenses). ShapeNet is not redistributed; `scripts/prepare_shapenet.py` rebuilds it from ShapeNetCore v2. |
| `tests/` | Unit tests (`pytest -q`, a few seconds) |

## Setup and test

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
pytest -q
```

Everything runs on CPU. The final results used PyTorch 2.9.1 on an Apple M4. Results are deterministic on one machine but not exactly across machines (report, Sec. 7).

## Reproducing the results

See the report's appendix for the full list. The main steps:

```bash
python scripts/fetch_thingi_subset.py              # meshes are also committed
python scripts/prepare_shapenet.py --source <ShapeNetCore.v2 root> --categories airplane --per-category 10
python scripts/train_router_comparisons.py --mesh data/thingi10k_subset/meshes/*.stl --shape-metrics \
    --experiment-name thingi_final_10k --output results/thingi10k_subset/final_10k.csv
./scripts/run_expert_comparison.sh                 # routers x A1-A3 on Thingi10K
PHASE=base ./scripts/run_shapenet_comparison.sh    # ShapeNet airplanes
python scripts/benchmark_latency.py                # on an idle machine
python scripts/make_figures.py
```

Final protocol for every model: Adam, 10,000 steps, batch 256, L1 SDF loss + 0.1 × Eikonal loss, 2,048 surface samples, K = 64 experts, 3 seeds per shape. Learning rates were chosen on validation error (`results/tuning/`).

## Model interfaces

An expert bank returns one value per query and expert; a router returns normalized weights:

```python
expert_values = expert_bank(queries, expert_points, expert_normals)  # [B, K]
weights = router(queries, expert_points)                              # [B, K], rows sum to 1
prediction = aggregate_experts(expert_values, weights)               # [B, 1]
```

The reference model uses parameter-free tangent-plane experts and distance routing:

```python
from moe_sdf.models import DistanceRouter, MixtureSDF, TangentPlaneExperts
model = MixtureSDF(TangentPlaneExperts(), DistanceRouter())
prediction = model(batch.query_points, batch.expert_points, batch.expert_normals)
```

| Module | Contents |
|---|---|
| `moe_sdf.experts` | `IndependentExperts` (A1), `SharedConditionalExperts` (A2), `SeparableExperts` (A3), `make_bank("a0"–"a3", K, curvature)` |
| `moe_sdf.sampling` | `surface_variation` (curvature), the samplers `uniform`, `fps`, `kmeans`, `curvature`, `curv_fps`, and `SAMPLERS` |
| `moe_sdf.models` | `SDFMLP` (global baseline), `DistanceRouter`, `LearnedRouter`, `DistanceModulatedRouter`, top-m and KD-tree routers, the anchor kernel and its exact cache (`AnchorKernelLinearSDF`) |

A1 and A2 implement `forward_selected`, so top-m and retrieval routers evaluate only the routed experts. A3 subclasses `SeparableExpertBank`, which the anchor-kernel cache requires. Checkpoints from `person_a.py` load into the package classes with `load_state_dict`, and tests check that outputs and sampler indices match `person_a.py` exactly.

Conventions: meshes are normalized to [−1, 1]³, SDFs are negative inside, queries are 70% near-surface and 30% uniform in [−1.1, 1.1]³, and train/validation/test splits are fixed per seed.

## Development studies on analytic shapes

`Part_A.ipynb` is the executed walkthrough and `person_a.py` holds its reusable functions (`python person_a.py` runs a fast smoke test). They use an off-origin sphere, a box and a torus with analytic SDFs and a separate development protocol (2,000 steps, batch 8,192, lr 1e-3, 1 seed), so their numbers are not directly comparable with the final results. They cover:

- **Pipeline checks:** SDF signs, the Eikonal property, gradient = outward normal, tangent-plane error growing as ‖δ‖², a marching-cubes error floor, normal orientation and label spot checks.
- **Sampling and coverage study** (`runs/sampling_coverage.csv`, `runs/sampling_downstream.csv`): five samplers at K = 16, 64, 256 with A0 experts and the distance router (temperature tuned on validation). FPS and k-means beat uniform by about 35% at K = 64; pure curvature sampling is worse than uniform.
- **Expert ablation** (`runs/expert_ablation.csv`): A0–A3 against the global MLP. A1 and A2 beat it on two of three shapes.
- **Error analysis:** near-surface error by curvature and by distance to the nearest expert. A0's error grows 10–20× from the best- to the worst-covered fifth of queries, and the learned corrections flatten that curve.

Settings chosen for CPU time and worth knowing: A2 uses width 32 (the plan had 64), curvature uses k = 16 neighbours, `curvature` mixes ½ uniform and ½ curvature-proportional probability, and `curv_fps` uses α = 1.
