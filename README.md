# Mixture-of-Experts Signed Distance Fields

This repository contains the shared, frozen foundation for the two-person MoE-SDF project. Person A owns the expert bank; Person B owns the router and aggregator. Both use the same data, trainer, and evaluator as the regular SDF baseline.

## Architecture

```text
mesh -> normalize -> surface points/normals -> 70/30 query mix -> SDF labels
                                      |                    |
                                      |             global MLP baseline
                                      v
                     expert bank [B,K] + router [B,K]
                                      |
                              aggregation [B,1]
                                      |
                          shared trainer/evaluator
```

The screenshot specification is frozen as follows: 20,000 surface points, 70% near-surface queries, a `3-128-128-128-1` Softplus MLP, negative-inside SDFs, and initial expert budgets `K = 16, 32, 64, 128, 256, 512`.

## Setup and test

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
pytest -q
```

Some systems also need `python -m pip install rtree` for mesh proximity queries.

## Data pipeline

```python
from moe_sdf.data import PipelineConfig, build_batch, load_mesh_samples

config = PipelineConfig(surface_samples=20_000, query_samples=100_000,
                        near_surface_fraction=.70, expert_count=64, seed=0)
points, normals, sdf_fn, metadata = load_mesh_samples("mesh.obj", 20_000, seed=0)
train = build_batch(points, normals, sdf_fn, config)
```

Create validation/test batches with 10,000/20,000 queries and distinct frozen seeds. Meshes are centered, fit into the unit ball, and required to be watertight so SDF signs are reliable.

## Baseline

```python
import torch
from moe_sdf.models import SDFMLP
from moe_sdf.training import Trainer

model = SDFMLP()
trainer = Trainer(model, torch.optim.Adam(model.parameters(), lr=1e-4), eikonal_weight=.1)
loss = trainer.step(model, train.query_points, train.signed_distances)
```

Keep the Eikonal weight, queries, budget, and evaluator identical in baseline/MoE comparisons.

## Frozen Person A / Person B contract

Person A subclasses `ExpertBank` and returns one value per query/expert:

```python
expert_values = expert_bank(queries, expert_points, expert_normals)  # [B,K]
```

Person B subclasses `Router`; every row must be normalized:

```python
weights = router(queries, expert_points)                 # [B,K]
prediction = aggregate_experts(expert_values, weights)  # [B,1]
```

The reference end-to-end model uses parameter-free tangent-plane experts and distance routing:

```python
from moe_sdf.models import DistanceRouter, MixtureSDF, TangentPlaneExperts
model = MixtureSDF(TangentPlaneExperts(), DistanceRouter())
prediction = model(train.query_points, train.expert_points, train.expert_normals)
```

Person A can replace expert sampling and the expert bank. Person B can replace the router. Do not change shapes, coordinate normalization, sign convention, splits, or timing protocol without an agreed contract version change.

## Next steps

1. Run the analytic sphere tests; then train the MLP on sphere queries.
2. Add box and torus checks and visually inspect their zero level sets.
3. Preprocess a small watertight ShapeNet subset with fixed seeds.
4. Person A adds learned local corrections behind `ExpertBank`.
5. Person B adds learned, distance-aware, then sparse attention behind `Router`.
6. Compare identical queries using MAE, RMSE, Eikonal error, reconstructed-surface metrics, latency, parameter count, peak memory, and training time.
