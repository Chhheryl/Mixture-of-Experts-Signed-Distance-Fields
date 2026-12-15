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

## Person A: work completed

Person A's work (research plan §3: representation, sampling, and experts; hypotheses H1–H3) is in two files next to the shared modules:

| File | Contents |
|---|---|
| `Part_A.ipynb` | The full, executed walkthrough: shared-file tour, stage-0 tests, pipeline, E0 baseline, samplers, A0–A3 experts, ablations, error analysis, write-up notes. |
| `person_a.py` | Every reusable function and class from the notebook, in one importable module for integration with Person B. `python person_a.py` runs a fast smoke test (no training, no disk writes). |
| `tests/test_person_a.py` | Unit tests for Person A's code: stage-0 signs and Eikonal, curvature bounds, samplers (distinct, seeded, FPS covers better than uniform), A0–A3 shape / zero-init / finite gradients, and A3 factors matching the explicit formula. They run with `pytest -q` alongside `test_foundation.py` in about 3 s. |
| `runs/` | Coverage, downstream and ablation CSVs, JSON run records, and model checkpoints for the results below. |

None of these files edit the shared modules. Helpers that probably belong in shared code are marked **[proposal for shared code]**. Run the notebook and `person_a.py` from the repo root. Both find `src/moe_sdf/` even if `pip install -e .` hasn't been run, and they also still work from a folder where the shared files sit loose.

### Deliverables (plan §3)

| Deliverable | Status | Where (`person_a.py` section / notebook §) |
|---|---|---|
| Reproducible data pipeline and baseline | Done on sphere/box/torus | §1–§7 / nb §3–§9 |
| Four sampling algorithms plus coverage study | Done (5 samplers) | §8–§10 / nb §10–§12 |
| Geometry-only, independent, shared, and separable experts | Done (A0–A3) | §11 / nb §13 |
| Sampling and architecture ablations with geometric error analysis | Done (1 seed) | §10, §12, §13 / nb §12, §14, §15 |

### Foundation (Week 1, priority tier P0)

- **Stage 0:** analytic sphere (off-origin), box and torus SDFs. Checks cover signs, the Eikonal property, gradient = outward normal, tangent-plane error growing as ‖δ‖², and a Marching Cubes floor at grids 64 and 128.
- **Mesh pipeline:** the shapes go through the real `load_mesh_samples` path. `check_normals` tests normal orientation (100% outward). Labels match the analytic SDFs with 0 sign disagreements.
- **Frozen splits:** `make_splits` / `prepare_object` build 100k / 10k / 20k queries with seeds 0 / 1 / 2. All splits of one object share the training expert set. Splits are cached to `data/processed/<name>.pt`.
- **Training and evaluation helpers** (they call the shared `Trainer.step` and `evaluate`):
  - `fit`: mini-batches, validation-based checkpoint selection, training time.
  - `full_evaluate`: near-surface and far strata, median/p95 latency, peak memory (GPU only), and Chamfer-L1, F-score@0.01/0.02 and normal consistency measured against the true surface.
  - `log_run`: one JSON record per run in `runs/`.
- **E0 baseline:** 3-128-128-128-1 Softplus, Adam with lr 1e-3, 2,000 steps, batch 8,192, Eikonal weight 0.1. Every MoE variant reuses this exact `fit` configuration (`BASELINE_CFG`).
- **ShapeNet / Thingi10K preprocessing:** `preprocess_collection` uses each mesh as-is, applies a light repair, or excludes it, and records why in a counts table. `preprocess_shapenet` / `preprocess_thingi10k` pick fixed-seed subsets. These were tested on a toy collection only; see open items.
- **Week-1 exit checklist** (`week1_checks`): all 10 gates pass.

### Samplers (A1)

Signature: `sampler(points, K, seed, curvature) -> indices [K]`. `with_experts(batch, ids)` puts the chosen experts into a batch and leaves queries and labels unchanged. Curvature is surface variation λ₃/Σλ over k = 16 neighbours (`surface_variation`).

| Sampler | Rule |
|---|---|
| `uniform` | control |
| `fps` | farthest point sampling |
| `kmeans` | Lloyd's k-means, each centroid snapped to its nearest surface point |
| `curvature` | probability ½·1/L + ½·κᵢ/Σκ |
| `curv_fps` | FPS weighted by (1 + κ̃), the proposed extension |

### Expert banks (A2): all subclass `ExpertBank`, all `[B,K]`

| Variant | Class | f_j(x) | Params (K = 64) |
|---|---|---|---|
| A0 | `TangentPlaneExperts` (shared) | n_jᵀ(x−p_j) | 0 |
| A1 | `IndependentExperts` | + one 3-16-16-1 MLP per expert | 22,592 |
| A2 | `SharedConditionalExperts` | + shared 24-32-32-1 MLP on (x−p_j, n_j, ‖x−p_j‖, κ_j, z_j ∈ ℝ¹⁶) | 2,913 |
| A3 | `SeparableExperts` | u(x)ᵀb_j, u = [x, 1, h_θ(x)], b_j = [n_j, −n_jᵀp_j, c_j] | 6,480 |

In every learned variant the last layer (and A3's `c_j`) starts at zero, so each one equals A0 at initialization and any improvement is learned. `make_bank(variant, K, expert_curvature)` builds any variant.

### Results so far

All results below use seed 0, the stage-0 shapes and the fixed `DistanceRouter`, with its temperature tuned on validation. CSVs are in `runs/`.

**Sampling (H2), `runs/sampling_coverage.csv` and `runs/sampling_downstream.csv`:**
- The model here is E1 (A0 + distance router), which has no trainable parameters, so only expert placement changes between runs.
- `fps` and `kmeans` have the best coverage and the lowest downstream error at every K in {16, 64, 256}. At K = 64, near-surface MAE is about 0.016 vs 0.030 for `uniform` on the sphere. This supports H2.
- `curvature` clumps experts and is worse than `uniform` in 7 of the 9 (object, K) settings.
- `curv_fps` covers high-curvature regions best but does not beat `fps` downstream.
- Error falls roughly as 1/K.

**Experts (H1, H3), K = 64 uniform experts, `runs/expert_ablation.csv`:**

| Near-surface MAE | sphere | box | torus | Params | Latency (ms / 4,096 queries) |
|---|---|---|---|---|---|
| E0 global MLP | 0.0031 | 0.0018 | 0.0043 | 33,665 | ~4.7 |
| A0 geometry only | 0.0296 | 0.0203 | 0.0299 | 0 | ~2.5 |
| A1 independent | 0.0075 | **0.0006** | **0.0005** | 22,592 | ~34 |
| A2 shared conditional | **0.0028** | 0.0035 | 0.0021 | 2,913 | ~53 |
| A3 separable | 0.0120 | 0.0022 | 0.0026 | 6,480 | ~2.7 |

- **H3 is supported.** Corrections cut A0's near-surface error by 2.5–55×.
- **H1 is partly supported:**
  - A0 alone loses to E0.
  - A1 beats E0 on the box and the torus (Chamfer 2.6× and 8× lower), at about 7× E0's latency.
  - A2 matches or beats E0 on the sphere and the torus with 11× fewer parameters.
  - A3 is the cheapest learned variant.
- **Error analysis (`error_by_curvature_and_coverage`):** A0's error grows 10–20× from the best-covered to the worst-covered quintile of queries. The corrections flatten that curve.
- **Known failure:** at the box's sharp edges, A0 + nearest-expert routing creates spurious surface fragments.

### Hand-off to Person B

- **Samplers:** any sampler can feed any router through `with_experts`, with no contract change.
- **A2:** gets per-expert curvature in its constructor, so `ExpertBank.forward(queries, P, N)` is unchanged.
- **A3:** `SeparableExperts.factors(x, P, N)` returns `u [B, 4+D]` and `b [K, 4+D]`, where the expert values are `u @ b.T`. The linear-attention cache is S = Σ_j φ(k_j) b_jᵀ and must be rebuilt whenever `c_j` changes.
- **Router baseline:** all of Person A's results use the fixed distance router. They are a lower bound on what the experts can do with a learned or distance-modulated router (E3–E5).
- **Contract items to agree:**
  - a sampler argument for `build_batch`, or moving `make_splits` into `data.py`;
  - a contract version for A3 factors and sparse top-m routing;
  - merging `fit`, `full_evaluate` and `log_run` into `training.py` / `evaluation.py`.

### Open items for Person A

1. **ShapeNet and Thingi10K have not been run** (the handout requires them). Set `SHAPENET_ROOT` / `THINGI10K_ROOT` in notebook §8, or call `preprocess_shapenet` / `preprocess_thingi10k`. Then add the processed objects in nb §10 and rerun §10–§15. Report the as-is / repaired / excluded counts.
2. **Seeds:** rerun the ablations with `SEEDS = (0, 1, 2, 3, 4)` and report mean ± std. Extend `K_SWEEP` to 16–512.
3. **Proposed settings to label in the report:**
   - A2 width 32 instead of 64 (chosen for CPU time);
   - k = 16 neighbours for curvature;
   - the 50/50 mix in `curvature` and α = 1 in `curv_fps`;
   - the temperature grid.

   All timings are on CPU, and peak memory is measured on GPU only.

### Package modules (moved from `person_a.py`)

The expert banks, samplers and curvature are also importable from the package, so other code doesn't need `person_a.py` on the path:

| Module | Contents |
|---|---|
| `moe_sdf.experts` | `IndependentExperts` (A1), `SharedConditionalExperts` (A2), `SeparableExperts` (A3), `make_bank("a0"–"a3", K, curvature)` |
| `moe_sdf.sampling` | `surface_variation`, the five samplers, `SAMPLERS` |

Parameter names are unchanged, so `person_a.py` checkpoints load with `load_state_dict`. Differences: A1 and A2 add `forward_selected` (top-m / retrieval routers evaluate only the routed experts), and A3 subclasses `SeparableExpertBank`, so the exact anchor-kernel cache uses it directly (`factors()` is kept). Tests check that outputs and sampler indices match `person_a.py` exactly. `person_a.py` and the notebook are unchanged; they can switch to these imports once agreed.

## Next steps

1. ~~Run the analytic sphere tests; then train the MLP on sphere queries.~~ Done (Person A).
2. ~~Add box and torus checks and visually inspect their zero level sets.~~ Done (Person A).
3. Preprocess a small watertight ShapeNet subset with fixed seeds. The code is ready (`preprocess_shapenet`), but the data has not been run yet.
4. ~~Person A adds learned local corrections behind `ExpertBank`.~~ Done: A1–A3.
5. Person B adds learned, distance-aware, then sparse attention behind `Router`.
6. Compare identical queries using MAE, RMSE, Eikonal error, reconstructed-surface metrics, latency, parameter count, peak memory, and training time. Person A's `full_evaluate` already reports all of these.
