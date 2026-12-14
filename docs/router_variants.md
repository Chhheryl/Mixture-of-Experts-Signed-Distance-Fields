# Router variants

All routers implement `Router.forward(queries, expert_points)`:

- `queries`: query coordinates with shape `[B, 3]`.
- `expert_points`: expert coordinates with shape `[K, 3]`.
- Return value: dense weights with shape `[B, K]`; every row sums to one over the `K` experts.

The weights combine with expert predictions `[B, K]` through `aggregate_experts` to produce an SDF prediction `[B, 1]`.

## TopKRouter sparse wrapper

`TopKRouter(base_router, top_m)` wraps any dense router. It selects the `m` largest weights, renormalizes them to sum to one, and sets all other entries to zero. Its ordinary `forward` still returns dense `[B, K]` weights, preserving the existing router contract. `route_selected` returns compact `[B, m]` expert indices and weights.

The routing work is still dense: the base router scores all `K` experts, so top-`m` does not remove the `O(K)` scoring cost. `MixtureSDF` uses the compact route to evaluate only selected experts when the expert bank provides `forward_selected`. `TangentPlaneExperts` implements this path; other expert banks currently use the dense fallback. This can reduce expert evaluation work, but does not by itself reduce candidate retrieval or routing cost.

The proposed values of `top_m` are `4`, `8`, `16`, `32`, and `64`; `top_m` must be positive and no larger than `K`.

## KD-tree and spatial-cell retrieval

`KDTreeRetriever` and `SpatialCellRetriever` retrieve candidate expert indices before routing. Both are built once from the expert locations, then queried for each batch. They can be paired with `RetrievedRouter(base_router, retriever, candidate_count)`. That router scores only the retrieved candidates, normalizes their weights, and scatters them into the dense `[B, K]` contract. `MixtureSDF` consumes the compact indices and evaluates only those experts when supported.

- `KDTreeRetriever(expert_points)` uses SciPy's CPU `cKDTree` to retrieve exact nearest candidates. Retrieval transfers query coordinates to CPU, so end-to-end latency must include that overhead.
- `SpatialCellRetriever(expert_points, cell_size)` bins expert coordinates into a uniform grid. By default it visits occupied cells by their lower-bound distance and returns exact nearest candidates. Setting `search_radius` limits lookup to a local cell neighborhood for faster approximate retrieval; if that neighborhood has too few experts, it falls back to exact search. The `cell_size` and radius trade index size and retrieval work against candidate locality. In the current pure-Python implementation it costs 0.5–1.3 s per 4,096-query call (`results/timing/latency_idle.csv`), so it is no longer a default method in `train_router_comparisons.py`; use `KDTreeRetriever`, which returns the same candidates.

The exact mode returns the nearest `candidate_count` experts. Fixed-radius mode returns the nearest candidates within its neighborhood and may differ from global nearest neighbors. Both modes use an index built from fixed expert locations; rebuild it if locations change. Unlike top-`m` over dense scores, candidate retrieval can avoid scoring all `K` experts; its index construction and query overhead must be measured separately from expert evaluation.

## SeparableLinearAttentionSDF

This inference model approximates softmax attention with a positive feature map, `phi(z) = elu(z) + 1`, and caches expert-side sufficient statistics. It currently supports the tangent-plane expert bank. The geometric expert value is separable:

\[
n_j^\top(x-p_j) = u(x)^\top b_j,
\qquad u(x)=[x,1],\quad b_j=[n_j,-n_j^\top p_j].
\]

With query/key features `q` and `k`, the approximate attention kernel is
`exp(q^T k / (sqrt(D) * temperature)) ~= phi(q)^T phi(k)`. Cache

\[
S=\sum_j \phi(k_j)b_j^\top,\qquad z=\sum_j\phi(k_j),
\]

then predict

\[
\hat s(x)=\frac{\phi(q(x))^\top S u(x)}{\phi(q(x))^\top z}.
\]

The one-time cache build is `O(K r d)` and uses `O(r d + r)` memory, with basis dimension `d=4` for tangent planes and feature-map dimension `r=D` without modulation (`r=D+4` with modulation). Query evaluation is `O(r d)` and independent of `K` for fixed dimensions. For nonnegative distance strength `lambda`, augmented query/key vectors encode `q^T k / (sqrt(D) temperature) + 2 lambda x^T p - lambda ||p||^2`; the omitted `-lambda ||x||^2` is constant over experts and cancels in softmax normalization.

Call `build_cache(expert_points, expert_normals)` after router training and before inference. Rebuild the cache whenever router parameters or expert context changes. This model returns approximate outputs and is not a replacement for exact attention during training. Compare approximation error against exact attention on frozen activations.

## Reproducible synthetic comparison

Run `python scripts/compare_routers.py` to write `results/router_comparison.csv` and `results/linear_attention_comparison.csv` for `K = 16, 32, 64, 128, 256, 512`. The script uses fixed-seed synthetic sphere points, radial normals, and query points; it reports deviation from dense distance routing, retrieval and index-build time, end-to-end latency, estimated index storage, cache build time, exact/approximate attention latency, and approximation errors. It sweeps candidate counts `m` in 4, 8, 16, 32, and 64 where `m <= K`; feature dimensions 16, 32, and 64; and distance modulation 0 and 0.25 by default. Learned routers are randomly initialized and frozen; this is a routing/systems diagnostic, not a trained-model accuracy result or a ShapeNet/Thingi10K evaluation. Spatial-cell index storage is estimated from Python object sizes; KD-tree storage uses an approximate node-size estimate. Use `--device`, `--batch-size`, `--repeats`, `--ks`, `--feature-dims`, and `--output-dir` to configure runs.

For trained comparisons, run `python scripts/train_router_comparisons.py`. By default it trains three seeds on analytic spheres and compares the regular SDF MLP with uniform, distance, learned, distance-modulated, top-`m`, KD-tree, and spatial-cell learned routing. It also evaluates the cached linear-attention approximation using the trained learned router. The output CSVs report test MAE/RMSE, Eikonal error, parameter count, training time, timing mean/median/p95, attention entropy, expert utilization, optional CUDA peak memory, validation curves, and linear approximation error. Each seed saves a JSON config containing the settings and SHA-256 hashes of its surface, expert, query splits, and source files; metadata sidecars record software/device details, Git revision, and dirty-worktree state. All variants use the same frozen samples and seeded minibatch schedule. Supply watertight meshes with `--mesh path/to/a.obj path/to/b.obj` to run the same protocol on those inputs. `load_mesh_samples` requires a working Trimesh proximity backend (commonly `rtree`). Mesh runs should use the same explicit mesh list and seeds for comparable results.

## UniformRouter

The uniform router ignores the coordinates and gives every expert equal weight:

\[
w_{bj} = \frac{1}{K}.
\]

It is a negative control for measuring the benefit of spatial or learned routing. It has no parameters.

## DistanceRouter

The distance router scores each expert using squared Euclidean distance from the query:

\[
s_{bj} = -\frac{\lVert x_b-p_j\rVert_2^2}{\tau},
\qquad
w_{bj} = \operatorname{softmax}_{j}(s_{bj}).
\]

`temperature` (`tau`, default `0.1`) controls how concentrated the weights are. Lower temperatures favor the nearest experts more strongly. This is the fixed, nonlearned spatial baseline.

## LearnedRouter

The learned router projects queries and expert coordinates to learned features:

\[
q_b=f_q(x_b), \qquad k_j=f_k(p_j), \qquad
s_{bj}=\frac{q_b^\top k_j}{\sqrt D\,\tau}, \qquad
w_{bj}=\operatorname{softmax}_{j}(s_{bj}).
\]

The current projections are trainable linear layers from 3D coordinates to `feature_dim` (`D`, default `32`). `temperature` (`tau`, default `1.0`) adjusts the score sharpness. This model tests whether learned query-key compatibility improves routing over fixed distance weighting.

## DistanceModulatedRouter

Distance-modulated attention augments learned attention with an explicit spatial penalty:

\[
s_{bj}=\frac{q_b^\top k_j}{\sqrt D\,\tau}
       -\lambda\lVert x_b-p_j\rVert_2^2,
\qquad
w_{bj}=\operatorname{softmax}_{j}(s_{bj}).
\]

It accepts the same `feature_dim` and `temperature` as `LearnedRouter`, plus `modulation_strength` (`lambda`, default `1.0`). By default, `lambda` is fixed. Set `learnable_modulation=True` to learn a nonnegative strength during training. This lets the router learn query-key compatibility while retaining an explicit preference for nearby experts.

## Example

```python
from moe_sdf.models import (
    DistanceModulatedRouter,
    LearnedRouter,
    KDTreeRetriever,
    MixtureSDF,
    RetrievedRouter,
    SpatialCellRetriever,
    TangentPlaneExperts,
    TopKRouter,
    UniformRouter,
)

model = MixtureSDF(
    TangentPlaneExperts(),
    RetrievedRouter(
        DistanceModulatedRouter(feature_dim=32, modulation_strength=0.5),
        KDTreeRetriever(expert_points),
        candidate_count=8,
    ),
)
prediction = model(queries, expert_points, expert_normals)  # [B, 1]
```

## AnchorKernelRouter and AnchorKernelLinearSDF (exact linear attention)

Post-hoc linearization of a *trained* softmax router does not work: trained routers are sharp (scores up to ~255 on the sphere), so the elu+1 map misses exact attention by ~0.73 MAE, and FAVOR+ positive orthogonal random features miss it by 0.38 ± 0.14 (m=64) to 0.29 ± 0.15 (m=4096), about 10x the exact router's 0.031 test MAE (their variance grows like `exp(||q||^2)`). Reproduce with `python scripts/diagnose_linearization.py` (`results/linearization_diagnostic.csv`, 3 seeds; an earlier figure of ~0.97 came from a flawed scratch implementation). Instead, train with a kernel that factorizes by construction:

\[
\kappa(x,p_j)=\sum_{r=1}^{R}\exp\!\big(-\beta_r\lVert x-c_r\rVert^2+a_r(x)\big)\,
\exp\!\big(-\beta_r\lVert p_j-c_r\rVert^2+b_r(p_j)\big),\qquad
w_{xj}=\frac{\kappa(x,p_j)}{\sum_l\kappa(x,p_l)}.
\]

The anchors `c_r` (initialized from random surface points), localities `beta_r` and the MLPs `a`, `b` are all learned. Because `kappa = phi_q(x)^T phi_k(p_j)` with positive features, `AnchorKernelLinearSDF.build_cache` stores `sum_j phi_k(p_j) [n_j, -n_j^T p_j]^T` and `sum_j phi_k(p_j)`. Inference is then **exact** (cache vs. dense agreement ~1e-7), with an `O(K R)` cache build and `O(R)` per query. Per-anchor key offsets are moved into the query factor so that no anchor underflows.

Sphere, K=64, R=256, 3 seeds: MAE 0.041 vs. 0.031 for the exact softmax router; elu+1 on the softmax router gives 0.76. Query latency for 4096 queries stays at 3–5 ms from K=64 to 32768, while dense attention grows from 4 ms to 800 ms.

### Collapse and load balancing

Without regularization, the anchor kernel occasionally collapses onto a single expert (2 of 39 runs; e.g. Thingi 61792 seed 2: entropy 0.007, 95% dead experts, MAE 0.58). Training therefore adds `balance_weight * (K * sum_j u_j^2 - 1)`, where `u_j` is the batch-mean weight of expert `j`; the penalty is 0 for uniform usage. The default `--balance-weight 0.1` is applied only to `--balance-methods` (default `anchor_kernel`). On the 10-mesh Thingi subset (3 seeds) it changes anchor-kernel MAE from 0.0448 ± 0.103 (max 0.58) to 0.0251 ± 0.017 (max 0.086) with no dead experts; on the sphere R sweep it removes the R=64 collapse (0.365 ± 0.54 to 0.044 ± 0.002). Initializing anchors at expert locations (`--anchor-init experts`) also avoided collapse in single runs but left 5–19% dead experts and was worse when combined with balancing.

## Separable expert banks (issue #1)

`SeparableExpertBank(ExpertBank)` is the proposed interface for learned expert corrections: `query_basis(queries) -> [B, d]` depends only on the query, `expert_coefficients(points, normals) -> [K, d]` depends only on the expert, and `forward` / `forward_selected` are built from them, so the `[B, K]` contract is unchanged. `TangentPlaneExperts` implements it with `u = [x, 1]`, `c_j = [n_j, -n_j^T p_j]` (d = 4). `AnchorKernelLinearSDF(router, experts)` accepts any separable bank and stays exact (tested for tangent planes and a random d = 24 bank); it raises `TypeError` for a non-separable bank. Add a new bank to `EXPERT_BANKS` in `train_router_comparisons.py` and select it with `--experts`.

## Anchor-kernel variants

`train_router_comparisons.py` also offers `--anchor-init {surface, experts, fps}`, `--anchors-per-expert` (R = ratio · K) and the method `anchor_kernel_distill`, which first trains the exact softmax router and then adds `--distill-weight · KL(teacher || student)`. On the sphere, distillation lowers anchor-kernel MAE from 0.026 to 0.0095 at K = 512, but on Thingi it raises it from 0.018 to 0.06–0.07 because the softmax teacher is worse there. Farthest-point anchors and R = 2K are within noise. The defaults are unchanged; see `docs/report_router_section.md`, Sec. 7.

## Surface metrics

`--shape-metrics` adds marching-cubes Chamfer-L1/L2, Hausdorff, normal consistency and volumetric IoU (`moe_sdf.evaluation.surface_metrics`). The reference surface samples and IoU labels are built once per shape and seed and shared by every method. Chamfer distances include a sampling floor (about 0.0125 for 20k points on the unit sphere), so compare methods only at equal settings.

## Distances and second-order gradients

Distance-based routers use `squared_distances`, not `torch.cdist(...).square()`. Eikonal training differentiates through the router weights with respect to the query; `cdist`'s backward divides by the distance, and its double backward returned NaN when a query came close to an anchor or expert. This crashed 3 of 42 anchor-gap jobs.
