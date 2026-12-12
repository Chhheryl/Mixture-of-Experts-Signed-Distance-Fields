# Router, aggregation and linear attention (Person B)

**Scope.** Every result in this section uses **tangent-plane experts only**,
`v_j(x) = n_jᵀ(x − p_j)`, with experts chosen uniformly at random from the
surface samples (the reference sampler in `moe_sdf.data.select_experts`). The
learned expert corrections `MLP_j(x)` and better expert sampling are Person A's
part (issue #1) and are not included. Unless stated otherwise: K = 64 experts,
3,000 Adam steps, batch 256, Eikonal weight 0.1, router learning rate 1e-2,
global-MLP learning rate 1e-3, 3 seeds. MAE is mean absolute SDF error on
held-out queries (70% near-surface, 30% uniform in [−1.1, 1.1]³).

## 1. Routers

All routers return weights `a(x, j)` of shape `[B, K]` whose rows sum to 1, and
the prediction is `Σ_j a(x, j) v_j(x)`.

| Router | Score for expert j | Parameters |
|---|---|---|
| Uniform | constant | 0 |
| Distance | `−‖x − p_j‖² / τ` | 0 |
| Learned (spec, Eq. 3) | `q(x)ᵀk_j / (√D τ)` | 256 |
| Distance-modulated | learned score `− λ‖x − p_j‖²`, λ ≥ 0 learnable | 257 |
| Top-m / KD-tree | learned score over the m best / m nearest experts | 256 |
| Anchor kernel (Sec. 4) | `log Σ_r φ_q,r(x) φ_k,r(p_j)` | 34,816 (R = 256) |

## 2. Why the learned router initially failed

In the first experiments the learned router was indistinguishable from the
uniform router (sphere MAE 1.003 vs 1.010). Two problems in the training script
caused this:

1. **Undertraining.** 300 Adam steps at learning rate 1e-4 move a weight by at
   most about 0.03, but sharp routing needs scores of order 10–100. The attention
   entropy stayed at ln 64 = 4.16, i.e. exactly uniform.
2. **`--temperature 0.1` was never passed** to the learned routers, so they ran at
   τ = 1.

With 3,000 steps, a router learning rate of 1e-2 and τ = 0.1, the learned router
beats distance routing by 2×:

| Method (sphere, 3 seeds) | MAE before fix | MAE after fix | Eikonal error after |
|---|---|---|---|
| Global MLP | 0.010 | 0.0058 ± 0.0042 | 0.028 |
| KD-tree learned | 0.262 | 0.0299 ± 0.0008 | 0.0037 |
| Distance-modulated | 0.461 | 0.0304 ± 0.0007 | 0.0056 |
| Learned | 1.003 | 0.0307 ± 0.0006 | 0.0066 |
| Distance | 0.061 | 0.0610 ± 0.0013 | 0.022 |
| Uniform | 1.010 | 1.0104 ± 0.0023 | 0.883 |

Sources: `results/trained_router_comparison.csv` (before),
`results/router_fix_v1.csv` (after).

## 3. Post-hoc linearization of a trained router does not work

The obvious way to make querying independent of K is to replace
`exp(qᵀk)` by a feature map `φ(q)ᵀφ(k)` after training, and cache
`Σ_j φ(k_j) c_jᵀ`. Trained routers are sharp: the largest attention score on
the sphere is 238–254. At that scale neither feature map is accurate
(`results/linearization_diagnostic.csv`, 3 seeds, test MAE):

| Approximation of the trained softmax router | MAE vs exact router | MAE vs true SDF |
|---|---|---|
| Exact softmax (reference) | 0 | 0.0307 |
| elu+1 features (D = 32) | 0.732 ± 0.020 | 0.763 |
| FAVOR+ orthogonal random features, m = 64 | 0.381 ± 0.142 | 0.412 |
| FAVOR+, m = 1,024 | 0.333 ± 0.150 | 0.364 |
| FAVOR+, m = 4,096 | 0.292 ± 0.145 | 0.323 |

FAVOR+ is unbiased, but its variance grows like `exp(‖q‖²)`, so adding features
helps only slowly. Reproduce with `python scripts/diagnose_linearization.py`.

## 4. Exact K-independent attention: the anchor kernel

Instead of approximating softmax, we **train** a router whose kernel factorizes
exactly:

```
κ(x, p_j) = Σ_r exp(−β_r‖x − c_r‖² + a_r(x)) · exp(−β_r‖p_j − c_r‖² + b_r(p_j))
a(x, j)   = κ(x, p_j) / Σ_l κ(x, p_l)
```

The anchors `c_r`, localities `β_r > 0` and two small MLPs `a`, `b` are learned.
Both factors are positive, so this is a valid attention, and
`κ = φ_q(x)ᵀφ_k(p_j)`. The squared-distance terms make every anchor local, so
this is also a distance-modulated attention.

For any separable expert bank, `v_j(x) = u(x)ᵀc_j` (tangent planes:
`u = [x, 1]`, `c_j = [n_j, −n_jᵀp_j]`, d = 4), the prediction regroups as

```
ŝ(x) = φ_q(x)ᵀ S u(x) / φ_q(x)ᵀ z,   S = Σ_j φ_k(p_j) c_jᵀ  (R × d),   z = Σ_j φ_k(p_j)
```

- **Cache build:** O(K·R·d) time, O(R·d) memory, once per trained model.
- **Query:** O(R·d) plus the query MLP, independent of K.
- **Exactness:** the cached model matches the dense model to about 1e-7 in
  every run (largest gap on Thingi: 6e-8). Per-anchor key offsets are folded
  into the query factor so that no anchor underflows.

`AnchorKernelLinearSDF` accepts any `SeparableExpertBank`. Tests check
exactness for tangent planes and for a random bank with d = 24.

### Collapse and load balancing

Without regularization the anchor kernel occasionally collapsed onto a single
expert: 2 of 39 runs (Thingi 61792 seed 2: entropy 0.007, 95% dead experts, MAE
0.58; sphere R = 64 seed 1: MAE 0.98). Adding a balance penalty
`w · (K Σ_j u_j² − 1)`, where `u_j` is the batch-mean weight of expert j, fixes it:

| Balance weight w (Thingi, 10 meshes × 3 seeds) | MAE | Std | Worst run | Dead experts |
|---|---|---|---|---|
| 0 | 0.0448 | 0.103 | 0.583 | 14% |
| 0.01 | 0.0425 | 0.047 | 0.199 | 7% |
| **0.1 (default)** | **0.0251** | **0.017** | **0.086** | **0%** |

## 5. Thingi10K subset results

10 watertight Thingi10K meshes (`data/thingi10k_subset/manifest.csv`), 3 seeds:

| Method | Params | MAE | Std | RMSE | Eikonal | Dead experts |
|---|---|---|---|---|---|---|
| Global MLP | 33,665 | **0.0092** | 0.0044 | 0.0131 | 0.067 | — |
| Anchor kernel (w = 0.1) | 34,816 | 0.0251 | 0.0173 | 0.0475 | 0.167 | 0% |
| Distance-modulated | 257 | 0.0684 | 0.0232 | 0.1158 | 0.260 | 18% |
| Learned | 256 | 0.0859 | 0.0289 | 0.1350 | 0.248 | 26% |
| Top-m learned (m = 16) | 256 | 0.0909 | 0.0328 | 0.1459 | 0.229 | 31% |
| KD-tree learned (m = 16) | 256 | 0.0953 | 0.0290 | 0.1602 | 0.203 | 6% |
| Distance | 0 | 0.1341 | 0.0270 | 0.2125 | 0.484 | 0% |
| Uniform | 0 | 0.3413 | 0.1088 | 0.4431 | 0.888 | 0% |

Sources: `results/thingi10k_subset/anchor_v1.csv` (all methods except the
anchor kernel) and `anchor_bal1.csv` (anchor kernel with w = 0.1).

The anchor kernel is the best mixture of experts, but the global MLP still
wins by about 3×. With flat tangent-plane experts, this gap is expected.

### Surface quality

Marching cubes on a 128³ grid over [−1.1, 1.1]³; 30,000 surface samples per
shape; IoU on 100,000 uniform points in each shape's padded bounding box
(`results/thingi10k_subset/shape_v1.csv`, 10 meshes × 3 seeds). Chamfer-L1 is
the symmetric mean nearest-neighbor distance. Normal consistency is the mean
|cos| to the nearest neighbor's normal.

| Method | MAE | Chamfer-L1 | Hausdorff | Normal consistency | IoU |
|---|---|---|---|---|---|
| Global MLP | **0.0092** | **0.016** ± 0.008 | **0.117** | **0.853** | **0.718** |
| Anchor kernel | 0.0260 | 0.035 ± 0.038 | 0.307 | 0.809 | 0.660 |
| Distance-modulated | 0.0675 | 0.113 ± 0.038 | 0.779 | 0.563 | 0.399 |
| Top-m learned | 0.0908 | 0.136 ± 0.053 | 0.785 | 0.570 | 0.377 |
| Learned | 0.0874 | 0.138 ± 0.045 | 0.825 | 0.555 | 0.388 |
| KD-tree learned | 0.0959 | 0.153 ± 0.050 | 0.970 | 0.551 | 0.402 |
| Distance | 0.1341 | 0.208 ± 0.058 | 1.005 | 0.639 | 0.403 |
| Uniform | 0.3413 | 0.704* | 1.509* | 0.570* | 0.311 |

\*The uniform router produced no zero crossing in 17 of 30 runs; its surface
metrics average only the 13 runs with a surface.

The surface metrics rank the methods the same way as MAE. The anchor kernel
comes close to the global MLP in IoU on most meshes (for example 0.93 vs 0.95
on 133991, 0.91 vs 0.93 on 34785), and the cached version gives identical
surfaces. Two meshes are hard for every method: 295746 is flat (14% thickness)
and 61792 is a thin-walled shell (0.8% of its bounding box is inside), with
global-MLP IoU of 0.20 and 0.09.

**Reproducibility.** This run repeats the configuration of Table 5 after a
refactor that computes tangent planes as a matrix product. The global MLP and
the parameter-free routers reproduce exactly. Individual learned-router runs
differ by up to 0.03 MAE, because training amplifies floating-point rounding
differences, but method means change by only 0.001–0.004. Compare learned
routers by means over seeds and meshes, not by single runs.


## 6. Scaling with K and R (sphere)

| K | Distance | Learned softmax | Anchor kernel (R = 256, w = 0) |
|---|---|---|---|
| 16 | 0.132 | 0.120 | 0.153 ± 0.071 |
| 32 | 0.086 | 0.065 | 0.067 ± 0.007 |
| 64 | 0.061 | 0.031 | 0.041 ± 0.010 |
| 128 | 0.054 | 0.016 | 0.033 ± 0.022 |
| 256 | 0.052 | 0.009 | 0.022 ± 0.003 |
| 512 | 0.051 | **0.0058** | 0.030 ± 0.018 |

The softmax router keeps improving with K and reaches the global MLP (0.0058)
at K = 512, even with flat experts. Distance routing levels off at K ≈ 128. The
anchor kernel levels off at about 0.02–0.03 (Sec. 7).

| R (K = 64, sphere) | w = 0 | w = 0.01 | w = 0.1 |
|---|---|---|---|
| 16 | 0.104 | 0.098 | 0.120 |
| 64 | 0.365 ± 0.54 (one collapsed run) | 0.042 | 0.044 |
| 256 | 0.041 | 0.037 | 0.040 |
| 1024 | 0.032 | 0.032 | 0.041 |

Sources: `results/sweeps/`.

## 7. Closing the anchor kernel's gap at large K

One factor at a time against the default anchor kernel (random-surface
anchors, R = 256, balance weight 0.1); sphere 3 seeds, Thingi 3 meshes × 3
seeds (`results/anchor_gap/`, `scripts/sweep_anchor_gap.sh`). Mean MAE:

| Variant | Sphere K=64 | K=256 | K=512 | Thingi-3 K=64 | K=256 | K=512 |
|---|---|---|---|---|---|---|
| Default | 0.0405 | 0.0271 | 0.0260 | 0.0179 | 0.0193 | 0.0181 |
| Distillation from softmax (KL weight 1) | **0.0312** | **0.0111** | **0.0095** | 0.0616 | 0.0667 | 0.0704 |
| Balance weight 0.03 | 0.0340 | 0.0167 | 0.0163 | 0.0218 | 0.0173 | 0.0186 |
| Balance weight 0.3 | 0.0545 | 0.0422 | 0.0404 | 0.0196 | 0.0205 | 0.0214 |
| Farthest-point anchors | 0.0402 | 0.0269 | 0.0260 | 0.0175 | 0.0177 | 0.0188 |
| R = K | 0.0428 | 0.0271 | 0.0252 | 0.0232 | 0.0193 | 0.0172 |
| R = 2K | 0.0400 | 0.0267 | 0.0248 | 0.0192 | **0.0172** | **0.0171** |
| *Softmax router (reference)* | *0.0307* | *0.0091* | *0.0058* | *0.0754 (K=64)* | | |

On Thingi, the standard deviation over 9 runs is about 0.006–0.009 (about
0.002–0.003 standard error) for every variant except distillation (about 0.02).

- **Distillation closes most of the sphere gap** (0.026 → 0.0095 at K = 512,
  against the teacher's 0.0058), but **it hurts on Thingi** (0.018 → 0.06–0.07,
  with up to 17% dead experts). The student copies its teacher, and on Thingi
  the softmax teacher is itself 4× worse than the anchor kernel. Distillation
  only pays off where the softmax router is better.
- **A lower balance weight (0.03) helps on the sphere** but shows dead experts
  and more spread on Thingi. A higher one (0.3) hurts on both.
- **Farthest-point anchors and R = 2K** change Thingi MAE by at most about 0.002,
  which is within one standard error.
- On Thingi, the anchor kernel doesn't improve with K at all (about 0.018 from
  K = 64 to 512), unlike on the sphere. With flat experts the remaining error
  isn't a routing problem there.

**Decision:** keep the defaults. No variant improves on Thingi without causing
dead experts or a regression. Revisit distillation once the experts are
learned and the softmax router may become the stronger teacher.

Apart from the distillation runs, no run collapsed (252 runs in 42 jobs).
Three jobs first crashed with NaN gradients; the cause was `torch.cdist`'s
double backward (Sec. 10), and the reruns after the fix are the ones reported.


## 8. Query latency

Idle machine, 4 torch threads, 4,096 queries, median of 30 runs
(`results/timing/latency_idle.csv`). Weights are random; latency doesn't
depend on them.

| K | Dense learned | KD-tree (m = 16) | Spatial cells | elu+1 cache | Anchor cache R = 16 | R = 256 | R = 1024 |
|---|---|---|---|---|---|---|---|
| 64 | 0.90 ms | 7.2 | 702 | 0.24 | 0.49 | 1.95 | 7.3 |
| 512 | 6.8 | 10.2 | 809 | 0.26 | 0.54 | 2.06 | 7.6 |
| 4,096 | 64.3 | 16.4 | 1,305 | 0.28 | 0.53 | 2.19 | 7.8 |
| 32,768 | 476 | — | — | 0.27 | 0.56 | 2.17 | 7.8 |

The global MLP takes 1.73 ms. The anchor cache's query time stays flat from
K = 16 to 32,768. It costs about 2 ms at R = 256 and is faster than dense
attention from K ≈ 256 on, about 220× faster at K = 32,768. Building the cache
takes 19 ms at K = 32,768, R = 256. Spatial-cell retrieval is too slow and is no
longer a default method. The load average rose from about 2.5 to 8 during the
run; medians were stable, but treat the timings as relative.

## 9. Baseline tuning

The global MLP was tuned on validation MAE (3 Thingi meshes, seed 0,
`results/tuning/`):

| Steps | lr 3e-4 | lr 1e-3 | lr 3e-3 |
|---|---|---|---|
| 3,000 | 0.0139 | **0.0096** | 0.0098 |
| 10,000 | 0.0077 | 0.0069 | **0.0068** |

At the 3,000-step budget used throughout, the default learning rate (1e-3) is
already the best. With 10,000 steps the baseline improves by another 30%, so
the final comparison should give **all** methods the longer budget. A
parameter-matched 185-parameter MLP (`global_mlp_small`, width 8) has test MAE
0.0318 at 3,000 steps / lr 1e-3. On the same 3 meshes and budget, the
256-parameter learned and distance-modulated routers with flat experts reach
0.075 and 0.062, so a tiny MLP beats them; their few parameters do far less
work than the anchor kernel's (0.020 on those meshes).

## 10. Numerical bug fixed during this work

Eikonal training differentiates through `∂a(x, j)/∂x`. `torch.cdist`'s
backward divides by the Euclidean distance, so its double backward returned
NaN when a query came very close to an anchor or expert. This crashed 3 of 42
anchor-gap jobs; anomaly detection traced it to `EuclideanDistBackward0`.
All distance-based routers now use a square-root-free `squared_distances`, and
a second-order test covers it. Results computed earlier with `cdist` are
numerically equivalent wherever they didn't produce NaN.

## 11. Limitations and next steps

- Every MoE result uses flat experts. The gap to the global MLP is expected to
  shrink with Person A's separable corrections (issue #1); the cache stays exact
  for any `SeparableExpertBank`.
- The final protocol should use 10,000 steps for every method (Sec. 9).
- ShapeNet is not evaluated yet. The preparation pipeline
  (`scripts/prepare_shapenet.py`, winding-number watertighting) is ready, but
  the download failed and must be redone.
