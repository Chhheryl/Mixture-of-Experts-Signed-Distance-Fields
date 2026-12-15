# Mixture-of-Experts Signed Distance Fields

Data Mining, Fall 2026 — Project 2

## Team contributions

The work followed the two workstreams of our research plan. Ian Dickinson owned geometry, expert banks and expert sampling (hypotheses H1–H3). Cheryl Yan owned routing, aggregation and efficient inference (H4–H6), together with the shared training and evaluation code and the final experiments. We both wrote and reviewed the report.

**Cheryl Yan, UNI sy3199 — routing, aggregation, efficient inference, and the final experiments.**
- Built the shared code base (`src/moe_sdf`): the data contracts (tensor shapes, coordinate normalization to [−1, 1]³, negative-inside sign convention, fixed splits), mesh loading and SDF query sampling, the global-MLP baselines, the training loop, and the evaluation code (SDF error, Eikonal error, latency, and the marching-cubes Chamfer, Hausdorff, normal-consistency and IoU metrics).
- Designed and implemented all routers (Sec. 3.3): uniform, distance, learned softmax, distance-modulated, top-m, and KD-tree retrieval. Diagnosed and fixed the undertrained learned router.
- Designed the efficient-inference method (Secs. 3.4, 6): showed that approximating a trained softmax after training fails, and developed the anchor-kernel router with its exact, $K$-independent cache, the separable-expert interface it relies on, and the load-balancing penalty that prevents collapse.
- Integrated the expert banks into the training pipeline (including sparse evaluation of A1/A2) and moved the expert and sampler code into the package.
- Selected the Thingi10K subset, prepared and repaired the ShapeNet airplanes, tuned the learning rates of the baseline, routers and expert banks, and ran the final comparisons: routers with flat experts, routers × A1–A3 on Thingi10K, ShapeNet, the $K$/R sweeps, and the idle-machine latency benchmark.

**Ian Dickinson, UNI id2452 — expert representation and sampling.**
- Designed and implemented the four expert banks (Sec. 3.1): flat tangent planes (A0), independent per-expert MLPs (A1), a shared MLP conditioned on curvature and a learned expert embedding (A2), and the separable bank (A3) whose form makes the exact linear-attention cache possible. Zero-initialized every correction so each learned bank starts equal to A0.
- Implemented the five expert samplers (uniform, farthest-point, k-means, curvature, and curvature-weighted farthest-point, an extension of ours) and the surface-variation curvature estimate (Sec. 3.2).
- Ran the analytic-shape studies (sphere, box, torus): the sampling study across $K$ and the expert ablation (Secs. 5.4, 5.5), plus the coverage analysis and the early pipeline checks. Wrote the preprocessing utilities for ShapeNet and Thingi10K.
- Tested whether the sampling result carries over to real meshes: compared farthest-point with the default placement on all 10 Thingi10K meshes (A3 experts, anchor-kernel router), against a control run on the same machine, with a Wilcoxon signed-rank test (Sec. 5.4).
- In the process, found that results are not exactly reproducible across machines, which sets how small a difference our single-seed comparisons can resolve (Sec. 7).
- Drafted the text on expert banks and sampling.
- Reviewed the final report against the handout and corrected it. Fixed the description of the learned router (Sec. 3.3) and limited the routing claims (H4, H5) to the settings where they hold. Tuned the distance router's temperature on validation, with flat and with A3 experts (Sec. 5.1), and timed the A3 cache (Sec. 6.2). Added the hypothesis verdicts (Sec. 7) and the references.

## Code and materials

All code, results and figures are in the GitHub repository: <https://github.com/Chhheryl/Mixture-of-Experts-Signed-Distance-Fields>. Everything is also included in the submitted .zip.

- Package: [`src/moe_sdf/`](https://github.com/Chhheryl/Mixture-of-Experts-Signed-Distance-Fields/tree/main/src/moe_sdf), with [experts](https://github.com/Chhheryl/Mixture-of-Experts-Signed-Distance-Fields/blob/main/src/moe_sdf/experts.py), [samplers](https://github.com/Chhheryl/Mixture-of-Experts-Signed-Distance-Fields/blob/main/src/moe_sdf/sampling.py), [routers and anchor kernel](https://github.com/Chhheryl/Mixture-of-Experts-Signed-Distance-Fields/blob/main/src/moe_sdf/models.py), and [evaluation](https://github.com/Chhheryl/Mixture-of-Experts-Signed-Distance-Fields/blob/main/src/moe_sdf/evaluation.py).
- Main experiment script: [`scripts/train_router_comparisons.py`](https://github.com/Chhheryl/Mixture-of-Experts-Signed-Distance-Fields/blob/main/scripts/train_router_comparisons.py). Run scripts, the summary script and the figure script are in [`scripts/`](https://github.com/Chhheryl/Mixture-of-Experts-Signed-Distance-Fields/tree/main/scripts).
- Analytic-shape studies: [`person_a.py`](https://github.com/Chhheryl/Mixture-of-Experts-Signed-Distance-Fields/blob/main/person_a.py) and the notebook [`Part_A.ipynb`](https://github.com/Chhheryl/Mixture-of-Experts-Signed-Distance-Fields/blob/main/Part_A.ipynb), with outputs in [`runs/`](https://github.com/Chhheryl/Mixture-of-Experts-Signed-Distance-Fields/tree/main/runs).
- Results (CSV files with a metadata sidecar per run): [`results/`](https://github.com/Chhheryl/Mixture-of-Experts-Signed-Distance-Fields/tree/main/results). Figures: [`docs/figures/`](https://github.com/Chhheryl/Mixture-of-Experts-Signed-Distance-Fields/tree/main/docs/figures). Tests: [`tests/`](https://github.com/Chhheryl/Mixture-of-Experts-Signed-Distance-Fields/tree/main/tests).
- Data: the 10 Thingi10K meshes are in [`data/thingi10k_subset/`](https://github.com/Chhheryl/Mixture-of-Experts-Signed-Distance-Fields/tree/main/data/thingi10k_subset), with licenses in its manifest. ShapeNet meshes are not redistributed (ShapeNet's terms of use); [`scripts/prepare_shapenet.py`](https://github.com/Chhheryl/Mixture-of-Experts-Signed-Distance-Fields/blob/main/scripts/prepare_shapenet.py) rebuilds them from ShapeNetCore v2.

## Abstract

We replace the global MLP that regresses a signed distance field (SDF) with a mixture of $K$ local experts placed at points sampled from the surface. Each expert is a first-order tangent-plane approximation $n_j^\top(x - p_j)$ plus an optional learned correction, and an attention router combines them. We study four expert families (A0–A3), five expert samplers, six routers, and a linear-attention variant whose query cost does not depend on $K$. On 10 Thingi10K meshes and 10 ShapeNet airplanes, with every model trained under one protocol (10,000 steps, 3 seeds) and compared against a tuned global MLP, we find:

1. Learned corrections are essential, and with independent per-expert MLPs (A1) the mixture beats the global MLP. A1 with the anchor-kernel router has 35% lower error (MAE 0.0049 vs 0.0075) and wins on all 10 Thingi10K meshes; A1 with the distance router does so with a third fewer parameters on 9 of 10. Separable corrections (A3) cut the tangent-plane mixture's error 2.2–2.4× but stay behind the MLP: about 10% on Thingi10K and 32% on ShapeNet airplanes, where the MLP wins on every shape. A shared conditional MLP (A2) does worse than either.
2. Learned routing helps only with flat experts. There, the learned router beats a tuned distance router by 8% and distance modulation by 33%; an undertrained learned router was indistinguishable from uniform weighting. With learned corrections, plain distance weighting beats the learned router for every expert bank, and the routers differ much less.
3. Approximating a trained softmax router with random or elu+1 features after training fails (error 0.29–0.73), because trained attention is very sharp. Instead we train a router whose kernel factorizes exactly (the *anchor kernel*). With separable experts its cached form matches the full model to about 1e-7 and answers queries in constant time: about 2.2 ms per 4,096 queries from $K = 16$ to $K = 32{,}768$, versus 476 ms for dense attention at $K = 32{,}768$.
4. Farthest-point and k-means expert placement beat uniform random sampling for flat experts on the analytic shapes (about 35% lower near-surface error at $K = 64$). With A3 corrections and a trained router on Thingi10K, farthest-point placement gives no measurable gain (MAE 0.0080 vs 0.0081).

---

## 1. Introduction

A neural SDF $f_\theta(x) \approx s(x)$ stores a whole shape in one network. The handout asks whether a mixture of local experts can do better:

$$
\hat s(x) = \sum_{j=1}^{K} a(x, j)\,\big(\mathrm{MLP}_j(x) + n_j^\top(x - p_j)\big)
$$

where $p_j, n_j$ are $K \ll L$ points and normals sub-sampled from the surface, $\mathrm{MLP}_j$ corrects the first-order term, and $a(x, j)$ is an attention weight. The handout also asks for (i) a distance-modulated attention, (ii) sub-sampling methods that beat uniform random sampling, and (iii) a linear-attention variant with query time independent of $K$.

We tested seven hypotheses: H1 local geometry beats a global MLP; H2 representative sampling helps at fixed $K$; H3 nonlinear corrections help first-order experts; H4 learned attention beats distance weighting; H5 distance modulation helps; H6 separability plus linear attention removes $K$ from the query cost; H7 the integrated model improves the accuracy–efficiency trade-off.

## 2. Background

An SDF is negative inside a closed surface, positive outside, and has unit gradient almost everywhere. Neural SDFs regress it with an MLP [1], and training usually adds an Eikonal term $(\lVert\nabla\hat s\rVert - 1)^2$ [2]. Near a surface point $p$ with normal $n$, $s(x) \approx n^\top(x - p)$, with error growing as the squared distance from $p$. A mixture of experts combines several local predictors with a gating (routing) function [3, 4]; here the gate is softmax attention [5], which costs $O(K)$ per query. Linear attention replaces $\exp(q^\top k)$ by a feature map $\phi(q)^\top\phi(k)$, either deterministic such as elu+1 [6] or random features such as FAVOR+ [7], so that sums over keys can be precomputed. That alone does not remove $K$ when the values depend on the query, as the expert predictions do.

## 3. Method

### 3.1 Experts

| Variant | Expert value $f_j(x)$ | Parameters ($K = 64$) |
|-------|---------------|--------|
| A0 geometry only | $n_j^\top(x - p_j)$ | 0 |
| A1 independent | A0 + one 3-16-16-1 MLP per expert on $x - p_j$ | 22,592 |
| A2 shared conditional | A0 + one MLP shared by all experts on $(x - p_j,\, n_j,\, \lVert x - p_j\rVert,\, \kappa_j,\, z_j)$, with curvature $\kappa_j$ and a learned 16-d embedding $z_j$; width 32 | 2,913 |
| A3 separable | $u(x)^\top b_j$ with $u = [x, 1, h_\theta(x)]$, $b_j = [n_j, -n_j^\top p_j, c_j]$, $h_\theta: \mathbb{R}^3 \to \mathbb{R}^{16}$ | 6,480 |

Every learned variant starts equal to A0: the last layer of each correction, and A3's $c_j$, are zero-initialized, so any improvement is learned. Code: `src/moe_sdf/experts.py` (expert banks) and `src/moe_sdf/sampling.py` (samplers and curvature); the original research implementation is `person_a.py`.

### 3.2 Expert sampling

Each sampler picks $K$ of the $L$ surface points: `uniform` (control), `fps` (farthest-point sampling [8]), `kmeans` (Lloyd's k-means [9] with centroids snapped to the nearest surface point), `curvature` (probability $\tfrac12 \cdot \tfrac1L + \tfrac12\,\kappa_i/\sum_l \kappa_l$) and `curv_fps` (FPS with distances weighted by $1 + \kappa/\max\kappa$, our extension). Curvature is the surface variation $\lambda_3/(\lambda_1+\lambda_2+\lambda_3)$ [10] of each point's 16 nearest neighbours.

### 3.3 Routers

| Router | Score for expert $j$ | Parameters |
|-------|-----------------|------|
| Uniform | constant | 0 |
| Distance | $-\lVert x - p_j\rVert^2/\tau$ | 0 |
| Learned (handout Eq. 3) | $q(x)^\top k_j/(\sqrt{D}\,\tau)$ with $q(x) = W_q x + b_q$, $k_j = W_k p_j + b_k$, $D = 32$ | 256 |
| Distance-modulated | learned score $-\,\lambda\lVert x - p_j\rVert^2$, learnable $\lambda \ge 0$ | 257 |
| Top-m / KD-tree | learned score over the $m$ best / $m$ nearest experts ($m = 16$) | 256 |
| Anchor kernel (3.4) | $\log \sum_r \phi_{q,r}(x)\,\phi_{k,r}(p_j)$ | 34,816 ($R = 256$) |

Weights are a softmax over experts ($\tau = 0.1$), and the prediction is $\sum_j a(x, j)\, f_j(x)$.

The learned router's query and key maps are single linear layers, not the 3-64-32 query network of our plan. Its score is therefore bilinear, $x^\top W_q^\top W_k\, p_j$ plus a term linear in $p_j$ (terms that do not depend on $j$ cancel in the softmax). It cannot represent the $-\lVert p_j\rVert^2$ part of $-\lVert x - p_j\rVert^2$, so it cannot express plain distance routing. The distance-modulated router adds that term explicitly, which is consistent with how much modulation helps in Sec. 5.1. The keys are computed from the expert positions rather than learned freely per expert. The anchor kernel's query and key factors use small MLPs (Sec. 3.4), so it is also the higher-capacity router.

### 3.4 Exact $K$-independent attention: the anchor kernel

Instead of approximating a trained softmax, we train a router whose kernel factorizes exactly:

$$
\begin{aligned}
\kappa(x, p_j) &= \sum_r \exp\!\big({-}\beta_r\lVert x - c_r\rVert^2 + a_r(x)\big)\,\exp\!\big({-}\beta_r\lVert p_j - c_r\rVert^2 + b_r(p_j)\big),\\
a(x, j) &= \frac{\kappa(x, p_j)}{\sum_l \kappa(x, p_l)}
\end{aligned}
$$

with learned anchors $c_r$, localities $\beta_r > 0$ and two small MLPs $a$, $b$. Both factors are positive, so $\kappa = \phi_q(x)^\top\phi_k(p_j)$ is a valid attention. The squared-distance terms make every anchor local, so it is also a distance-modulated attention.

For any separable expert bank, $f_j(x) = u(x)^\top b_j$ (A0 with $u = [x, 1]$, or A3), the mixture regroups as

$$
\hat s(x) = \frac{\phi_q(x)^\top S\, u(x)}{\phi_q(x)^\top z}, \qquad S = \sum_j \phi_k(p_j)\, b_j^\top, \qquad z = \sum_j \phi_k(p_j)
$$

Building the cache costs $O(K R d)$ once per trained model. Each query costs $O(R d)$ plus the query network, independent of $K$. The cache must be rebuilt when expert parameters change, so the speed-up applies to inference after training. To stop the router from collapsing onto one expert we add a load-balancing penalty $w\,\big(K \sum_j \bar u_j^2 - 1\big)$, where $\bar u_j$ is expert $j$'s batch-mean weight ($w = 0.1$), in the spirit of the auxiliary losses used for sparse mixture-of-experts layers [4, 11].

## 4. Experimental protocol

- **Data.** 10 watertight Thingi10K [12] meshes (`scripts/fetch_thingi_subset.py`), and 10 ShapeNetCore v2 [13] airplanes (synset 02691156, the only category downloaded; `scripts/prepare_shapenet.py`). None of the airplanes was watertight, so each was repaired with a generalized-winding-number inside test [14] and marching cubes [15] at 128³. This thickens thin parts such as wings by about one voxel (0.017), so ShapeNet results measure the fit to the repaired shape. The development studies also use an analytic sphere, box and torus.
- **Samples.** Meshes are normalized to [−1, 1]³. 2,048 surface samples per shape; queries are 70% near-surface and 30% uniform in [−1.1, 1.1]³; fixed train/validation/test splits per seed. $K = 64$ experts from the shared uniform sampler unless stated.
- **Training (final protocol, every model).** Adam [16], 10,000 steps, batch 256, L1 SDF loss + 0.1 × Eikonal loss. Learning rates, all chosen on validation error only: global MLP 3e-3; routers 1e-2 (distance-modulated 3e-2); expert parameters A1 3e-3, A2 1e-2, A3 3e-3 (`results/tuning/`). 3 seeds per shape.
- **Baselines.** Global MLP 3-128-128-128-1 Softplus (33,665 parameters) and a parameter-matched width-8 MLP (185 parameters).
- **Metrics.** Test MAE/RMSE of the SDF; Eikonal error; marching cubes on a 128³ grid for Chamfer-L1, Hausdorff, normal consistency and IoU (100,000 points); attention entropy and dead-expert fraction; latency (median of 30 runs, 4,096 queries).
- **Hardware.** Apple M4 (10 cores, 16 GB), CPU only, PyTorch 2.9.1. The expert-bank runs (Sec. 5.2) used one thread per process with up to 14 processes in parallel, so their training times and latencies are only comparable within a run.

## 5. Results

### 5.1 Routing with tangent-plane experts (Thingi10K, 10 meshes × 3 seeds)

| Model | Params | MAE ± std | Eikonal | Chamfer-L1 | IoU | Dead experts |
|---|---|---|---|---|---|---|
| **Global MLP** | 33,665 | **0.0075 ± 0.0036** | **0.060** | **0.014** | **0.748** | — |
| Anchor kernel | 34,816 | 0.0194 ± 0.0100 | 0.137 | 0.030 | 0.679 | 0% |
| Global MLP, width 8 | 185 | 0.0233 ± 0.0094 | 0.118 | 0.046 | 0.542 | — |
| Distance-modulated | 257 | 0.0622 ± 0.0279 | 0.231 | 0.107 | 0.427 | 28% |
| Learned softmax | 256 | 0.0862 ± 0.0288 | 0.250 | 0.135 | 0.388 | 24% |
| Top-m learned | 256 | 0.0902 ± 0.0345 | 0.221 | 0.136 | 0.372 | 35% |
| Distance, $\tau$ tuned (0.003)† | 0 | 0.0932 ± 0.0320 | 0.446 | — | — | — |
| KD-tree learned | 256 | 0.0946 ± 0.0291 | 0.199 | 0.150 | 0.404 | 6% |
| Distance, $\tau = 0.1$ | 0 | 0.1341 ± 0.0270 | 0.484 | 0.208 | 0.403 | 0% |
| Uniform | 0 | 0.3413 ± 0.1088 | 0.888 | 0.704* | 0.311 | 0% |

\*No surface was found in 17 of 30 uniform runs; surface metrics average the other 13. Source: `results/thingi10k_subset/final_10k.csv`.

†The distance router's temperature was fixed at $\tau = 0.1$ in every run of Secs. 5.1–5.3. Because it has no trainable parameters, we later chose $\tau$ on validation MAE from {0.3, 0.1, 0.03, 0.01, 0.003, 0.001} (30 runs each, no surface metrics; `results/tuning/distance_temperature/`). Validation and test error are both nearly flat for $\tau$ ≤ 0.01. With learned experts the best temperature is different: for A3 + distance router, validation selects $\tau = 0.1$ from {1, 0.3, 0.1, 0.03, 0.01, 0.003} (180 runs, `results/tuning/distance_temperature_a3/`; test MAE 0.0087 at $\tau = 0.1$, 0.0102 at 0.01 and 0.0154 at 0.003). Flat experts need sharp, nearest-expert routing, while learned corrections work better with smoother blending. The distance rows of Secs. 5.2–5.3 therefore already use the tuned value for A3; A1 and A2 were not swept separately.

| Distance-router $\tau$ | 1 | 0.3 | 0.1 | 0.03 | 0.01 | 0.003 | 0.001 |
|------------------------|------|------|------|------|------|------|------|
| A0 (flat), validation MAE | — | 0.184 | 0.132 | 0.098 | 0.091 | **0.091** | 0.091 |
| A0 (flat), test MAE | — | 0.186 | 0.134 | 0.101 | 0.093 | **0.093** | 0.094 |
| A3, validation MAE | 0.0096 | 0.0089 | **0.0086** | 0.0089 | 0.0101 | 0.0152 | — |
| A3, test MAE | 0.0097 | 0.0090 | **0.0087** | 0.0091 | 0.0102 | 0.0154 | — |

*Distance router on Thingi10K, 10 meshes × 3 seeds per cell, final protocol. Bold: the value chosen on validation MAE. A3 runs were trained (expert lr 3e-3); A0 has no parameters to train.*

With flat experts, learned routing beats distance weighting (H4), but by less than the untuned baseline suggests: the learned router has MAE 0.086 vs 0.093 for the tuned distance router (8% lower, better on 6 of 10 meshes), not 0.134. Distance modulation adds a further 28% (0.062, H5) and beats the tuned distance router on 8 of 10 meshes. The anchor kernel is the best router by far. With flat experts, though, every mixture loses to the global MLP, by 1.4–5.3× per mesh.

### 5.2 Routers × learned experts (Thingi10K, 10 meshes × 3 seeds)

| Experts | Router | Params | MAE ± std | Beats MLP (meshes) | Chamfer-L1 | Hausdorff | IoU |
|---|---|---|---|---|---|---|---|
| A1 | **Anchor kernel** | 57,408 | **0.0049 ± 0.0029** | **10 / 10** | **0.0114** | **0.073** | **0.788** |
| A1 | Distance-modulated | 22,849 | 0.0054 ± 0.0035 | 10 / 10 | 0.0126 | 0.085 | 0.753 |
| A1 | Distance | 22,592 | 0.0054 ± 0.0030 | 9 / 10 | 0.0123 | 0.088 | 0.761 |
| A1 | Learned | 22,848 | 0.0060 ± 0.0037 | 8 / 10 | 0.0134 | 0.087 | 0.718 |
| — | Global MLP | 33,665 | 0.0075 ± 0.0036 | — | 0.0138 | 0.103 | 0.748 |
| A3 | Anchor kernel | 41,296 | 0.0082 ± 0.0042 | 3 / 10 | 0.0151 | 0.096 | 0.732 |
| A3 | Distance-modulated | 6,737 | 0.0082 ± 0.0045 | 2 / 10 | 0.0149 | 0.107 | 0.717 |
| A3 | Distance | 6,480 | 0.0086 ± 0.0044 | 1 / 10 | 0.0151 | 0.109 | 0.725 |
| A2 | Anchor kernel | 37,729 | 0.0086 ± 0.0040 | 1 / 10 | 0.0157 | 0.098 | 0.720 |
| A3 | Learned | 6,736 | 0.0090 ± 0.0048 | 2 / 10 | 0.0161 | 0.122 | 0.705 |
| A2 | Distance | 2,913 | 0.0099 ± 0.0044 | 0 / 10 | 0.0164 | 0.112 | 0.707 |
| A2 | Learned | 3,169 | 0.0101 ± 0.0045 | 0 / 10 | 0.0169 | 0.117 | 0.713 |
| A2 | Distance-modulated | 3,170 | 0.0101 ± 0.0050 | 0 / 10 | 0.0172 | 0.113 | 0.705 |
| A0 | Anchor kernel | 34,816 | 0.0194 ± 0.0100 | 0 / 10 | 0.0296 | 0.262 | 0.679 |

MAE ± std is over all 30 runs (10 meshes × 3 seeds). "Beats MLP" counts meshes whose 3-seed mean MAE is below the global MLP's. Source: `results/thingi10k_subset/experts_10k/`, summarized by `scripts/summarize_experts.py` into `summary.csv`.

![Thingi10K test MAE by router and expert bank, with the global MLP as a dashed line](figures/error_by_router.png)

*Figure 1. Thingi10K test MAE for each router with each learned expert bank. Every A1 bar is below the global MLP; no A2 or A3 bar is. Spreads are in the table above.*

![Validation MAE during training for the global MLP and the three learned expert banks with the anchor kernel](figures/training_curves.png)

*Figure 2. Validation MAE during training on Thingi10K (mean of 30 runs per model, from the runs' `_curves.csv` files). A1 is ahead of the global MLP at every checkpoint, not only at the end; at step 10,000 the MLP is still above where A1 was by step 2,500. A2 and A3 track the MLP closely throughout. No model has fully converged: over the last 2,500 steps the MLP's validation error fell 6.7%, A3's 6.2%, A2's 4.2% and A1's 3.4%.*

- **Corrections matter most (H3).** With the anchor kernel, A3 cuts the flat-expert error from 0.0194 to 0.0082 (2.4×) and A1 cuts it to 0.0049 (4×).
- **H1 is supported with A1.** Every A1 mixture beats the tuned global MLP on average. The best one, A1 with the anchor kernel, has 35% lower MAE, beats the MLP on all 10 meshes (per-mesh MAE ratio 0.37–0.82), and also has the best Chamfer, Hausdorff and IoU. This is not just a matter of size: A1 with the distance router has 33% fewer parameters than the MLP (22,592 vs 33,665) and still beats it on 9 of 10 meshes (ratio 0.46–1.35).
- **A2 is the weakest learned bank.** Its best version (anchor kernel, 0.0086) ties A3 with the distance router, and with every other router it is 12–23% worse than A3 with the same router and does not beat the MLP on any mesh. A2 is also the smallest bank (2,913 parameters: one width-32 network shared by all experts), so it is probably capacity-limited; we did not test the original width 64, which was reduced to 32 to save CPU time. It was also the slowest to train, about twice A1's time per run. Its learning rate (1e-2) was chosen mainly by one validation mesh.
- **A3 does not reach the MLP.** It is about 10% worse on average and beats it on at most 3 of 10 meshes. Its advantages are size (the distance-router version has 5× fewer parameters than the MLP) and the exact constant-time cache (Sec. 6.2).
- **The router matters less once experts are learned.** With A1 the four routers span 0.0049–0.0060, and with A3 0.0082–0.0090, whereas with flat experts the distance router was 7× worse than the anchor kernel (Sec. 5.1). The anchor kernel is still the best or tied for best with both banks.
- **With learned experts, plain distance weighting beats the learned router (H4 reverses).** The parameter-free distance router at $\tau = 0.1$ (the temperature validation selects for A3, Sec. 5.1) has lower MAE than the learned router with every bank: A1 0.0054 vs 0.0060, A2 0.0099 vs 0.0101, A3 0.0086 vs 0.0090 (and on ShapeNet, Sec. 5.3). Distance modulation helps over plain distance weighting only with A3 (0.0082 vs 0.0086); with A1 it ties and with A2 it is slightly worse. So the learned-routing gains of Sec. 5.1 hold only for flat experts.
- **Accuracy vs query cost.** The A1 anchor-kernel model cannot use the exact cache, because A1's per-expert MLPs are not separable. Its queries therefore cost $O(K)$ like dense attention ($O(m)$ with sparse routing). The constant-time cache applies only to A0 and A3. That is the trade-off between our most accurate and our fastest model.

### 5.3 ShapeNet airplanes (10 meshes × 3 seeds)

Same protocol as Thingi10K, with A0 and A3 experts only (A1/A2 were cut for time).

| Experts | Router | Params | MAE ± std | Beats MLP (meshes) | Chamfer-L1 | Hausdorff | IoU |
|---|---|---|---|---|---|---|---|
| — | **Global MLP** | 33,665 | **0.0059 ± 0.0014** | — | **0.0077** | **0.065** | **0.878** |
| A3 | Distance | 6,480 | 0.0078 ± 0.0021 | 0 / 10 | 0.0105 | 0.107 | 0.815 |
| A3 | Anchor kernel | 41,296 | 0.0080 ± 0.0019 | 0 / 10 | 0.0113 | 0.130 | 0.796 |
| A3 | Distance-modulated | 6,737 | 0.0083 ± 0.0026 | 1 / 10 | 0.0112 | 0.111 | 0.797 |
| A3 | Learned | 6,736 | 0.0085 ± 0.0022 | 0 / 10 | 0.0113 | 0.117 | 0.797 |
| A3 | KD-tree learned | 6,736 | 0.0096 ± 0.0027 | 0 / 10 | 0.0131 | 0.128 | 0.737 |
| A3 | Uniform | 6,480 | 0.0096 ± 0.0022 | 0 / 10 | 0.0123 | 0.136 | 0.780 |
| A3 | Top-m learned | 6,736 | 0.0102 ± 0.0024 | 0 / 10 | 0.0164 | 0.139 | 0.666 |
| A0 | Anchor kernel | 34,816 | 0.0179 ± 0.0072 | 0 / 10 | 0.0258 | 0.240 | 0.603 |
| — | Global MLP, width 8 | 185 | 0.0270 ± 0.0062 | 0 / 10 | 0.0439 | 0.342 | 0.429 |
| A0 | Distance-modulated | 257 | 0.0873 ± 0.0245 | 0 / 10 | 0.164 | 1.04 | 0.147 |
| A0 | Learned | 256 | 0.0912 ± 0.0173 | 0 / 10 | 0.168 | 1.01 | 0.124 |
| A0 | Distance | 0 | 0.1599 ± 0.0095 | 0 / 10 | 0.282 | 1.32 | 0.106 |
| A0 | Uniform | 0 | 0.3009 ± 0.0270 | 0 / 10 | 0.810* | 1.58* | 0.062 |

\*No surface was found in 6 of 30 runs; surface metrics average the other 24. A0 top-m and KD-tree (0.095, 0.103) are omitted; they rank as on Thingi10K. Source: `results/shapenet_subset/summary.csv`.

![Reconstructions of one ShapeNet airplane by the global MLP and three mixtures](figures/airplane.png)

*Figure 3. Marching-cubes reconstructions (128³) of airplane 350d12f5, seed 0, whose errors are close to the ShapeNet averages. The global MLP keeps the engines and thin wing tips; A3 with the distance router keeps the overall shape but rounds thin parts; flat A0 experts with the anchor kernel lose the fine structure; A0 with the learned softmax router fails, producing a large spurious surface (the Hausdorff ≈ 1 failure in the table). The models were retrained with `--save-meshes` and reproduce the committed seed-0 MAE and IoU exactly (`results/shapenet_subset/figure/`).*

- **The global MLP wins on airplanes.** The best mixture, A3 with the distance router, has 32% higher MAE and does not beat the MLP on any airplane (per-mesh ratio 1.05–1.54). The gap is larger than on Thingi10K (about 10%). Airplanes are mostly thin, smooth sheets, which one network represents compactly; we did not test whether A1 closes this gap.
- **Corrections still matter most (H3).** A3 cuts the anchor kernel's error 2.2× (0.0179 → 0.0080) and the learned routers' about 10× (0.09 → 0.0085). With flat experts, every router except the anchor kernel produces Hausdorff errors around 1, i.e. spurious surface fragments far from the plane.
- **Router ranking with A3.** Distance, anchor kernel and distance-modulated are within 7% of each other; the sparse routers (KD-tree, top-m) and uniform weighting are 15–30% worse. Distance modulation did not help over plain distance weighting here, unlike on Thingi10K.
- **The cache stays exact.** The anchor-kernel cache matches its full model to at most 4e-8 MAE with both A0 and A3, while the elu+1 cache of the learned router is off by up to 0.31.

### 5.4 Expert sampling (H2)

The sampling study on the analytic shapes (A0 experts, distance router with its temperature tuned on validation, 1 seed; `runs/sampling_downstream.csv`). Near-surface MAE averaged over sphere, box and torus:

| Sampler | $K = 16$ | $K = 64$ | $K = 256$ | Mean / max coverage distance ($K = 64$) |
|---|---|---|---|---|
| Uniform | 0.104 | 0.0266 | 0.0076 | 0.176 / 0.439 |
| **FPS** | 0.072 | 0.0176 | 0.0047 | 0.144 / 0.287 |
| **$K$-means** | **0.068** | **0.0172** | **0.0045** | **0.139 / 0.271** |
| Curvature | 0.106 | 0.0343 | 0.0092 | 0.185 / 0.516 |
| Curvature-weighted FPS | 0.080 | 0.0225 | 0.0059 | 0.148 / 0.321 |

FPS and k-means beat uniform sampling at every $K$, by about 35% at $K = 64$ (H2). They spread experts out, raising the minimum gap between experts from 0.03 to 0.29. Pure curvature sampling clumps experts and is worse than uniform. Curvature-weighted FPS covers high-curvature regions best but does not beat plain FPS.

**Check on Thingi10K.** We repeated the comparison on real meshes with a learned bank and a trained router: A3 + anchor kernel, $K = 64$, 10 meshes, seed 0, final protocol. Because a rerun on a second machine changes single-seed results (Sec. 7), the default placement was rerun on the same machine as a control (`results/sampling_thingi/`):

| Placement (A3 + anchor kernel) | MAE ± std | Chamfer-L1 | IoU | Better than control |
|---|---|---|---|---|
| Default uniform, Sec. 5.2 runs (seed 0) | 0.0083 ± 0.0043 | 0.0151 | 0.734 | — |
| Default uniform, same-machine control | 0.0081 ± 0.0043 | 0.0154 | 0.733 | — |
| FPS | 0.0080 ± 0.0042 | 0.0150 | 0.736 | 7 / 10 meshes |

FPS is within noise of uniform placement here: geometric-mean MAE ratio 0.99, Wilcoxon signed-rank [17] p = 0.32. It is worst on the thin shell 61792 (+18%). So H2 holds for flat experts with a fixed router but is not measurable with learned corrections and a trained router, which plausibly compensate for uneven placement. Confirming this would need more seeds and a $K$ sweep, which we did not run.

### 5.5 Expert ablation on analytic shapes

Near-surface MAE, $K = 64$ uniform experts, distance router, 1 seed (development protocol: 2,000 steps, batch 8,192, lr 1e-3; `runs/expert_ablation.csv`):

| Variant | Sphere | Box | Torus |
|---|---|---|---|
| Global MLP | 0.0031 | 0.0018 | 0.0043 |
| A0 | 0.0296 | 0.0203 | 0.0299 |
| A1 | 0.0075 | **0.0006** | **0.0005** |
| A2 | **0.0028** | 0.0035 | 0.0021 |
| A3 | 0.0120 | 0.0021 | 0.0026 |

On these simple shapes A1 and A2 beat the global MLP on two of three shapes. Sec. 5.2 confirms this for A1 on real meshes, but not for A2.

We also binned near-surface test queries by their distance to the nearest expert (`Part_A.ipynb`, error analysis; analytic shapes, 1 seed). A0's error grows 10–20× from the best- to the worst-covered fifth of queries, and the learned corrections flatten this curve. We did not repeat this analysis on Thingi10K or ShapeNet.

## 6. Efficiency (H6)

### 6.1 Post-hoc linearization fails

Trained softmax routers are sharp: the largest attention score on the sphere is about 240. Replacing $\exp(q^\top k)$ by a feature map after training is therefore inaccurate (sphere, 3 seeds; `scripts/diagnose_linearization.py`):

| Approximation of the trained softmax router | Error vs exact router | Error vs true SDF |
|---|---|---|
| Exact softmax | 0 | 0.031 |
| elu+1 features | 0.73 | 0.76 |
| FAVOR+ random features, m = 64 / 1,024 / 4,096 | 0.38 / 0.33 / 0.29 | 0.41 / 0.36 / 0.32 |

On Thingi10K the elu+1 cache of the learned router has MAE 0.331, worse than plain distance routing.

### 6.2 The anchor-kernel cache is exact and constant-time

The cached anchor kernel matches its full model to at most 6e-8 (A0) and 7.5e-8 (A3) MAE on Thingi10K, so it has the same accuracy and surfaces. Query latency on an idle machine (4,096 queries, 4 threads, A0 experts; `results/timing/latency_idle.csv`):

| $K$ | Dense learned attention | KD-tree (m = 16) | Anchor cache, R = 256 | Cache build |
|---|---|---|---|---|
| 64 | 0.90 ms | 7.2 ms | 1.95 ms | 0.10 ms |
| 512 | 6.8 ms | 10.2 ms | 2.06 ms | 0.43 ms |
| 4,096 | 64.3 ms | 16.4 ms | 2.19 ms | 2.0 ms |
| 32,768 | 476 ms | — | 2.17 ms | 19.4 ms |

The cached query time is flat from $K = 16$ to 32,768, and the cache is faster than dense attention from about $K = 256$ on (220× at $K = 32{,}768$). The global MLP takes 1.73 ms.

**With A3 experts.** A3's basis grows from d = 4 to d = 20, which adds $h_\theta(x)$ and an $R \times 20$ product per query. We timed it on a second machine (Apple M1, 8 cores, PyTorch 2.15, 4 threads, near idle; `results/timing/latency_idle_a3.csv`), together with A0 so the two are comparable. Absolute times differ from the M4 table above (the global MLP takes 2.62 ms here), so compare within this table only:

| $K$ | Dense learned, A3 | Dense anchor kernel, A3 | Anchor cache, A0 | Anchor cache, A3 | A3 cache build |
|---|---|---|---|---|---|
| 16 | 1.51 ms | 5.50 ms | 3.54 ms | 4.92 ms | 0.27 ms |
| 64 | 1.76 ms | 5.52 ms | 3.86 ms | 5.01 ms | 0.20 ms |
| 512 | 5.89 ms | 10.6 ms | 4.16 ms | 5.75 ms | 0.94 ms |
| 4,096 | 35.3 ms | 41.0 ms | 4.18 ms | 5.81 ms | 4.2 ms |
| 32,768 | — | — | 4.18 ms | 5.76 ms | 31.7 ms |

The A3 cache is also flat in $K$ (4.9–5.8 ms from $K = 16$ to 32,768), at about 1.4× the A0 cache. It beats dense A3 attention with the learned router from about $K = 512$ and with the anchor kernel at every $K$. At our working $K = 64$, though, it is about 1.9× slower than the global MLP (5.0 vs 2.6 ms) and 2.8× slower than dense learned attention. Dense A3 was not timed at $K = 32{,}768$, where its [B, $K$, 20] basis product needs about 10 GB.

![Query time vs number of experts for dense attention, KD-tree retrieval and the anchor-kernel cache](figures/latency_vs_k.png)

*Figure 4. Median time per 4,096 queries on an idle machine (`results/timing/latency_idle.csv`). Dense attention grows linearly with $K$, KD-tree retrieval grows slowly (it was not timed past $K = 4{,}096$), and the anchor-kernel cache stays at about 2 ms.*

### 6.3 Scaling with $K$ (sphere, A0 experts)

| $K$ | Distance | Learned softmax | Anchor kernel |
|---|---|---|---|
| 16 | 0.132 | 0.120 | 0.153 |
| 64 | 0.061 | 0.031 | 0.041 |
| 256 | 0.052 | 0.009 | 0.022 |
| 512 | 0.051 | 0.0058 | 0.030 |

The softmax router keeps improving with $K$ and matches the global MLP (0.0058) at $K = 512$ even with flat experts. The anchor kernel levels off at about 0.02–0.03, so the exact cache costs some accuracy at large $K$. Distilling the softmax router into the anchor kernel closes most of this gap on the sphere (0.0095 at $K = 512$) but hurts on Thingi10K, where the softmax router is itself the weaker model.

## 7. Discussion

**Hypotheses.**

| | Hypothesis | Verdict |
|----|----------------------|------------------------------------------------------------|
| H1 | Local geometry beats a global MLP | Supported with A1 on Thingi10K (all 10 meshes). Not with A2 or A3, and not on ShapeNet airplanes, where A1 was not run. |
| H2 | Representative sampling helps at fixed $K$ | Supported for flat experts on the analytic shapes (FPS and k-means about 35% better at $K = 64$). Not measurable on Thingi10K with A3 and a trained router (FPS only, 1 seed). |
| H3 | Nonlinear corrections help first-order experts | Supported everywhere: 2.2–4× lower error on real meshes, 2.5–55× on analytic shapes. |
| H4 | Learned attention beats distance weighting | Only with flat experts (8% over a tuned distance router). Reversed with learned experts (Sec. 5.2). |
| H5 | Distance modulation helps | With flat experts (28% over the learned router) and with A3 on Thingi10K. Not with A1 (tie), A2, or A3 on ShapeNet. |
| H6 | Separability plus linear attention removes $K$ from the query cost | Supported: the anchor-kernel cache is exact and its query time is flat from $K = 16$ to 32,768, with A0 and with A3 (A3 about 1.4× the cost of A0). |
| H7 | The integrated model improves the accuracy–efficiency trade-off | Not by a single model. The most accurate model (A1 + anchor kernel) costs $O(K)$ per query. The constant-time model (A3 + anchor cache) is about 10% less accurate than the global MLP, and at $K = 64$ its cache is about 1.9× slower than the MLP (5.0 vs 2.6 ms on the M1; Sec. 6.2). The cache pays off against dense attention only from about $K = 256$ (A0) or $K = 512$ (A3). |

**Failure modes we found and fixed.**
- *Undertrained routers.* With 300 steps at lr 1e-4, and the temperature not passed through, the learned router was exactly uniform (entropy ln 64). Proper training made it better than distance routing with flat experts: 0.086 vs 0.134 at $\tau = 0.1$, and 0.086 vs 0.093 once $\tau$ is tuned (Sec. 5.1).
- *Collapse.* Without the balance penalty the anchor kernel collapsed onto one expert in 2 of 39 runs (MAE up to 0.98). With w = 0.1, no run collapsed and no expert went unused.
- *NaN gradients.* The Eikonal loss differentiates through the router. `torch.cdist`'s second derivative is NaN when a query coincides with an anchor, which crashed 3 of 42 sweep jobs. All routers now use a square-root-free squared distance, covered by a test.
- *Hard shapes.* Thingi meshes 61792 (a thin shell, 0.8% of its box inside) and 295746 (flat) are hard for every model (global-MLP IoU 0.14 and 0.27).

**Limitations.**
- **Scope.**
  - ShapeNet is one category (airplanes, repaired to be watertight), and A1/A2 were not run on it.
  - There are 3 seeds rather than 5.
  - Each model is trained per shape; there is no cross-shape generalization.
- **Studies not run.** No sparse-routing sweep over m (only m = 16) and no anchor-count or basis-size sweep with learned experts.
- **Router baselines.** The distance router used $\tau = 0.1$ in all of Secs. 5.1–5.3. We tuned $\tau$ on validation afterwards for flat experts ($\tau = 0.003$, which narrows the learned router's lead) and for A3 ($\tau = 0.1$, unchanged), but not for A1 or A2 (Sec. 5.1). The learned router uses linear query and key maps (Sec. 3.3), so H4 and H5 are tested for that router only; a deeper query network might change them. The anchor kernel has far more router parameters (34,816 vs 256), so its advantage mixes kernel design with capacity.
- **Unverified claims.** The Thingi10K sampling check uses one seed and one $K$. A3 latency was measured on a different machine from the A0 latency table (Sec. 6.2).
- **Cross-machine reproducibility.** Runs are deterministic on one machine (rerunning the default configuration reproduced our MAE exactly), but not across machines. Rerunning the default A3 + anchor-kernel configuration on a second machine (Apple M1, PyTorch 2.15) changed single-seed per-mesh MAE by 1–10% on nine meshes and by 33% on mesh 46579, although the 10-mesh mean barely moved (0.0081 vs 0.0083). Single-seed differences of a few percent are therefore not meaningful; every comparison in Sec. 5 is made within one machine.
- **Protocol mismatch.** The analytic ablation (Sec. 5.5) uses a different training protocol from the final comparison, so its numbers are not directly comparable with Secs. 5.1–5.3.
- **Training budget.** All models were trained for a fixed 10,000 steps at a constant learning rate, and none had fully converged (Figure 2). The global MLP was still improving about twice as fast as A1 at the end (6.7% vs 3.4% over the last 2,500 steps), and its validation curve is the noisiest, so its final number depends partly on where training stopped. A longer run or a learning-rate decay could narrow the gap to A1. Naively extrapolating the two late-training rates, the gap would close only after roughly 30,000 more steps, and both rates are still falling, so this is a rough guide at best; we did not test it. Tuning budgets were comparable: each model's learning rate was chosen from 3 values on validation error, and the MLP was additionally tried at 3,000 steps. No model's architecture was tuned.
- **Timing conditions.** Training-time and latency numbers from the parallel training runs were measured under heavy load. Only Sec. 6.2 timings were taken on an idle machine.

## 8. Conclusion

A mixture of local tangent-plane experts with attention is a viable SDF representation, but its accuracy depends almost entirely on the learned corrections. With independent per-expert MLPs (A1) it beats a tuned global MLP on real meshes: 35% lower error with the anchor-kernel router, better on all 10 Thingi10K meshes. With separable corrections (A3) it comes within about 10% of the MLP on Thingi10K (32% on the thin, smooth ShapeNet airplanes) while being 5× smaller and supporting the exact constant-time cache. Accuracy and speed therefore come from different expert banks; no single model has both. A shared conditional MLP (A2) was the weakest learned bank, probably because one width-32 network shared by all experts lacks capacity. On routing, learned attention beats a tuned distance weighting only with flat experts (by 8%, with distance modulation adding much more); once the experts are learned, plain distance weighting is as good or better, and the anchor kernel is the best router or within 3% of the best in every setting. The main efficiency contribution is the anchor kernel: trained for factorization rather than approximated afterwards, it gives exact linear attention whose query time does not grow with $K$ (2.2 ms at $K = 32{,}768$). Approximating softmax after training fails because trained attention is too sharp. FPS and k-means placement beat uniform sampling for flat experts, but with learned corrections and a trained router the gain is not measurable.

## References

1. J. J. Park, P. Florence, J. Straub, R. Newcombe, S. Lovegrove. DeepSDF: Learning Continuous Signed Distance Functions for Shape Representation. CVPR 2019.
2. A. Gropp, L. Yariv, N. Haim, M. Atzmon, Y. Lipman. Implicit Geometric Regularization for Learning Shapes. ICML 2020.
3. R. A. Jacobs, M. I. Jordan, S. J. Nowlan, G. E. Hinton. Adaptive Mixtures of Local Experts. Neural Computation 3(1), 1991.
4. N. Shazeer, A. Mirhoseini, $K$. Maziarz, A. Davis, Q. Le, G. Hinton, J. Dean. Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer. ICLR 2017.
5. A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser, I. Polosukhin. Attention Is All You Need. NeurIPS 2017.
6. A. Katharopoulos, A. Vyas, N. Pappas, F. Fleuret. Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention. ICML 2020.
7. $K$. Choromanski, V. Likhosherstov, D. Dohan, X. Song, A. Gane, T. Sarlos, P. Hawkins, J. Davis, A. Mohiuddin, Ł. Kaiser, D. Belanger, L. Colwell, A. Weller. Rethinking Attention with Performers. ICLR 2021.
8. Y. Eldar, M. Lindenbaum, M. Porat, Y. Y. Zeevi. The Farthest Point Strategy for Progressive Image Sampling. IEEE Transactions on Image Processing 6(9), 1997.
9. S. P. Lloyd. Least Squares Quantization in PCM. IEEE Transactions on Information Theory 28(2), 1982.
10. M. Pauly, M. Gross, L. P. Kobbelt. Efficient Simplification of Point-Sampled Surfaces. IEEE Visualization 2002.
11. W. Fedus, B. Zoph, N. Shazeer. Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity. JMLR 23, 2022.
12. Q. Zhou, A. Jacobson. Thingi10K: A Dataset of 10,000 3D-Printing Models. arXiv:1605.04797, 2016.
13. A. X. Chang, T. Funkhouser, L. Guibas, et al. ShapeNet: An Information-Rich 3D Model Repository. arXiv:1512.03012, 2015.
14. A. Jacobson, L. Kavan, O. Sorkine-Hornung. Robust Inside-Outside Segmentation using Generalized Winding Numbers. ACM Transactions on Graphics 32(4), 2013.
15. W. E. Lorensen, H. E. Cline. Marching Cubes: A High Resolution 3D Surface Construction Algorithm. SIGGRAPH 1987.
16. D. P. Kingma, J. Ba. Adam: A Method for Stochastic Optimization. ICLR 2015.
17. F. Wilcoxon. Individual Comparisons by Ranking Methods. Biometrics Bulletin 1(6), 1945.

## Appendix: reproducing the results

```
python scripts/fetch_thingi_subset.py
python scripts/prepare_shapenet.py --source data/ShapeNet/ShapeNetCore.v2 --categories airplane --per-category 10
python scripts/train_router_comparisons.py --mesh data/thingi10k_subset/meshes/*.stl --shape-metrics \
    --experiment-name thingi_final_10k --output results/thingi10k_subset/final_10k.csv
./scripts/run_expert_comparison.sh          # routers x A1-A3 on Thingi10K
PHASE=base ./scripts/run_shapenet_comparison.sh
python scripts/train_router_comparisons.py --mesh <mesh> --seeds 0 --methods anchor_kernel --experts a3 \
    --expert-learning-rate 0.003 --expert-sampler fps --shape-metrics ...   # Sec. 5.4 check, per mesh
python scripts/summarize_experts.py --experts-dir results/thingi10k_subset/experts_10k \
    --reference results/thingi10k_subset/final_10k.csv --output results/thingi10k_subset/experts_10k/summary.csv
python scripts/train_router_comparisons.py --mesh data/thingi10k_subset/meshes/*.stl --methods distance \
    --experts tangent --temperature <τ> ...    # Sec. 5.1 τ sweep, τ in {0.3, 0.1, 0.03, 0.01, 0.003, 0.001}
python scripts/make_figures.py
python scripts/benchmark_latency.py         # on an idle machine
python scripts/benchmark_latency.py --a3 --anchor-counts 256 --max-retrieval-k 0 \
    --output results/timing/latency_idle_a3.csv   # Sec. 6.2, A3 timing
pytest -q
```

Every run writes a metadata sidecar with its settings, source-file hashes and data-split hashes (`run_configs/`).
