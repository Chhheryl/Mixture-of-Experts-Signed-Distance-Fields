# Experts and expert sampling (Person A)

**Expert banks.** Every expert is anchored at a surface sample `p_j` with normal `n_j`. A0 is the flat tangent plane `n_jᵀ(x − p_j)` with no parameters. The three learned banks add a correction to it. A1 gives each expert its own 3-16-16-1 MLP on `x − p_j` (22,592 parameters at K = 64). A2 uses one MLP shared by all experts, conditioned on `x − p_j`, `n_j`, the distance, the local curvature `κ_j` and a learned 16-d expert embedding (2,913 parameters). A3 is separable: `f_j(x) = u(x)ᵀb_j` with `u = [x, 1, h_θ(x)]` and `b_j = [n_j, −n_jᵀp_j, c_j]` (6,480 parameters). This is the form that keeps the anchor-kernel linear attention exact and constant-time (Sec. 6.2). The last layer of every correction, and A3's `c_j`, start at zero, so each learned bank equals A0 at initialization and any gain is learned.

**Samplers.** Experts are K of the surface samples, chosen by `uniform` (the control), `fps` (farthest-point), `kmeans` (Lloyd's, centroids snapped to the surface), `curvature` (probability ½·1/L + ½·κ_i/Σκ) or `curv_fps` (FPS with distances weighted by 1 + κ/max κ, our extension). Curvature is the surface variation λ₃/Σλ of 16 nearest neighbours.

**H3 (learned corrections help) is supported.** On the analytic shapes, the corrections cut A0's near-surface error by 2.5–55× (Sec. 5.5). On Thingi10K with the anchor kernel, A3 cuts it 2.4× (0.0194 → 0.0082) and A1 4× (→ 0.0049) (Sec. 5.2). On the analytic shapes, A0's error grows 10–20× from the best- to the worst-covered fifth of queries, and the corrections flatten that curve.

**H1 (a mixture can beat a global MLP) is supported with A1.** A1 beats the tuned global MLP with every router on Thingi10K, by 35% with the anchor kernel and on all 10 meshes. A3 stays about 10% behind the MLP, but it is the only learned bank that keeps the exact constant-time cache. On the analytic shapes, A2 matched or beat the MLP on two of three shapes with 11× fewer parameters; its Thingi10K results are pending.

**H2 (coverage-aware sampling helps) holds for flat experts but not, measurably, for learned ones.** With A0 experts and the fixed distance router on the analytic shapes, FPS and k-means beat uniform at every K, by about 35% at K = 64, while pure curvature sampling clumps experts and is worse than uniform (Sec. 5.4). On Thingi10K with A3 + anchor kernel (10 meshes, seed 0, final protocol), FPS is within noise of the default uniform placement:

| Placement (A3 + anchor kernel, K = 64) | MAE (mean ± std) | Chamfer-L1 | IoU | FPS better on |
|---|---|---|---|---|
| Default uniform, same machine | 0.0081 ± 0.0043 | 0.0154 | 0.733 | — |
| FPS | 0.0080 ± 0.0042 | 0.0150 | 0.736 | 7 / 10 meshes |

The geometric-mean MAE ratio is 0.99 (Wilcoxon p = 0.32). FPS is worst on the thin shell 61792 (+18%). For scale: rerunning the default placement on a second machine (Apple M1, PyTorch 2.15) changed single-seed per-mesh MAE by up to 33% (mean 0.0081 vs 0.0083 in Sec. 5.2), so differences of a few percent are not resolvable with one seed. A plausible reading is that a trained router and learned corrections compensate for placement that a fixed router and flat planes cannot. Testing this would need more seeds and a K sweep, which we did not run.

*Source: `results/sampling_thingi/` (`fps_*` and `reference_*`, seed 0).*
