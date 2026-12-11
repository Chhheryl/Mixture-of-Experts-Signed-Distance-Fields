# Problem 2: Mixture-of-Experts Signed Distance Fields

Propose a mixture-of-experts, attention-based SDF network. The MLP that predicts

    MLP(x) ≈ dist(x, S)                                              (1)

the distance from x to a surface S is replaced by the mixture of experts

    Σ_{j=1..K} a(x, j) · ( MLP_j(x) + n_jᵀ (x − p_j) )               (2)

{p_1..p_K} are points sub-sampled from the (potentially large) input mesh / point
cloud, {n_1..n_K} their normals, and the attention coefficients are

    a(x, j) = exp(q(x)ᵀ k_j / τ) / Σ_l exp(q(x)ᵀ k_l / τ)            (3)

q is a lightweight network producing a query representation of x; k_j are learnable
key features of the sub-sampled points. The MLP_j need not differ: one MLP
conditioned on context (p_j and its features, concatenated with x) can serve all.

Also propose a **modulated** attention, where each score is renormalized by a
learnable function of the distance between x and the expert, so far experts have
less impact than near ones.

MLP_j predict corrections to the first-order local approximation n_jᵀ(x − p_j).
The experts smooth out the non-differentiable regular SDF objective
f(x) = min_{i=1..L} dist(x, s_i) over all surface points {s_1..s_L}. Efficiency
comes from K ≪ L.

## Additional questions
1. **Sub-sampling** (key sub-project): given budget K, choose the p_j. Good
   representatives are diverse (points too close → redundant experts). Propose
   methods that empirically beat uniform i.i.d. random sampling.
2. **Linear attention**: standard MoE querying is O(K). Propose a variant using
   linear attention whose query time is independent of K, given one-time
   preprocessing linear in K.

## Evaluation
Compare the MoE algorithm against a regular SDF on the standard SDF datasets:
ShapeNet and Thingi10K.
