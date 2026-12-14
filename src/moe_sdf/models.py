from abc import ABC, abstractmethod
import math
import torch
from torch import Tensor, nn


def squared_distances(a: Tensor, b: Tensor) -> Tensor:
    """Pairwise ``||a_i - b_j||^2`` with finite gradients everywhere.

    ``torch.cdist(a, b).square()`` is not safe to differentiate: for large inputs
    cdist uses a matrix-product formula, clamps tiny negative values to 0 and
    then takes a square root, whose gradient at 0 is infinite (NaN after the
    chain rule). This happens when a query nearly coincides with a point.
    """
    return (a.square().sum(-1, keepdim=True) - 2 * a @ b.T
            + b.square().sum(-1)[None]).clamp_min(0)


class SDFMLP(nn.Module):
    """Frozen 3-128-128-128-1 Softplus baseline."""
    def __init__(self, hidden_dim=128, hidden_layers=3, beta=100.0):
        super().__init__()
        layers, width = [], 3
        for _ in range(hidden_layers):
            layers += [nn.Linear(width, hidden_dim), nn.Softplus(beta=beta)]
            width = hidden_dim
        self.network = nn.Sequential(*layers, nn.Linear(width, 1))

    def forward(self, queries: Tensor) -> Tensor:
        if queries.ndim != 2 or queries.shape[1] != 3:
            raise ValueError("queries must have shape [B, 3]")
        return self.network(queries)


class ExpertBank(nn.Module, ABC):
    """Person A boundary: return expert values [B, K]."""
    @abstractmethod
    def forward(self, queries: Tensor, expert_points: Tensor, expert_normals: Tensor) -> Tensor: ...


class SeparableExpertBank(ExpertBank):
    """Experts whose values factor as ``v_j(x) = u(x)^T c_j`` (issue #1).

    ``query_basis`` maps queries ``[B, 3]`` to ``[B, d]`` and depends on no expert;
    ``expert_coefficients`` maps expert points/normals ``[K, 3]`` to ``[K, d]`` and
    depends on no query. This factorization lets ``AnchorKernelLinearSDF`` cache
    the attention-weighted sum exactly, with query cost independent of ``K``.
    """
    basis_dim: int

    @abstractmethod
    def query_basis(self, queries: Tensor) -> Tensor: ...

    @abstractmethod
    def expert_coefficients(self, expert_points: Tensor, expert_normals: Tensor) -> Tensor: ...

    def forward(self, queries, expert_points, expert_normals):
        return self.query_basis(queries) @ \
            self.expert_coefficients(expert_points, expert_normals).T

    def forward_selected(self, queries, expert_points, expert_normals, expert_indices):
        """Evaluate only the selected query/expert pairs, with indices [B, M]."""
        coefficients = self.expert_coefficients(expert_points, expert_normals)[expert_indices]
        return (coefficients * self.query_basis(queries)[:, None]).sum(-1)


class TangentPlaneExperts(SeparableExpertBank):
    """First-order experts ``n_j^T (x - p_j) = [x, 1]^T [n_j, -n_j^T p_j]`` (d = 4)."""
    basis_dim = 4

    def query_basis(self, queries):
        return torch.cat([queries, torch.ones_like(queries[:, :1])], dim=-1)

    def expert_coefficients(self, expert_points, expert_normals):
        return torch.cat(
            [expert_normals, -(expert_normals * expert_points).sum(-1, keepdim=True)], dim=-1
        )


class FactorizedExperts(SeparableExpertBank):
    """Expose a bank with a ``factors(queries, P, N) -> (u [B, d], b [K, d])``
    method (Person A's ``SeparableExperts``, A3) as a ``SeparableExpertBank``.

    ``forward`` calls the wrapped bank unchanged. ``u`` must not depend on the
    experts and ``b`` must not depend on the queries; the cache-exactness test
    checks this. ``expert_count`` is needed only to build placeholder expert
    arguments when computing ``u`` alone.
    """

    def __init__(self, bank: nn.Module, expert_count: int):
        super().__init__()
        self.bank, self.expert_count = bank, expert_count
        with torch.no_grad():
            placeholder = torch.zeros(expert_count, 3)
            self.basis_dim = bank.factors(torch.zeros(1, 3), placeholder, placeholder)[0].shape[-1]

    def query_basis(self, queries):
        placeholder = queries.new_zeros(self.expert_count, 3)
        return self.bank.factors(queries, placeholder, placeholder)[0]

    def expert_coefficients(self, expert_points, expert_normals):
        return self.bank.factors(expert_points.new_zeros(1, 3), expert_points, expert_normals)[1]

    def forward(self, queries, expert_points, expert_normals):
        return self.bank(queries, expert_points, expert_normals)


class Router(nn.Module, ABC):
    """Person B boundary: return normalized weights [B, K]."""
    @abstractmethod
    def forward(self, queries: Tensor, expert_points: Tensor) -> Tensor: ...


class UniformRouter(Router):
    """Assign equal weight to every expert, independent of coordinates."""
    def forward(self, queries: Tensor, expert_points: Tensor) -> Tensor:
        if queries.ndim != 2 or queries.shape[1] != 3:
            raise ValueError("queries must have shape [B, 3]")
        if expert_points.ndim != 2 or expert_points.shape[1] != 3:
            raise ValueError("expert_points must have shape [K, 3]")
        if expert_points.shape[0] == 0:
            raise ValueError("expert_points must contain at least one expert")
        return queries.new_full(
            (queries.shape[0], expert_points.shape[0]), 1.0 / expert_points.shape[0]
        )


class DistanceRouter(Router):
    def __init__(self, temperature=.1):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.temperature = temperature

    def forward(self, queries, expert_points):
        return torch.softmax(-squared_distances(queries, expert_points) / self.temperature, -1)


class LearnedRouter(Router):
    """Attend from learned query features to learned expert-point key features.

    ``queries`` has shape ``[B, 3]`` and ``expert_points`` has shape ``[K, 3]``.
    The learned projections produce features of shape ``[B, D]`` and ``[K, D]``;
    scaled dot-product attention then returns normalized weights ``[B, K]``.
    """
    def __init__(self, feature_dim=32, temperature=1.0):
        super().__init__()
        if feature_dim <= 0:
            raise ValueError("feature_dim must be positive")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.feature_dim = feature_dim
        self.temperature = temperature
        self.query_projection = nn.Linear(3, feature_dim)
        self.key_projection = nn.Linear(3, feature_dim)

    def forward(self, queries: Tensor, expert_points: Tensor) -> Tensor:
        if queries.ndim != 2 or queries.shape[1] != 3:
            raise ValueError("queries must have shape [B, 3]")
        if expert_points.ndim != 2 or expert_points.shape[1] != 3:
            raise ValueError("expert_points must have shape [K, 3]")
        query_features = self.query_projection(queries)
        key_features = self.key_projection(expert_points)
        scores = query_features @ key_features.transpose(0, 1)
        scores = scores / (self.temperature * self.feature_dim**0.5)
        return torch.softmax(scores, dim=-1)


class DistanceModulatedRouter(LearnedRouter):
    """Learned attention with an explicit penalty for distant experts.

    ``modulation_strength`` is the nonnegative coefficient on squared distance.
    Set ``learnable_modulation=True`` to learn that coefficient during training.
    """
    def __init__(self, feature_dim=32, temperature=1.0,
                 modulation_strength=1.0, learnable_modulation=False):
        super().__init__(feature_dim=feature_dim, temperature=temperature)
        if modulation_strength < 0:
            raise ValueError("modulation_strength must be nonnegative")
        self.learnable_modulation = learnable_modulation
        if learnable_modulation:
            # Inverse softplus keeps the learned coefficient nonnegative.
            initial_strength = max(float(modulation_strength), 1e-8)
            raw_strength = torch.log(torch.expm1(torch.tensor(initial_strength)))
            self.raw_modulation_strength = nn.Parameter(raw_strength)
        else:
            self.register_buffer(
                "fixed_modulation_strength", torch.tensor(float(modulation_strength))
            )

    @property
    def modulation_strength(self) -> Tensor:
        if self.learnable_modulation:
            return torch.nn.functional.softplus(self.raw_modulation_strength)
        return self.fixed_modulation_strength

    def forward(self, queries: Tensor, expert_points: Tensor) -> Tensor:
        if queries.ndim != 2 or queries.shape[1] != 3:
            raise ValueError("queries must have shape [B, 3]")
        if expert_points.ndim != 2 or expert_points.shape[1] != 3:
            raise ValueError("expert_points must have shape [K, 3]")
        scores = self.query_projection(queries) @ self.key_projection(expert_points).T
        scores = scores / (self.temperature * self.feature_dim**0.5)
        scores = scores - self.modulation_strength * squared_distances(queries, expert_points)
        return torch.softmax(scores, dim=-1)


class TopKRouter(Router):
    """Keep only the top-m experts from a dense router's scores.

    The public forward result remains dense [B, K], with zero weights for
    unselected experts. ``route_selected`` exposes compact [B, m] indices and
    normalized weights for models that can evaluate only selected experts.
    Dense scoring still costs O(K); this reduces expert evaluation work.
    """
    def __init__(self, base_router: Router, top_m: int):
        super().__init__()
        if top_m <= 0:
            raise ValueError("top_m must be positive")
        self.base_router = base_router
        self.top_m = top_m

    def route_selected(self, queries: Tensor, expert_points: Tensor):
        dense_weights = self.base_router(queries, expert_points)
        if self.top_m > dense_weights.shape[1]:
            raise ValueError("top_m cannot exceed the number of expert points")
        selected_weights, indices = torch.topk(dense_weights, self.top_m, dim=-1)
        selected_weights = selected_weights / selected_weights.sum(dim=-1, keepdim=True)
        return indices, selected_weights

    def forward(self, queries: Tensor, expert_points: Tensor) -> Tensor:
        indices, selected_weights = self.route_selected(queries, expert_points)
        dense_weights = selected_weights.new_zeros(
            queries.shape[0], expert_points.shape[0]
        )
        return dense_weights.scatter(1, indices, selected_weights)


class KDTreeRetriever:
    """Exact nearest-candidate retrieval using SciPy's CPU cKDTree."""
    def __init__(self, expert_points: Tensor):
        from scipy.spatial import cKDTree

        self.expert_count = expert_points.shape[0]
        self.tree = cKDTree(expert_points.detach().cpu().numpy())

    def retrieve(self, queries: Tensor, candidate_count: int) -> Tensor:
        if not 0 < candidate_count <= self.expert_count:
            raise ValueError("candidate_count must be between 1 and the expert count")
        _, indices = self.tree.query(queries.detach().cpu().numpy(), k=candidate_count)
        return torch.as_tensor(indices, device=queries.device, dtype=torch.long).reshape(
            queries.shape[0], candidate_count
        )


class SpatialCellRetriever:
    """Nearest-candidate retrieval from a uniform spatial grid.

    With ``search_radius=None``, retrieval is exact. A fixed radius gives faster
    approximate local lookup; sparse neighborhoods fall back to exact search.
    """
    def __init__(self, expert_points: Tensor, cell_size: float,
                 search_radius: int | None = None):
        if cell_size <= 0:
            raise ValueError("cell_size must be positive")
        if search_radius is not None and search_radius < 0:
            raise ValueError("search_radius must be nonnegative or None")
        self.cell_size = float(cell_size)
        self.search_radius = search_radius
        self.points = expert_points.detach().cpu()
        self.expert_count = self.points.shape[0]
        self.cells = {}
        for index, point in enumerate(self.points.tolist()):
            cell = tuple(math.floor(value / self.cell_size) for value in point)
            self.cells.setdefault(cell, []).append(index)

    def retrieve(self, queries: Tensor, candidate_count: int) -> Tensor:
        if not 0 < candidate_count <= self.expert_count:
            raise ValueError("candidate_count must be between 1 and the expert count")
        results = []
        fallback_queries = 0
        for query in queries.detach().cpu():
            q = query.tolist()
            query_cell = tuple(math.floor(value / self.cell_size) for value in q)
            if self.search_radius is not None:
                radius = self.search_radius
                candidates = [
                    index
                    for x in range(query_cell[0] - radius, query_cell[0] + radius + 1)
                    for y in range(query_cell[1] - radius, query_cell[1] + radius + 1)
                    for z in range(query_cell[2] - radius, query_cell[2] + radius + 1)
                    for index in self.cells.get((x, y, z), ())
                ]
                if len(candidates) >= candidate_count:
                    distances = (self.points[candidates] - query).square().sum(-1)
                    nearest = torch.topk(distances, candidate_count, largest=False).indices
                    results.append(torch.tensor(candidates, dtype=torch.long)[nearest])
                    continue
                fallback_queries += 1

            def cell_lower_bound(cell):
                squared = 0.0
                for coordinate, cell_coordinate in zip(q, cell):
                    low = cell_coordinate * self.cell_size
                    high = low + self.cell_size
                    gap = max(low - coordinate, 0.0, coordinate - high)
                    squared += gap * gap
                return squared

            ordered_cells = sorted(self.cells, key=cell_lower_bound)
            candidates = []
            best_distance = float("inf")
            for cell in ordered_cells:
                if len(candidates) >= candidate_count and cell_lower_bound(cell) >= best_distance:
                    break
                candidates.extend(self.cells[cell])
                candidate_points = self.points[candidates]
                distances = (candidate_points - query).square().sum(-1)
                if len(candidates) >= candidate_count:
                    nearest = torch.topk(distances, candidate_count, largest=False)
                    best_distance = float(nearest.values[-1])
            results.append(torch.tensor(candidates, dtype=torch.long)[
                torch.topk((self.points[candidates] - query).square().sum(-1),
                           candidate_count, largest=False).indices
            ])
        self.last_fallback_fraction = fallback_queries / max(1, queries.shape[0])
        return torch.stack(results).to(device=queries.device)


class RetrievedRouter(Router):
    """Score only candidates supplied by a prebuilt retrieval index."""
    def __init__(self, base_router: Router, retriever, candidate_count: int):
        super().__init__()
        if candidate_count <= 0:
            raise ValueError("candidate_count must be positive")
        self.base_router = base_router
        self.retriever = retriever
        self.candidate_count = candidate_count

    def route_selected(self, queries: Tensor, expert_points: Tensor):
        indices = self.retriever.retrieve(queries, self.candidate_count)
        if self.candidate_count > expert_points.shape[0]:
            raise ValueError("candidate_count cannot exceed the number of expert points")
        candidate_points = expert_points[indices]
        if isinstance(self.base_router, DistanceModulatedRouter):
            query_features = self.base_router.query_projection(queries)
            key_features = self.base_router.key_projection(candidate_points)
            logits = torch.einsum("bd,bmd->bm", query_features, key_features)
            logits = logits / (self.base_router.temperature * self.base_router.feature_dim**0.5)
            distances = (queries[:, None] - candidate_points).square().sum(-1)
            logits = logits - self.base_router.modulation_strength * distances
        elif isinstance(self.base_router, LearnedRouter):
            query_features = self.base_router.query_projection(queries)
            key_features = self.base_router.key_projection(candidate_points)
            logits = torch.einsum("bd,bmd->bm", query_features, key_features)
            logits = logits / (self.base_router.temperature * self.base_router.feature_dim**0.5)
        elif isinstance(self.base_router, DistanceRouter):
            distances = (queries[:, None] - candidate_points).square().sum(-1)
            logits = -distances / self.base_router.temperature
        else:
            # Generic router fallback: convert its candidate probabilities to logits.
            logits = torch.cat([
                self.base_router(queries[row:row + 1], candidate_points[row])
                for row in range(queries.shape[0])
            ], dim=0).clamp_min(torch.finfo(queries.dtype).tiny).log()
        return indices, torch.softmax(logits, dim=-1)

    def forward(self, queries: Tensor, expert_points: Tensor) -> Tensor:
        indices, weights = self.route_selected(queries, expert_points)
        return weights.new_zeros(queries.shape[0], expert_points.shape[0]).scatter(
            1, indices, weights
        )


def aggregate_experts(expert_values: Tensor, weights: Tensor) -> Tensor:
    if expert_values.ndim != 2 or weights.shape != expert_values.shape:
        raise ValueError("expert_values and weights must both have shape [B, K]")
    if not torch.allclose(weights.sum(-1), torch.ones_like(weights[:, 0]), atol=1e-5):
        raise ValueError("router weights must sum to one")
    return (expert_values * weights).sum(-1, keepdim=True)


class MixtureSDF(nn.Module):
    def __init__(self, experts: ExpertBank, router: Router):
        super().__init__()
        self.experts, self.router = experts, router

    def forward(self, queries, expert_points, expert_normals):
        if isinstance(self.router, (TopKRouter, RetrievedRouter)):
            indices, weights = self.router.route_selected(queries, expert_points)
            if hasattr(self.experts, "forward_selected"):
                values = self.experts.forward_selected(
                    queries, expert_points, expert_normals, indices
                )
            else:
                values = self.experts(queries, expert_points, expert_normals).gather(1, indices)
            return (values * weights).sum(-1, keepdim=True)
        return aggregate_experts(self.experts(queries, expert_points, expert_normals),
                                 self.router(queries, expert_points))


class SeparableLinearAttentionSDF(nn.Module):
    """Cached linear-attention inference for tangent-plane SDF experts.

    Build a cache after fitting the router and freezing expert locations/normals.
    Subsequent calls need only query coordinates and have no K-sized query work.
    The positive ELU feature map approximates the exponential attention kernel.
    """
    def __init__(self, router: LearnedRouter, modulation_strength: float = 0.0):
        super().__init__()
        if modulation_strength < 0:
            raise ValueError("modulation_strength must be nonnegative")
        self.router = router
        self.modulation_strength = float(modulation_strength)
        self.register_buffer("cached_key_sum", torch.empty(0), persistent=False)
        self.register_buffer("cached_key_value", torch.empty(0), persistent=False)
        self.cache_ready = False

    @staticmethod
    def _feature_map(values: Tensor) -> Tensor:
        return torch.nn.functional.elu(values) + 1.0

    def build_cache(self, expert_points: Tensor, expert_normals: Tensor) -> None:
        if expert_points.ndim != 2 or expert_points.shape[1] != 3:
            raise ValueError("expert_points must have shape [K, 3]")
        if expert_normals.shape != expert_points.shape:
            raise ValueError("expert_normals must have shape [K, 3]")
        dim = self.router.feature_dim
        score_scale = (dim**0.5 * self.router.temperature) ** -0.5
        key_features = self.router.key_projection(expert_points) * score_scale
        if self.modulation_strength:
            spatial_scale = (2 * self.modulation_strength) ** 0.5
            key_features = torch.cat(
                [key_features, spatial_scale * expert_points,
                 -self.modulation_strength * expert_points.square().sum(-1, keepdim=True)],
                dim=-1,
            )
        key_features = self._feature_map(key_features)

        # n_j^T(x-p_j) = [x,1]^T [n_j, -n_j^T p_j].
        basis_coefficients = torch.cat(
            [expert_normals, -(expert_normals * expert_points).sum(-1, keepdim=True)], dim=-1
        )
        self.cached_key_sum = key_features.sum(0)
        self.cached_key_value = key_features.transpose(0, 1) @ basis_coefficients
        self.cache_ready = True

    def forward(self, queries: Tensor) -> Tensor:
        if not self.cache_ready:
            raise RuntimeError("call build_cache before linear-attention inference")
        if queries.ndim != 2 or queries.shape[1] != 3:
            raise ValueError("queries must have shape [B, 3]")
        query_features = self.router.query_projection(queries)
        dim = self.router.feature_dim
        score_scale = (dim**0.5 * self.router.temperature) ** -0.5
        query_features = query_features * score_scale
        if self.modulation_strength:
            query_features = torch.cat(
                [query_features, (2 * self.modulation_strength) ** 0.5 * queries,
                 torch.ones_like(queries[:, :1])], dim=-1
            )
        query_features = self._feature_map(query_features)
        basis = torch.cat([queries, torch.ones_like(queries[:, :1])], dim=-1)
        numerator = ((query_features @ self.cached_key_value) * basis).sum(-1, keepdim=True)
        denominator = query_features @ self.cached_key_sum
        return numerator / denominator.clamp_min(torch.finfo(denominator.dtype).tiny).unsqueeze(-1)


class AnchorKernelRouter(Router):
    """Trainable positive low-rank attention kernel with learned spatial anchors.

    The unnormalized weight of expert ``j`` for query ``x`` is

        k(x, p_j) = sum_r exp(-beta_r ||x-c_r||^2 + a_r(x))
                        * exp(-beta_r ||p_j-c_r||^2 + b_r(p_j)),

    with learnable anchors ``c_r``, positive locality ``beta_r`` and small MLPs
    ``a`` and ``b``. Each factor is positive, so the router is a valid attention
    and factorizes exactly as ``phi_q(x)^T phi_k(p_j)``. ``AnchorKernelLinearSDF``
    uses this to evaluate the same model in time independent of ``K``.
    """
    def __init__(self, anchors: Tensor, hidden_dim: int = 64,
                 initial_locality: float = 50.0):
        super().__init__()
        if anchors.ndim != 2 or anchors.shape[1] != 3 or len(anchors) == 0:
            raise ValueError("anchors must have shape [R, 3] with R > 0")
        if initial_locality <= 0:
            raise ValueError("initial_locality must be positive")
        rank = anchors.shape[0]
        self.rank = rank
        self.anchors = nn.Parameter(anchors.detach().clone().float())
        self.log_locality = nn.Parameter(torch.full((rank,), math.log(initial_locality)))
        self.query_mlp = nn.Sequential(nn.Linear(3, hidden_dim), nn.SiLU(),
                                       nn.Linear(hidden_dim, rank))
        self.key_mlp = nn.Sequential(nn.Linear(3, hidden_dim), nn.SiLU(),
                                     nn.Linear(hidden_dim, rank))

    def _logits(self, coordinates: Tensor, mlp: nn.Module) -> Tensor:
        locality = self.log_locality.exp()
        return -locality * squared_distances(coordinates, self.anchors) + mlp(coordinates)

    def query_logits(self, queries: Tensor) -> Tensor:
        return self._logits(queries, self.query_mlp)

    def key_logits(self, expert_points: Tensor) -> Tensor:
        return self._logits(expert_points, self.key_mlp)

    @staticmethod
    def stable_features(query_logits: Tensor, key_logits: Tensor):
        """Exact rescaling: per-anchor key offsets move into the query factor."""
        key_offset = key_logits.amax(0)                        # [R]
        key_features = torch.exp(key_logits - key_offset)      # [K, R], max 1 per anchor
        shifted = query_logits + key_offset
        query_features = torch.exp(shifted - shifted.amax(-1, keepdim=True))
        return query_features, key_features, key_offset

    def forward(self, queries: Tensor, expert_points: Tensor) -> Tensor:
        if queries.ndim != 2 or queries.shape[1] != 3:
            raise ValueError("queries must have shape [B, 3]")
        if expert_points.ndim != 2 or expert_points.shape[1] != 3:
            raise ValueError("expert_points must have shape [K, 3]")
        query_features, key_features, _ = self.stable_features(
            self.query_logits(queries), self.key_logits(expert_points))
        weights = query_features @ key_features.T
        tiny = torch.finfo(weights.dtype).tiny
        return weights / weights.sum(-1, keepdim=True).clamp_min(tiny)


class AnchorKernelLinearSDF(nn.Module):
    """Exact K-independent inference for ``AnchorKernelRouter`` + separable experts.

    With router features ``phi_q``/``phi_k`` and experts ``v_j(x) = u(x)^T c_j``,
    the cache holds ``S = sum_j phi_k(p_j) c_j^T`` (``[R, d]``) and
    ``z = sum_j phi_k(p_j)``; a query returns ``phi_q(x)^T S u(x) / phi_q(x)^T z``.
    ``build_cache`` costs ``O(K R d)`` once; each query costs ``O(R d)`` plus the
    cost of ``u(x)``, independent of ``K``. Rebuild the cache whenever router or
    expert parameters, or the expert set, change.
    """
    def __init__(self, router: AnchorKernelRouter,
                 experts: SeparableExpertBank | None = None):
        super().__init__()
        experts = TangentPlaneExperts() if experts is None else experts
        if not isinstance(experts, SeparableExpertBank):
            raise TypeError("experts must be a SeparableExpertBank for an exact cache")
        self.router = router
        self.experts = experts
        self.register_buffer("cached_key_offset", torch.empty(0), persistent=False)
        self.register_buffer("cached_key_sum", torch.empty(0), persistent=False)
        self.register_buffer("cached_key_value", torch.empty(0), persistent=False)
        self.cache_ready = False

    def build_cache(self, expert_points: Tensor, expert_normals: Tensor) -> None:
        if expert_points.ndim != 2 or expert_points.shape[1] != 3:
            raise ValueError("expert_points must have shape [K, 3]")
        if expert_normals.shape != expert_points.shape:
            raise ValueError("expert_normals must have shape [K, 3]")
        key_logits = self.router.key_logits(expert_points)
        key_offset = key_logits.amax(0)
        key_features = torch.exp(key_logits - key_offset)
        basis_coefficients = self.experts.expert_coefficients(expert_points, expert_normals)
        self.cached_key_offset = key_offset
        self.cached_key_sum = key_features.sum(0)
        self.cached_key_value = key_features.T @ basis_coefficients
        self.cache_ready = True

    def forward(self, queries: Tensor) -> Tensor:
        if not self.cache_ready:
            raise RuntimeError("call build_cache before linear-attention inference")
        if queries.ndim != 2 or queries.shape[1] != 3:
            raise ValueError("queries must have shape [B, 3]")
        shifted = self.router.query_logits(queries) + self.cached_key_offset
        query_features = torch.exp(shifted - shifted.amax(-1, keepdim=True))
        basis = self.experts.query_basis(queries)
        numerator = ((query_features @ self.cached_key_value) * basis).sum(-1, keepdim=True)
        denominator = (query_features @ self.cached_key_sum).unsqueeze(-1)
        return numerator / denominator.clamp_min(torch.finfo(denominator.dtype).tiny)
