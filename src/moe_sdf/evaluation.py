from dataclasses import asdict, dataclass
from statistics import median
from time import perf_counter
import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class MetricRecord:
    mae: float
    rmse: float
    eikonal_error: float
    latency_ms: float
    parameter_count: int
    latency_median_ms: float
    latency_p95_ms: float

    def as_dict(self):
        return asdict(self)


def evaluate(model: nn.Module, prediction_fn, queries: Tensor, targets: Tensor,
             timing_repeats: int = 10, timing_warmup: int = 5) -> MetricRecord:
    if timing_repeats < 1 or timing_warmup < 0:
        raise ValueError("timing_repeats must be positive and timing_warmup nonnegative")
    model.eval()
    x = queries.detach().requires_grad_(True)
    predictions = prediction_fn(x)
    errors = predictions - targets
    gradient = torch.autograd.grad(predictions, x, torch.ones_like(predictions))[0]
    eikonal = (gradient.norm(dim=-1) - 1).abs().mean()
    detached = queries.detach()
    with torch.inference_mode():
        for _ in range(timing_warmup):
            prediction_fn(detached)
        latencies = []
        for _ in range(timing_repeats):
            if detached.is_cuda:
                torch.cuda.synchronize(detached.device)
            start = perf_counter()
            prediction_fn(detached)
            if detached.is_cuda:
                torch.cuda.synchronize(detached.device)
            latencies.append((perf_counter() - start) * 1000)
    ordered = sorted(latencies)
    p95 = ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]
    return MetricRecord(
        errors.abs().mean().item(), errors.square().mean().sqrt().item(),
        eikonal.item(), sum(latencies) / len(latencies),
        sum(p.numel() for p in model.parameters()), median(latencies), p95,
    )

