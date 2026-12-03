from dataclasses import asdict, dataclass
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

    def as_dict(self):
        return asdict(self)


def evaluate(model: nn.Module, prediction_fn, queries: Tensor, targets: Tensor,
             timing_repeats: int = 10) -> MetricRecord:
    model.eval()
    x = queries.detach().requires_grad_(True)
    predictions = prediction_fn(x)
    errors = predictions - targets
    gradient = torch.autograd.grad(predictions, x, torch.ones_like(predictions))[0]
    eikonal = (gradient.norm(dim=-1) - 1).abs().mean()
    detached = queries.detach()
    with torch.inference_mode():
        prediction_fn(detached)
        if detached.is_cuda:
            torch.cuda.synchronize(detached.device)
        start = perf_counter()
        for _ in range(timing_repeats):
            prediction_fn(detached)
        if detached.is_cuda:
            torch.cuda.synchronize(detached.device)
    return MetricRecord(errors.abs().mean().item(), errors.square().mean().sqrt().item(),
                        eikonal.item(), (perf_counter() - start) * 1000 / timing_repeats,
                        sum(p.numel() for p in model.parameters()))

