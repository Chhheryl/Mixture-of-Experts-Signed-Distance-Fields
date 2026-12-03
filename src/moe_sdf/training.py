from dataclasses import dataclass
from typing import Callable
import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class LossRecord:
    total: float
    sdf: float
    eikonal: float


def sdf_eikonal_loss(prediction_fn: Callable[[Tensor], Tensor], queries: Tensor,
                      targets: Tensor, eikonal_weight: float = .1):
    x = queries.detach().requires_grad_(eikonal_weight > 0)
    predictions = prediction_fn(x)
    sdf = torch.nn.functional.l1_loss(predictions, targets)
    if eikonal_weight > 0:
        gradient = torch.autograd.grad(predictions, x, torch.ones_like(predictions),
                                       create_graph=True)[0]
        eikonal = (gradient.norm(dim=-1) - 1).square().mean()
    else:
        eikonal = sdf.new_zeros(())
    return sdf + eikonal_weight * eikonal, sdf, eikonal


class Trainer:
    """Common baseline/MoE training step via a prediction callable."""
    def __init__(self, model: nn.Module, optimizer: torch.optim.Optimizer,
                 eikonal_weight: float = .1):
        self.model, self.optimizer = model, optimizer
        self.eikonal_weight = eikonal_weight

    def step(self, prediction_fn, queries, targets) -> LossRecord:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        total, sdf, eikonal = sdf_eikonal_loss(prediction_fn, queries, targets,
                                               self.eikonal_weight)
        total.backward()
        self.optimizer.step()
        return LossRecord(total.item(), sdf.item(), eikonal.item())

