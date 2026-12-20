"""Stochastic simplex actor for SAC and later PPO (EXP-009).

The policy is Dirichlet(alpha) with alpha = kappa * m, which separates the mean allocation m
from the total concentration kappa:

* m = (1 - floor) * softmax(scores) + floor / N, where `scores` come from the existing
  attention actor (original or holdings-aware). The floor keeps every alpha_i strictly
  positive. With the same seed the base actor is built from the same random draws as the
  TD3 actor, so the initial mean allocation is within `floor` of TD3's initial clean action.
* kappa is one learnable scalar per actor (state independent, as with the state-independent
  log standard deviation often used in PPO), bounded smoothly in log space:
  log kappa = log kappa_min + (log kappa_max - log kappa_min) * sigmoid(raw).

E[w] = m exactly, Var[w_i] = m_i (1 - m_i) / (kappa + 1). Densities, entropies and samples
are those of the Dirichlet itself on the simplex, never of untransformed Gaussian logits.
Reparameterised samples use PyTorch's implicit Gamma/Dirichlet gradient
(`torch._dirichlet_grad`, Figurnov et al. 2018) with a caller-supplied generator, so each
random stream is independent of the global generator.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch.distributions.dirichlet import _Dirichlet_backward

TINY = torch.finfo(torch.float32).tiny


class _DirichletSample(torch.autograd.Function):
    """Dirichlet draw from a dedicated generator with the implicit reparameterisation gradient."""

    @staticmethod
    def forward(ctx, concentration, generator):
        x = torch._sample_dirichlet(concentration, generator=generator)
        ctx.save_for_backward(x, concentration)
        return x

    @staticmethod
    def backward(ctx, grad_output):
        x, concentration = ctx.saved_tensors
        return _Dirichlet_backward(x, concentration, grad_output), None


def dirichlet_sample(concentration: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Reparameterised sample, clamped away from exact zeros so log densities stay finite."""
    x = _DirichletSample.apply(concentration, generator)
    return x.clamp_min(TINY)


def dirichlet_log_prob(value: torch.Tensor, concentration: torch.Tensor) -> torch.Tensor:
    value = value.clamp_min(TINY)
    return (torch.xlogy(concentration - 1.0, value).sum(-1)
            + torch.lgamma(concentration.sum(-1)) - torch.lgamma(concentration).sum(-1))


def dirichlet_entropy(concentration: torch.Tensor) -> torch.Tensor:
    k = concentration.size(-1)
    a0 = concentration.sum(-1)
    return (torch.lgamma(concentration).sum(-1) - torch.lgamma(a0) - (k - a0) * torch.digamma(a0)
            - ((concentration - 1.0) * torch.digamma(concentration)).sum(-1))


def symmetric_entropy(num_assets: int, kappa: float) -> float:
    """Differential entropy of Dirichlet(kappa / N, ..., kappa / N)."""
    return float(dirichlet_entropy(torch.full((num_assets,), kappa / num_assets, dtype=torch.float64)))


def reference_kappa(num_assets: int, score_std: float = 0.1) -> float:
    """Total concentration whose expected L1 displacement at the uniform mean matches Gaussian
    score noise of SD `score_std` through an unscaled softmax at uniform scores (to first
    order): N * sqrt((1/N)(1 - 1/N)/(kappa + 1)) = score_std * sqrt(N (1 - 1/N)), i.e.
    kappa + 1 = N / score_std**2. For N = 10 and SD .1 this is 999."""
    return num_assets / score_std ** 2 - 1.0


class DirichletActor(nn.Module):
    """Wraps a score network (state -> (B, N) scores) into a Dirichlet policy."""

    def __init__(self, base: nn.Module, num_assets: int, *, kappa_init: float, kappa_min: float,
                 kappa_max: float, mean_floor: float):
        super().__init__()
        if not (0 < kappa_min < kappa_init < kappa_max) or not math.isfinite(kappa_max):
            raise ValueError("need 0 < kappa_min < kappa_init < kappa_max < inf")
        if not 0 < mean_floor < 1:
            raise ValueError("mean_floor must be in (0, 1)")
        self.base = base
        self.num_assets = num_assets
        self.mean_floor = mean_floor
        self.register_buffer("log_kappa_min", torch.tensor(math.log(kappa_min)))
        self.register_buffer("log_kappa_max", torch.tensor(math.log(kappa_max)))
        u = (math.log(kappa_init) - math.log(kappa_min)) / (math.log(kappa_max) - math.log(kappa_min))
        self.kappa_raw = nn.Parameter(torch.tensor(math.log(u / (1 - u))))   # no random draws

    def kappa(self) -> torch.Tensor:
        span = self.log_kappa_max - self.log_kappa_min
        return torch.exp(self.log_kappa_min + span * torch.sigmoid(self.kappa_raw))

    def mean(self, state) -> torch.Tensor:
        scores = self.base(state)
        if not torch.isfinite(scores).all():
            raise FloatingPointError("non-finite actor scores")
        return (1 - self.mean_floor) * torch.softmax(scores, dim=-1) + self.mean_floor / self.num_assets

    def parameters_of(self, state):
        """(mean allocation (B, N), total concentration (), Dirichlet concentration (B, N))."""
        m = self.mean(state)
        kappa = self.kappa()
        return m, kappa, kappa * m

    def forward(self, state):
        return self.parameters_of(state)[2]

    def sample(self, state, generator: torch.Generator):
        """Reparameterised weights and their log densities."""
        alpha = self(state)
        w = dirichlet_sample(alpha, generator)
        return w, dirichlet_log_prob(w, alpha), alpha

    def log_prob(self, state, weights):
        return dirichlet_log_prob(weights, self(state))

    def entropy(self, state):
        return dirichlet_entropy(self(state))
