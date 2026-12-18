"""EXP-005B: optional holdings-aware state for the shared attention actor and critic.

Provisional individual research code. Chris's `ModelsAttention.py` and `ReplayBuffer.py`
are imported and subclassed, never modified.

State semantics (decision at close t)
-------------------------------------
original  (pending, obs)
holdings  (pending, obs, held)

* obs      seven-session market window ending at t, shape (W, O*F), unchanged.
* pending  the target submitted at t-1, queued for execution at close t (zero after reset).
* held     actual risky-asset weights of the broker before the decision at t: positions
           marked at the broker's bid divided by net liquidation value, read after the
           previous `env.step` returned (all zero after reset). Cash is not stored; the
           models derive it as 1 - sum(held), which equals the broker's cash weight
           because the account is long-only and unlevered.

Architecture
------------
Each asset's per-stock input gains two scalars, its actual weight and the broadcast cash
weight, appended after the existing inputs:

  actor   [z_i, market, pending_i, mean(pending), held_i, cash]   (2E + 2  ->  2E + 4)
  critic  [z_i, pending_i, action_i, held_i, cash]                 (E + 2   ->  E + 4)

Only the first linear layer of the actor head and of the critic's per-stock network
`phi` widen. The market encoder, attention, pooling, `rho`, the action transformation
and the learning equations are untouched. The new input columns are initialised to
zero and the original columns keep the exact values drawn by the original constructor,
without consuming extra random numbers. An untrained holdings-aware network therefore
computes exactly the same function as the original network built from the same seed,
and every later difference comes from learning with the additional inputs. The extra
weights receive ordinary gradients (their inputs are nonzero once the agent trades).
Each widened layer adds 2 x hidden_dim weights.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from scripts.ModelsAttention import Actor, Critic
from scripts.ReplayBuffer import ReplayBuffer

STATES = ("original", "holdings")
EXTRA_INPUTS = 2  # actual weight of the asset, broadcast cash weight


def _widen(layer: nn.Linear, extra: int) -> nn.Linear:
    """Copy `layer` into a wider layer whose additional input columns are zero.
    Uses skip_init so that no random numbers are drawn."""
    wide = torch.nn.utils.skip_init(nn.Linear, layer.in_features + extra, layer.out_features,
                                    bias=layer.bias is not None,
                                    device=layer.weight.device, dtype=layer.weight.dtype)
    with torch.no_grad():
        wide.weight.zero_()
        wide.weight[:, :layer.in_features].copy_(layer.weight)
        if layer.bias is not None:
            wide.bias.copy_(layer.bias)
    return wide


def holdings_features(held: torch.Tensor) -> torch.Tensor:
    """(B, O) actual risky weights -> (B, O, 2) per-asset [weight, cash]."""
    cash = (1.0 - held.sum(dim=1, keepdim=True)).expand_as(held)
    return torch.stack([held, cash], dim=-1)


class HoldingsActor(Actor):
    def __init__(self, F, num_stocks, **kwargs):
        super().__init__(F, num_stocks, **kwargs)
        self.actor[0] = _widen(self.actor[0], EXTRA_INPUTS)

    def forward(self, state, stock_ids=None):
        prev_action, obs, held = state
        z = self.encoder(obs, stock_ids)
        B, O, C = z.shape
        market = z.mean(dim=1, keepdim=True).expand(-1, O, -1)
        prev = prev_action.unsqueeze(-1)
        prev_mean = prev_action.mean(dim=1, keepdim=True).unsqueeze(-1).expand(-1, O, -1)
        x = torch.cat([z, market, prev, prev_mean, holdings_features(held)], dim=-1)
        return self.actor(x).squeeze(-1) + prev_action


class HoldingsCritic(Critic):
    def __init__(self, F, num_stocks, **kwargs):
        super().__init__(F, num_stocks, **kwargs)
        self.phi[0] = _widen(self.phi[0], EXTRA_INPUTS)

    def forward(self, state, action, stock_ids=None):
        prev_action, obs, held = state
        z = self.encoder(obs, stock_ids)
        x = torch.cat([z, prev_action.unsqueeze(-1), action.unsqueeze(-1),
                       holdings_features(held)], dim=-1)
        return self.rho(self.phi(x).mean(dim=1)).squeeze(-1)


class HoldingsReplayBuffer(ReplayBuffer):
    """Chris's buffer, extended to three-part states. Sampling is unchanged."""

    def state_to_tensor(self, state):
        prev_action, obs, held = state
        if isinstance(obs, tuple):   # a sampled batch: tuples of per-transition arrays
            base = super().state_to_tensor((prev_action, obs))
            held = torch.tensor(np.array(held), dtype=torch.float32)
        else:
            base = super().state_to_tensor((prev_action, obs))
            held = torch.tensor(held, dtype=torch.float32)
        held = held.reshape(-1, base[0].shape[-1]).to(self.device)
        return base[0], base[1], held


def models(state: str):
    """(actor class, critic class, replay buffer class) for a state representation."""
    if state == "original":
        return Actor, Critic, ReplayBuffer
    if state == "holdings":
        return HoldingsActor, HoldingsCritic, HoldingsReplayBuffer
    raise ValueError(f"state must be one of {STATES}, got {state!r}")


def parameter_count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def broker_holdings(env) -> np.ndarray:
    """Actual pre-decision risky weights in action order, read from the live broker.
    Checks that 1 - sum equals the broker's own cash weight."""
    broker = env.broker
    weights = broker.holdings_weights()
    held = np.array([float(weights.get(c, 0.0)) for c in env.action_space.contracts])
    cash = float(weights.get(broker.base_currency, 0.0))
    if held.min() < 0 or abs(1.0 - held.sum() - cash) > 1e-9 or not np.isfinite(held).all():
        raise RuntimeError("broker holdings are not long-only, unlevered weights summing with cash to one")
    return held.astype(np.float32)
