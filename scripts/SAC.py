"""Soft Actor-Critic with a Dirichlet simplex policy (EXP-009). Individual research code.

Follows Haarnoja et al. (2018, arXiv:1812.05905, Algorithm 1): twin soft Q-functions trained
independently, Polyak-averaged target critics, no value network and no target actor,
one-step soft Bellman targets with next actions sampled from the current policy,
reparameterised actor updates against the minimum of the two critics, and dual gradient
descent on the temperature. No TD3 smoothing, external exploration noise or actor penalties.

  y      = r + gamma (1 - terminal) [min_i Qbar_i(s', a') - alpha log pi(a'|s')],  a' ~ pi(.|s')
  J_Q    = sum_i mean (Q_i(s, a) - y)^2
  J_pi   = mean [alpha log pi(a~|s) - min_i Q_i(s, a~)],  a~ reparameterised from pi(.|s)
  J_alpha = mean [-log(alpha) (log pi(a~|s) + target_entropy)]   (alpha rises when entropy < target)

Soft Q-values include future entropy bonuses. They are not expected net financial returns.
Shared attention networks and the replay buffer come from scripts.holdings (unmodified
teammate classes are subclassed there, never edited).
"""
from __future__ import annotations

import contextlib
import copy
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.dirichlet import DirichletActor, reference_kappa, symmetric_entropy
from scripts.TD3 import DDPG_NOTEBOOK_MODEL_KWARGS, check_finite, seed_everything

STREAMS = dict(interaction=1, update=2, target=3)   # generator seed offsets (x 1_000_003)


@dataclass(frozen=True)
class SACConfig:
    gamma: float = 0.99
    tau: float = 0.005
    actor_lr: float = 1e-4          # matched to the repository's TD3 actor
    critic_lr: float = 1e-3         # matched to the repository's TD3 critics
    temperature_lr: float = 3e-4    # Haarnoja et al. (2018), Table 1
    batch_size: int = 64
    initial_temperature: float = .01
    target_entropy: Optional[float] = None   # None: entropy of symmetric Dirichlet(kappa_ref / N)
    kappa_init: Optional[float] = None       # None: kappa_ref = 100 N - 1
    kappa_min: Optional[float] = None        # None: N (Dirichlet(1,...,1) at the uniform mean)
    kappa_max: float = 1e5
    mean_floor: float = 1e-3
    seed: int = 0
    device: str = "cpu"
    algorithm: str = "sac-dirichlet"

    def __post_init__(self):
        for name in ("gamma", "tau", "actor_lr", "critic_lr", "temperature_lr", "initial_temperature",
                     "kappa_max", "mean_floor"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if not 0 <= self.gamma <= 1 or not 0 < self.tau <= 1:
            raise ValueError("need 0 <= gamma <= 1 and 0 < tau <= 1")
        if min(self.actor_lr, self.critic_lr, self.temperature_lr, self.initial_temperature) <= 0:
            raise ValueError("learning rates and initial temperature must be positive")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")

    def resolved(self, num_assets: int) -> dict:
        kappa = reference_kappa(num_assets) if self.kappa_init is None else self.kappa_init
        return dict(kappa_init=kappa, kappa_min=float(num_assets) if self.kappa_min is None else self.kappa_min,
                    kappa_max=self.kappa_max, mean_floor=self.mean_floor,
                    target_entropy=symmetric_entropy(num_assets, kappa) if self.target_entropy is None
                    else self.target_entropy)


@contextlib.contextmanager
def _eval_mode(module: nn.Module):
    was = module.training
    module.eval()
    try:
        yield
    finally:
        module.train(was)


class SACAgent:
    def __init__(self, actor: DirichletActor, critics, config: SACConfig, num_assets: int, replay_buffer,
                 target_entropy: float):
        if len(critics) != 2:
            raise ValueError("SAC uses exactly two critics")
        self.config = config
        self.num_assets = num_assets
        self.device = torch.device(config.device)
        self.actor = actor.to(self.device)
        self.critics = nn.ModuleList(critics).to(self.device)
        self.critic_targets = copy.deepcopy(self.critics).requires_grad_(False)
        self.log_temperature = torch.tensor(math.log(config.initial_temperature), device=self.device,
                                            requires_grad=True)
        self.target_entropy = float(target_entropy)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=config.actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critics.parameters(), lr=config.critic_lr)
        self.temperature_optimizer = torch.optim.Adam([self.log_temperature], lr=config.temperature_lr)
        self.replay_buffer = replay_buffer
        self.replay_buffer.device = self.device
        self.generators = {k: torch.Generator(device=self.device).manual_seed(config.seed + v * 1_000_003)
                           for k, v in STREAMS.items()}
        self.critic_updates = self.actor_updates = self.target_updates = 0

    # -- acting -----------------------------------------------------------------
    @property
    def temperature(self) -> float:
        return float(self.log_temperature.exp())

    @torch.no_grad()
    def distribution(self, state):
        tensor_state = self.replay_buffer.state_to_tensor(state)
        with _eval_mode(self.actor):
            m, kappa, alpha = self.actor.parameters_of(tensor_state)
        return m.squeeze(0), kappa, alpha.squeeze(0)

    @torch.no_grad()
    def select_action(self, state, noise: bool, generator: Optional[torch.Generator] = None) -> np.ndarray:
        """noise=False: Dirichlet mean (deterministic). noise=True: one draw from the
        interaction stream, or from `generator` (reproducible stochastic evaluation)."""
        m, _, alpha = self.distribution(state)
        if not noise:
            w = m
        else:
            g = self.generators["interaction"] if generator is None else generator
            w = torch._sample_dirichlet(alpha.unsqueeze(0), generator=g).squeeze(0).clamp_min(0)
            w = w / w.sum()
        check_finite("action", w)
        return w.cpu().numpy().astype(np.float32)

    def store(self, state, action, reward, next_state, terminal: bool) -> None:
        reward = float(reward)
        check_finite("reward", reward)

        def frozen(x):
            y = np.array(x, dtype=np.float32, copy=True)
            y.setflags(write=False)
            return y
        self.replay_buffer.add((tuple(frozen(x) for x in state), frozen(action), reward,
                                tuple(frozen(x) for x in next_state), float(terminal)))

    # -- learning ---------------------------------------------------------------
    def min_q(self, critics, states, actions):
        qs = [c(states, actions) for c in critics]
        for i, q in enumerate(qs):
            check_finite(f"critic {i + 1}", q)
        return torch.min(qs[0], qs[1]), qs

    @torch.no_grad()
    def compute_targets(self, rewards, next_states, terminals):
        a, logp, _ = self.actor.sample(next_states, self.generators["target"])
        q_next, _ = self.min_q(self.critic_targets, next_states, a)
        temperature = self.log_temperature.exp()
        return rewards + self.config.gamma * (1.0 - terminals) * (q_next - temperature * logp), logp

    def update(self) -> Optional[dict]:
        if len(self.replay_buffer) < self.config.batch_size:
            return None
        states, actions, rewards, next_states, terminals = self.replay_buffer.sample(self.config.batch_size)
        targets, next_logp = self.compute_targets(rewards, next_states, terminals)
        check_finite("soft targets", targets)
        q1, q2 = (c(states, actions) for c in self.critics)
        critic_loss = F.mse_loss(q1, targets) + F.mse_loss(q2, targets)
        check_finite("critic loss", critic_loss)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()
        self.critic_updates += 1
        metrics = dict(critic_loss=critic_loss.item(), target_mean=targets.mean().item(),
                       q1_mean=q1.mean().item(), q2_mean=q2.mean().item(),
                       disagreement=(q1 - q2).abs().mean().item(), next_log_prob=next_logp.mean().item())
        metrics.update(self.update_actor_and_temperature(states))
        self.soft_update_targets()
        self.target_updates += 1
        return metrics

    def update_actor_and_temperature(self, states) -> dict:
        states = tuple(s.detach() for s in states)
        temperature = self.log_temperature.exp().detach()
        self.critics.requires_grad_(False)
        try:
            w, logp, alpha = self.actor.sample(states, self.generators["update"])
            q, _ = self.min_q(self.critics, states, w)
            entropy_term = (temperature * logp).mean()
            q_term = -q.mean()
            actor_loss = entropy_term + q_term
            check_finite("actor loss", actor_loss)
            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            self.actor_optimizer.step()
        finally:
            self.critics.requires_grad_(True)
        self.actor_updates += 1
        temperature_loss = -(self.log_temperature * (logp.detach() + self.target_entropy)).mean()
        self.temperature_optimizer.zero_grad(set_to_none=True)
        temperature_loss.backward()
        self.temperature_optimizer.step()
        with torch.no_grad():
            m = alpha / alpha.sum(-1, keepdim=True)
            return dict(actor_loss=actor_loss.item(), actor_entropy_term=entropy_term.item(),
                        actor_q_term=q_term.item(), log_prob=logp.mean().item(),
                        entropy=float(-logp.mean()), analytic_entropy=self.actor_entropy(alpha),
                        temperature=float(self.log_temperature.exp()), temperature_loss=temperature_loss.item(),
                        kappa=float(alpha.sum(-1).mean()), sample_l1=float((w - m).abs().sum(-1).mean()),
                        mean_max=float(m.max(-1).values.mean()))

    @staticmethod
    def actor_entropy(alpha):
        from scripts.dirichlet import dirichlet_entropy
        return float(dirichlet_entropy(alpha).mean())

    @torch.no_grad()
    def soft_update_targets(self) -> None:
        tau = self.config.tau
        for target, source in zip(self.critic_targets.parameters(), self.critics.parameters()):
            target.mul_(1.0 - tau).add_(source, alpha=tau)

    def update_counts(self) -> dict:
        return {"critic": self.critic_updates, "actor": self.actor_updates, "target": self.target_updates}

    # -- persistence ------------------------------------------------------------
    def state_dict(self, full: bool = False) -> dict:
        out = dict(actor=self.actor.state_dict(), critics=self.critics.state_dict(),
                   critic_targets=self.critic_targets.state_dict(),
                   log_temperature=self.log_temperature.detach().clone(), updates=self.update_counts())
        if full:
            out.update(actor_optimizer=self.actor_optimizer.state_dict(),
                       critic_optimizer=self.critic_optimizer.state_dict(),
                       temperature_optimizer=self.temperature_optimizer.state_dict(),
                       generators={k: g.get_state() for k, g in self.generators.items()})
        return out

    def load_state_dict(self, state: dict) -> None:
        self.actor.load_state_dict(state["actor"])
        self.critics.load_state_dict(state["critics"])
        self.critic_targets.load_state_dict(state["critic_targets"])
        with torch.no_grad():
            self.log_temperature.copy_(state["log_temperature"])
        for k, v in state["updates"].items():
            setattr(self, k + "_updates", v)
        if "generators" in state:
            self.actor_optimizer.load_state_dict(state["actor_optimizer"])
            self.critic_optimizer.load_state_dict(state["critic_optimizer"])
            self.temperature_optimizer.load_state_dict(state["temperature_optimizer"])
            for k, g in self.generators.items():
                g.set_state(state["generators"][k])


def build_sac_agent(num_assets: int, num_features: int, config: SACConfig = SACConfig(),
                    model_kwargs: Optional[dict] = None, state: str = "holdings") -> SACAgent:
    """Seed, then build the base actor first (the same draws as the TD3 actor for this seed)
    and two independently initialised critics (consecutive draws, as TD3's twin critics)."""
    from scripts.holdings import models
    actor_cls, critic_cls, buffer_cls = models(state)
    kwargs = dict(DDPG_NOTEBOOK_MODEL_KWARGS if model_kwargs is None else model_kwargs)
    seed_everything(config.seed)
    base = actor_cls(F=num_features, num_stocks=num_assets, **kwargs)
    critics = [critic_cls(F=num_features, num_stocks=num_assets, **kwargs) for _ in range(2)]
    r = config.resolved(num_assets)
    actor = DirichletActor(base, num_assets, kappa_init=r["kappa_init"], kappa_min=r["kappa_min"],
                           kappa_max=r["kappa_max"], mean_floor=r["mean_floor"])
    agent = SACAgent(actor, critics, config, num_assets, buffer_cls(), r["target_entropy"])
    agent.architecture = dict(num_assets=num_assets, num_features=num_features, model_kwargs=kwargs,
                              state=state, policy="dirichlet", **r)
    return agent
