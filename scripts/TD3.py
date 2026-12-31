"""Configurable deterministic actor-critic agent (Area 3: corrected DDPG -> TD3).

Three independent switches in `AgentConfig` turn corrected DDPG into TD3:
  * num_critics (1 or 2): clipped double-Q. Each critic has its own target
    network. Both target critics evaluate the same target action, and the
    detached Bellman target uses their minimum. Both critics are trained
    against that one target; the actor is optimised through critic 1 only.
  * policy_delay (>= 1): the actor and all target networks are updated once
    every `policy_delay` completed critic updates.
  * target_smoothing ("none" | "logit" | "projection"): clipped Gaussian noise
    on the target action, used only when building Bellman targets.
      logit:      a' = softmax(beta * (scores + clip(eps, -c, c)))
      projection: a' = Proj_simplex(softmax(beta * scores) + clip(eps, -c, c))
    (EXP-002 compares the two; neither has been shown to be better.) The
    smoothing noise comes from its own seeded generator, separate from the
    exploration noise generator. A zero noise std or clip bound switches
    smoothing off entirely (no noise drawn, no projection), so the target is
    exactly the unsmoothed one.
`AgentConfig.ddpg()`, `.twin_ddpg()` and `.td3(smoothing)` give the compared
variants; with every switch off the agent is the corrected single-critic DDPG.

Corrections relative to DDPG/DDPG.ipynb (Chris's notebook is unchanged):
  * Action transformation: per-state softmax of the actor scores with an
    inverse temperature (EXP-001 option C), so a state's action never depends
    on the rest of the minibatch. Long-only, fully invested. Chris's shared
    `Enviroment.get_action` (global std scaling) is not used or modified.
  * `select_action(state, noise=False)` is deterministic; exploration noise is
    Gaussian noise on the scores (logits) from a seeded generator.
  * Terminal masking: only genuine terminal states (bankruptcy) stop
    bootstrapping. Running out of data is a truncation of a continuing task:
    the transition is stored with terminal=False and bootstraps from the
    returned next observation, which tradingenv 0.1.3 builds from data inside
    the environment's own split.
  * The first state's previous action is the environment's real pending
    action after reset (tradingenv queues an all-zero, all-cash action when
    steps_delay=1), not a random portfolio.
  * Targets are computed under no_grad from target networks; target networks
    receive only soft (Polyak) updates.

Failures are explicit rather than silent:
  * Bankruptcy is unexpected under the current long-only, fully invested
    configuration (positive prices, proportional costs). tradingenv 0.1.3 raises
    EndOfEpisodeError out of env.step() on bankruptcy, with no reward or next
    observation. `run_episode` raises UnexpectedBankruptcyError for that, and
    for a step that leaves net liquidation value <= 0; it never stores the
    bankrupt step or fabricates a reward, and the run must be treated as failed.
    Terminal masking stays available in `Agent.store` for a future
    configuration in which bankruptcy is a modelled outcome.
  * Non-finite actor scores, actions, rewards (training and evaluation), target
    critic estimates (each critic, before the minimum), critic targets or losses
    raise NonFiniteValueError. Non-finite hyperparameters or exploration-noise
    settings raise ValueError.
  * `Agent.store` keeps read-only copies, so later changes to the caller's
    arrays cannot alter stored experience.

The shared attention models and replay buffer are reused unchanged. Run with
the repository root on sys.path (the Colab notebooks `%cd` into it).
"""

from __future__ import annotations

import contextlib
import copy
import math
import random
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.ModelsAttention import Actor, Critic
from scripts.ReplayBuffer import ReplayBuffer

try:
    from tradingenv.broker.broker import EndOfEpisodeError
except ImportError:  # tradingenv not installed: synthetic environments can still raise this.
    class EndOfEpisodeError(Exception):
        """Stand-in for tradingenv.broker.broker.EndOfEpisodeError."""


class UnexpectedBankruptcyError(RuntimeError):
    """The portfolio went bankrupt, which the current configuration should never allow."""


class NonFiniteValueError(FloatingPointError):
    """A score, reward, target or loss was NaN or infinite."""


def check_finite(name: str, value) -> None:
    finite = torch.isfinite(value).all().item() if torch.is_tensor(value) else bool(np.all(np.isfinite(value)))
    if not finite:
        raise NonFiniteValueError(f"non-finite {name}: {value}")


def _frozen_copy(array, dtype=np.float32) -> np.ndarray:
    copied = np.array(array, dtype=dtype, copy=True)
    copied.setflags(write=False)
    return copied


# Model settings used by DDPG/DDPG.ipynb; use the same for every compared variant.
DDPG_NOTEBOOK_MODEL_KWARGS = {"num_attention_layers": 2}

SMOOTHING_MODES = ("none", "logit", "projection")
# Provisional TD3 smoothing settings (c = 2.5 sigma, TD3's 0.5 / 0.2 ratio). Logit: TD3's
# published sigma and clip, in score units. Projection: in weight units, chosen so that on the
# uniform 10-asset portfolio its allocation perturbation (0.188) is close to logit's (0.150)
# in EXP-002. Not tuned.
TD3_SMOOTHING_DEFAULTS = {
    "logit": {"target_noise_std": 0.2, "target_noise_clip": 0.5},
    "projection": {"target_noise_std": 0.025, "target_noise_clip": 0.0625},
}


@dataclass(frozen=True)
class AgentConfig:
    gamma: float = 0.99
    tau: float = 0.005
    actor_lr: float = 1e-4
    critic_lr: float = 1e-3
    batch_size: int = 64
    inverse_temperature: float = 1.0   # weights = softmax(inverse_temperature * scores)
    exploration_std: float = 0.1       # std of Gaussian noise added to scores when noise=True
    num_critics: int = 1               # 2 = clipped double-Q
    policy_delay: int = 1              # actor and target updates every `policy_delay` critic updates
    target_smoothing: str = "none"     # "none" | "logit" | "projection"
    target_noise_std: float = 0.0      # std of the target-smoothing noise (score or weight units)
    target_noise_clip: float = 0.0     # noise clipped to [-clip, clip]
    seed: int = 0
    device: str = "cpu"
    turnover_lambda: float = 0.0  # actor only, in scaled reward units
    concentration_lambda: float = 0.0  # actor only, in scaled reward units (EXP-008B)

    def __post_init__(self):
        for name in ("gamma", "tau", "actor_lr", "critic_lr", "inverse_temperature", "exploration_std",
                     "target_noise_std", "target_noise_clip", "turnover_lambda",
                     "concentration_lambda"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite, got {getattr(self, name)}")
        if self.turnover_lambda < 0:
            raise ValueError("turnover_lambda must be nonnegative")
        if self.concentration_lambda < 0:
            raise ValueError("concentration_lambda must be nonnegative")
        if self.actor_lr <= 0 or self.critic_lr <= 0:
            raise ValueError("actor_lr and critic_lr must be > 0")
        if self.num_critics not in (1, 2):
            raise ValueError("num_critics must be 1 or 2")
        if not isinstance(self.policy_delay, int) or self.policy_delay < 1:
            raise ValueError("policy_delay must be an integer >= 1")
        if self.target_smoothing not in SMOOTHING_MODES:
            raise ValueError(f"target_smoothing must be one of {SMOOTHING_MODES}")
        if self.target_noise_std < 0 or self.target_noise_clip < 0:
            raise ValueError("target_noise_std and target_noise_clip must be >= 0")
        if self.target_smoothing == "none" and (self.target_noise_std or self.target_noise_clip):
            raise ValueError("target noise settings need target_smoothing 'logit' or 'projection'")
        if not 0.0 <= self.gamma <= 1.0 or not 0.0 < self.tau <= 1.0:
            raise ValueError("gamma must be in [0, 1] and tau in (0, 1]")
        if self.inverse_temperature <= 0 or self.exploration_std < 0 or self.batch_size < 1:
            raise ValueError("inverse_temperature must be > 0, exploration_std >= 0, batch_size >= 1")

    @classmethod
    def ddpg(cls, **overrides) -> "AgentConfig":
        """Corrected DDPG: one critic, no delay, no smoothing."""
        return cls(**overrides)

    @classmethod
    def twin_ddpg(cls, **overrides) -> "AgentConfig":
        """Corrected DDPG with clipped double-Q only."""
        return cls(**{"num_critics": 2, **overrides})

    @classmethod
    def td3(cls, smoothing: str = "logit", **overrides) -> "AgentConfig":
        """Twin critics, policy delay 2 and the chosen target smoothing."""
        if smoothing not in TD3_SMOOTHING_DEFAULTS:
            raise ValueError(f"TD3 smoothing must be one of {tuple(TD3_SMOOTHING_DEFAULTS)}")
        return cls(**{"num_critics": 2, "policy_delay": 2, "target_smoothing": smoothing,
                      **TD3_SMOOTHING_DEFAULTS[smoothing], **overrides})


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (the shared ReplayBuffer samples with `random`)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def scores_to_weights(scores: torch.Tensor, inverse_temperature: float = 1.0) -> torch.Tensor:
    """Long-only, fully invested weights: softmax over assets, independently per state."""
    return F.softmax(inverse_temperature * scores, dim=-1)


def project_simplex(v: torch.Tensor) -> torch.Tensor:
    """Euclidean projection of each row of v onto {w >= 0, sum w = 1} (sort-based).
    Same algorithm as the EXP-002 diagnostic, where it was validated against bisection."""
    u, _ = torch.sort(v, dim=-1, descending=True)
    css = u.cumsum(dim=-1) - 1.0
    k = torch.arange(1, v.shape[-1] + 1, dtype=v.dtype, device=v.device)
    rho = ((u - css / k) > 0).to(v.dtype).mul(k).amax(dim=-1, keepdim=True)  # largest valid k
    theta = css.gather(-1, rho.long() - 1) / rho
    return (v - theta).clamp_min(0.0)


def target_turnover(weights: torch.Tensor, pending: torch.Tensor) -> torch.Tensor:
    """One-way change per row. A reset has no previous fully invested order."""
    previous = pending.detach()
    valid = (previous >= 0).all(-1) & ((previous.sum(-1) - 1).abs() <= 1e-5)
    distance = 0.5 * (weights - previous).abs().sum(-1)
    return distance.masked_fill(~valid, 0.)


def portfolio_concentration(weights: torch.Tensor) -> torch.Tensor:
    """Normalised risky HHI per row: 0 at equal weights, 1 in a single asset.
    For weights on the simplex, sum(w^2) - 1/N equals sum((w - 1/N)^2)."""
    n = weights.shape[-1]
    if n < 2:
        raise ValueError("concentration needs at least two assets")
    return ((weights * weights).sum(-1) - 1. / n) / (1. - 1. / n)


def initial_pending_action(num_assets: int) -> np.ndarray:
    """Pending action right after reset: tradingenv queues an all-zero (all-cash) action."""
    return np.zeros(num_assets, dtype=np.float32)


@contextlib.contextmanager
def _eval_mode(module: nn.Module):
    was_training = module.training
    module.eval()
    try:
        yield module
    finally:
        module.train(was_training)


class Agent:
    """Deterministic actor with one or two critics."""

    def __init__(self, actor: nn.Module, critics: Sequence[nn.Module], config: AgentConfig, num_assets: int,
                 replay_buffer: Optional[ReplayBuffer] = None):
        if len(critics) != config.num_critics:
            raise ValueError(f"expected {config.num_critics} critic(s), got {len(critics)}")
        self.config = config
        self.num_assets = num_assets
        self.device = torch.device(config.device)
        self.actor = actor.to(self.device)
        self.critics = nn.ModuleList(critics).to(self.device)
        self.actor_target = copy.deepcopy(self.actor).requires_grad_(False)
        self.critic_targets = copy.deepcopy(self.critics).requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=config.actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critics.parameters(), lr=config.critic_lr)
        self.replay_buffer = replay_buffer if replay_buffer is not None else ReplayBuffer()
        self.replay_buffer.device = self.device  # sampled tensors on the agent's device
        # Separate streams: enabling target smoothing must not shift the exploration noise.
        self.noise_generator = torch.Generator(device=self.device).manual_seed(config.seed)
        self.target_noise_generator = torch.Generator(device=self.device).manual_seed(config.seed + 1_000_003)
        self.exploration_std = config.exploration_std
        self.critic_updates = 0   # completed critic updates (skipped calls are not counted)
        self.actor_updates = 0
        self.target_updates = 0
        self.alpha = 1
        self.div_term = 0.1
        self.exploration_eps = self.exploration_std
        self.dirichlet_noise = True

    # -- policy --------------------------------------------------------------
    def policy(self, scores: torch.Tensor) -> torch.Tensor:
        return scores_to_weights(scores, self.config.inverse_temperature)

    @torch.no_grad()
    def select_action(self, state, noise: bool) -> np.ndarray:
        """state = (pending action (O,), observation (W, O*F)[, actual risky weights (O,)]).
        Deterministic if noise=False."""
    
        tensor_state = self.replay_buffer.state_to_tensor(state)
    
        with _eval_mode(self.actor):
            scores = self.actor(tensor_state).squeeze(0)
    
        check_finite("actor scores", scores)
    
        if self.dirichlet_noise:
            action = self.policy(scores)
    
            if noise and self.alpha > 0 and self.exploration_eps > 0:
                alpha = torch.full_like(action, self.alpha)
                gamma = torch._standard_gamma(
                    alpha, generator=self.noise_generator
                )
                gamma = gamma.clamp_min(torch.finfo(gamma.dtype).tiny)
                dirichlet = gamma / gamma.sum(dim=-1, keepdim=True)
    
                action = (
                    (1 - self.exploration_eps) * action
                    + self.exploration_eps * dirichlet
                )
    
            check_finite("action", action)
            return action.cpu().numpy()
    
        mode = self.config.target_smoothing
    
        if not self.smoothing_active or not noise:
            return self.policy(scores).cpu().numpy()
    
        target_noise = self.target_noise(scores.shape)
    
        if mode == "logit":
            action = self.policy(scores + target_noise)
        else:
            action = project_simplex(self.policy(scores) + target_noise)
    
        check_finite("action", action)
        return action.cpu().numpy()

    def set_exploration_std(self, std: float) -> None:
        if not math.isfinite(std) or std < 0:
            raise ValueError(f"exploration std must be finite and >= 0, got {std}")
        self.exploration_std = std

    # -- experience -----------------------------------------------------------
    def store(self, state, action, reward: float, next_state, terminal: bool) -> None:
        """terminal=True only for genuine terminal states. Truncation (end of data,
        step limits) must be stored with terminal=False and a valid next_state.
        Stores read-only copies of every array."""
        reward = float(reward)
        check_finite("reward", reward)
        if len(state) != len(next_state):
            raise ValueError("state and next state must have the same components")
        self.replay_buffer.add((tuple(_frozen_copy(x) for x in state), _frozen_copy(action), reward,
                                tuple(_frozen_copy(x) for x in next_state), float(terminal)))

    # -- learning -------------------------------------------------------------
    def target_noise(self, shape) -> torch.Tensor:
        std, clip = self.config.target_noise_std, self.config.target_noise_clip
        noise = std * torch.randn(shape, generator=self.target_noise_generator, device=self.device)
        return noise.clamp(-clip, clip)

    @property
    def smoothing_active(self) -> bool:
        """False when smoothing is off or its noise is zero (std or clip bound 0)."""
        c = self.config
        return c.target_smoothing != "none" and c.target_noise_std > 0 and c.target_noise_clip > 0

    def target_action(self, next_scores: torch.Tensor) -> torch.Tensor:
        """Target-policy action, smoothed as configured (Bellman targets only)."""
        mode = self.config.target_smoothing
        if not self.smoothing_active:   # bypass: exactly the unsmoothed policy, no noise drawn
            return self.policy(next_scores)
        noise = self.target_noise(next_scores.shape)
        if mode == "logit":
            return self.policy(next_scores + noise)
        return project_simplex(self.policy(next_scores) + noise)

    @torch.no_grad()
    def compute_targets(self, rewards, next_states, terminals) -> torch.Tensor:
        next_scores = self.actor_target(next_states)
        check_finite("target actor scores", next_scores)
        next_actions = self.target_action(next_scores)  # one action shared by every target critic
        q_estimates = []
        for i, critic_target in enumerate(self.critic_targets):
            q = critic_target(next_states, next_actions)
            check_finite(f"target critic {i + 1} estimates", q)  # min() could hide +inf in one critic
            q_estimates.append(q)
        q_next = torch.stack(q_estimates).min(dim=0).values
        return rewards + self.config.gamma * (1.0 - terminals) * q_next

    def update(self) -> Optional[dict]:
        """One critic update; every `policy_delay` completed critic updates, also one
        actor update and one soft update of all target networks."""
        if len(self.replay_buffer) < self.config.batch_size:
            return None
        states, actions, rewards, next_states, terminals = self.replay_buffer.sample(self.config.batch_size)
        targets = self.compute_targets(rewards, next_states, terminals)
        check_finite("critic targets", targets)
        critic_loss = sum(F.mse_loss(critic(states, actions), targets) for critic in self.critics)
        check_finite("critic loss", critic_loss)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()
        self.critic_updates += 1

        metrics = {"critic_loss": critic_loss.item(), "actor_loss": None,
                   "target_mean": targets.mean().item()}
        if self.critic_updates % self.config.policy_delay == 0:
            if self.actor_regularised:
                metrics["actor_loss"] = self.update_actor(states, metrics=metrics)
            else:
                metrics["actor_loss"] = self.update_actor(states)
            self.actor_updates += 1
            self.soft_update_targets()
            self.target_updates += 1
        return metrics

    def update_counts(self) -> dict:
        return {"critic": self.critic_updates, "actor": self.actor_updates, "target": self.target_updates}

    @property
    def actor_regularised(self) -> bool:
        return bool(self.config.turnover_lambda or self.config.concentration_lambda)

    def actor_penalty(self, weights, pending):
        """Weighted actor-only penalties. With concentration_lambda = 0 this is exactly the
        EXP-008 turnover term, with no extra operations and no extra metrics."""
        c = self.config
        penalty, terms = None, {}
        if c.turnover_lambda:
            penalty = c.turnover_lambda * target_turnover(weights, pending).mean()
        if c.concentration_lambda:
            concentration = c.concentration_lambda * portfolio_concentration(weights).mean()
            terms = dict(actor_turnover_penalty=0. if penalty is None else penalty.item(),
                         actor_concentration_penalty=concentration.item())
            penalty = concentration if penalty is None else penalty + concentration
        return penalty, terms

    def average_pairwise_tv(self,probs):
        M = probs.shape[0]
        pairwise_l1 = torch.cdist(probs, probs, p=1)
        pairwise_tv = 0.5 * pairwise_l1
        i, j = torch.triu_indices(M, M, offset=1, device=probs.device)

        return pairwise_tv[i, j].mean()

    def update_actor(self, states, *, metrics=None) -> float:
        self.critics.requires_grad_(False)  # actor loss must not update or accumulate critic gradients
        try:
            if self.actor_regularised:
                states = (states[0].detach(), *states[1:])
            scores = self.actor(states)
            check_finite("actor scores", scores)
            weights = self.policy(scores)
            action_diversity = self.div_term * self.average_pairwise_tv(weights)
            actor_loss = -self.critics[0](states, weights).mean() - action_diversity  # critic 1 only
            if self.actor_regularised:
                penalty, terms = self.actor_penalty(weights, states[0])
                if metrics is not None:
                    metrics.update(actor_q_loss=actor_loss.item(), actor_penalty=penalty.item(), **terms)
                actor_loss = actor_loss + penalty
            check_finite("actor loss", actor_loss)
            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            self.actor_optimizer.step()
        finally:
            self.critics.requires_grad_(True)
        return actor_loss.item()

    @torch.no_grad()
    def soft_update_targets(self) -> None:
        tau = self.config.tau
        for source, target in ((self.actor, self.actor_target), (self.critics, self.critic_targets)):
            for p, p_target in zip(source.parameters(), target.parameters()):
                p_target.lerp_(p, tau)  # target = (1 - tau) * target + tau * source
            for b, b_target in zip(source.buffers(), target.buffers()):
                b_target.copy_(b)


def build_agent(num_assets: int, num_features: int, config: AgentConfig = AgentConfig(),
                model_kwargs: Optional[dict] = None, state: str = "original") -> Agent:
    """Seed everything, then build the shared attention Actor/Critic with identical settings.
    Critics are initialised independently (consecutive draws from the seeded generator);
    the actor and critic 1 are identical across variants with the same seed.
    state="holdings" (EXP-005B, scripts/holdings.py) adds actual pre-decision holdings to
    the state of both networks; with the same seed its untrained networks compute exactly
    the same function as the original ones. Only that variant records `state` in
    `architecture`, so original-state metadata is unchanged and old checkpoints load."""
    from scripts.holdings import models
    actor_cls, critic_cls, buffer_cls = models(state)
    kwargs = dict(DDPG_NOTEBOOK_MODEL_KWARGS if model_kwargs is None else model_kwargs)
    seed_everything(config.seed)
    actor = actor_cls(F=num_features, num_stocks=num_assets, **kwargs)
    critics = [critic_cls(F=num_features, num_stocks=num_assets, **kwargs) for _ in range(config.num_critics)]
    agent = Agent(actor, critics, config, num_assets=num_assets, replay_buffer=buffer_cls())
    agent.architecture = dict(num_assets=num_assets, num_features=num_features, model_kwargs=kwargs)
    if state != "original":
        agent.architecture["state"] = state
    return agent


# -- environment interaction ---------------------------------------------------
@dataclass
class EpisodeResult:
    steps: int
    total_reward: float
    ended_by: str           # "data_end" | "max_steps"
    transitions_stored: int


def is_bankrupt(env) -> bool:
    """True if the broker's net liquidation value is <= 0 (tradingenv's own criterion)."""
    broker = getattr(env, "broker", None)
    return broker is not None and broker.net_liquidation_value(raise_if_broke=False) <= 0


def run_episode(env, agent: Agent, train: bool, max_steps: Optional[int] = None) -> EpisodeResult:
    """Run one episode. With train=True, store transitions and update after each step;
    with train=False, act deterministically and store nothing (use for validation/test).
    Raises UnexpectedBankruptcyError if the portfolio goes bankrupt."""
    obs = env.reset()
    if np.shape(obs)[-1] % agent.num_assets:
        raise ValueError(f"observation width {np.shape(obs)[-1]} is not a multiple of {agent.num_assets} assets")
    state = (initial_pending_action(agent.num_assets), np.asarray(obs, dtype=np.float32))
    steps, total, stored, ended_by = 0, 0.0, 0, "max_steps"
    while max_steps is None or steps < max_steps:
        action = agent.select_action(state, noise=train)
        try:
            next_obs, reward, done, _info = env.step(action)
        except EndOfEpisodeError as exc:  # tradingenv 0.1.3 signals bankruptcy this way
            raise UnexpectedBankruptcyError(
                f"env.step raised at step {steps + 1} after {stored} stored transitions: {exc}") from exc
        if is_bankrupt(env):
            raise UnexpectedBankruptcyError(
                f"net liquidation value <= 0 at step {steps + 1} after {stored} stored transitions")
        check_finite("reward", float(reward))  # in evaluation too, where nothing is stored
        next_state = (action, next_obs)
        if train:
            agent.store(state, action, reward, next_state, terminal=False)  # end of data is a truncation
            stored += 1
            agent.update()
        steps += 1
        total += float(reward)
        if done:
            ended_by = "data_end"
            break
        state = next_state
    return EpisodeResult(steps=steps, total_reward=total, ended_by=ended_by, transitions_stored=stored)

