"""Configurable deterministic actor-critic agent (Area 3: corrected DDPG -> TD3).

Current, validated scope: corrected single-critic DDPG. The structure keeps
twin critics, delayed policy updates and target-policy smoothing as
independent switches in `AgentConfig`; until each is implemented and
validated, enabling it raises `NotImplementedError`.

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
  * Non-finite actor scores, rewards, critic targets or losses raise
    NonFiniteValueError.
  * `Agent.store` keeps read-only copies, so later changes to the caller's
    arrays cannot alter stored experience.

The shared attention models and replay buffer are reused unchanged. Run with
the repository root on sys.path (the Colab notebooks `%cd` into it).
"""

from __future__ import annotations

import contextlib
import copy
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


@dataclass(frozen=True)
class AgentConfig:
    gamma: float = 0.99
    tau: float = 0.005
    actor_lr: float = 1e-4
    critic_lr: float = 1e-3
    batch_size: int = 64
    inverse_temperature: float = 1.0   # weights = softmax(inverse_temperature * scores)
    exploration_std: float = 0.1       # std of Gaussian noise added to scores when noise=True
    num_critics: int = 1               # 2 = clipped double-Q (TD3): not yet enabled
    policy_delay: int = 1              # TD3 delayed actor/target updates: not yet enabled
    target_noise_std: float = 0.0      # TD3 target-policy smoothing: not yet enabled
    seed: int = 0
    device: str = "cpu"

    def __post_init__(self):
        if self.num_critics != 1:
            raise NotImplementedError("twin critics are not enabled yet (num_critics must be 1)")
        if self.policy_delay != 1:
            raise NotImplementedError("delayed policy updates are not enabled yet (policy_delay must be 1)")
        if self.target_noise_std != 0.0:
            raise NotImplementedError("target-policy smoothing is not enabled yet (target_noise_std must be 0)")
        if not 0.0 <= self.gamma <= 1.0 or not 0.0 < self.tau <= 1.0:
            raise ValueError("gamma must be in [0, 1] and tau in (0, 1]")
        if self.inverse_temperature <= 0 or self.exploration_std < 0 or self.batch_size < 1:
            raise ValueError("inverse_temperature must be > 0, exploration_std >= 0, batch_size >= 1")


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (the shared ReplayBuffer samples with `random`)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def scores_to_weights(scores: torch.Tensor, inverse_temperature: float = 1.0) -> torch.Tensor:
    """Long-only, fully invested weights: softmax over assets, independently per state."""
    return F.softmax(inverse_temperature * scores, dim=-1)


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
    """Deterministic actor with one or more critics (only one enabled for now)."""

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
        self.noise_generator = torch.Generator(device=self.device).manual_seed(config.seed)
        self.exploration_std = config.exploration_std
        self.num_updates = 0

    # -- policy --------------------------------------------------------------
    def policy(self, scores: torch.Tensor) -> torch.Tensor:
        return scores_to_weights(scores, self.config.inverse_temperature)

    @torch.no_grad()
    def select_action(self, state, noise: bool) -> np.ndarray:
        """state = (pending action (O,), observation (W, O*F)). Deterministic if noise=False."""
        tensor_state = self.replay_buffer.state_to_tensor(state)
        with _eval_mode(self.actor):
            scores = self.actor(tensor_state).squeeze(0)
        check_finite("actor scores", scores)
        if noise and self.exploration_std > 0:
            scores = scores + self.exploration_std * torch.randn(
                scores.shape, generator=self.noise_generator, device=self.device)
        return self.policy(scores).cpu().numpy()

    def set_exploration_std(self, std: float) -> None:
        if std < 0:
            raise ValueError("exploration std must be >= 0")
        self.exploration_std = std

    # -- experience -----------------------------------------------------------
    def store(self, state, action, reward: float, next_state, terminal: bool) -> None:
        """terminal=True only for genuine terminal states. Truncation (end of data,
        step limits) must be stored with terminal=False and a valid next_state.
        Stores read-only copies of every array."""
        reward = float(reward)
        check_finite("reward", reward)
        self.replay_buffer.add(((_frozen_copy(state[0]), _frozen_copy(state[1])), _frozen_copy(action), reward,
                                (_frozen_copy(next_state[0]), _frozen_copy(next_state[1])), float(terminal)))

    # -- learning -------------------------------------------------------------
    @torch.no_grad()
    def compute_targets(self, rewards, next_states, terminals) -> torch.Tensor:
        next_actions = self.policy(self.actor_target(next_states))
        q_next = torch.stack([c(next_states, next_actions) for c in self.critic_targets]).min(dim=0).values
        return rewards + self.config.gamma * (1.0 - terminals) * q_next

    def update(self) -> Optional[dict]:
        """One critic update, then (every policy_delay updates) actor and target updates."""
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
        self.num_updates += 1

        metrics = {"critic_loss": critic_loss.item(), "actor_loss": None,
                   "target_mean": targets.mean().item()}
        if self.num_updates % self.config.policy_delay == 0:
            metrics["actor_loss"] = self.update_actor(states)
            self.soft_update_targets()
        return metrics

    def update_actor(self, states) -> float:
        self.critics.requires_grad_(False)  # actor loss must not update or accumulate critic gradients
        try:
            scores = self.actor(states)
            check_finite("actor scores", scores)
            actor_loss = -self.critics[0](states, self.policy(scores)).mean()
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
                model_kwargs: Optional[dict] = None) -> Agent:
    """Seed everything, then build the shared attention Actor/Critic with identical settings."""
    kwargs = dict(DDPG_NOTEBOOK_MODEL_KWARGS if model_kwargs is None else model_kwargs)
    seed_everything(config.seed)
    actor = Actor(F=num_features, num_stocks=num_assets, **kwargs)
    critics = [Critic(F=num_features, num_stocks=num_assets, **kwargs) for _ in range(config.num_critics)]
    return Agent(actor, critics, config, num_assets=num_assets)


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
