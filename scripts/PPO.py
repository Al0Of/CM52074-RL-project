"""Proximal Policy Optimization with a Dirichlet simplex policy (EXP-010). Individual research code.

Follows Schulman et al. (2017, arXiv:1707.06347, Algorithm 1, eqs. 7, 9, 11-12): a stochastic
policy is run for a fixed number of interactions, advantages are estimated with truncated
generalized advantage estimation (Schulman et al. 2016), and the clipped surrogate is optimised
for several epochs of minibatch Adam on that rollout only, after which the rollout is discarded.

  r_t(theta) = pi_theta(a_t | s_t) / pi_old(a_t | s_t)            (a_t: the submitted target)
  delta_t    = r_t + gamma (1 - terminal_t) V(s'_t) - V(s_t)        (s'_t: the state after step t)
  A_t        = delta_t + gamma lambda (1 - end_t) A_{t+1},  A_T = 0  (end_t: episode ended at t)
  L_clip     = mean min(r_t A_t, clip(r_t, 1 - eps, 1 + eps) A_t)   (A_t normalised per minibatch)
  L_value    = mean (V(s_t) - (A_t + V_old(s_t)))^2                 (TD(lambda) value target)
  actor loss = -L_clip - c_entropy * mean H[pi(.|s_t)];  value loss = L_value

Choices specific to this project, not results of the cited papers:
* The policy is the EXP-009 Dirichlet actor (scripts.dirichlet): alpha = kappa * m(s), with the
  holdings-aware attention network producing m(s) and one learnable total concentration kappa.
  Log probabilities are exact Dirichlet densities of the submitted weights on the simplex.
* V(s) is a separate network: the holdings-aware attention critic with its action channel held
  at zero, so it is a function of the state only. Built right after the actor from the same
  seed, it starts from exactly the weights of SAC's first critic (the action column then has
  no effect and receives zero gradient).
* Episodes in this project end only when the data ends, which is a time limit, not a terminal
  state. Following Pardo et al. (2018), the value of the final next state is bootstrapped there
  and at the end of every rollout, but the advantage recursion never crosses an episode end.
  Genuine terminals (none occur here) would not bootstrap.
* Separate actor and value optimisers and gradient-norm limits, no value clipping, no learning
  rate annealing, no entropy bonus by default (c_entropy = 0).

Stored actions and old log probabilities are constants during optimisation: gradients reach the
policy only through the Dirichlet concentration evaluated at the stored weights.
"""
from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from scripts.dirichlet import DirichletActor, dirichlet_entropy, dirichlet_log_prob, reference_kappa, TINY
from scripts.TD3 import DDPG_NOTEBOOK_MODEL_KWARGS, check_finite, seed_everything

STREAMS = dict(interaction=1, update=2)   # generator seed offsets (x 1_000_003), as in scripts.SAC


@dataclass(frozen=True)
class PPOConfig:
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    rollout_length: int = 500
    epochs: int = 4
    minibatch_size: int = 50
    actor_lr: float = 3e-4
    value_lr: float = 1e-3
    max_grad_norm: float = 0.5
    entropy_coef: float = 0.0
    normalize_advantages: bool = True
    kappa_init: Optional[float] = None       # None: kappa_ref = 100 N - 1 (the EXP-009 SAC calibration)
    kappa_min: Optional[float] = None        # None: N
    kappa_max: float = 1e5
    mean_floor: float = 1e-3
    seed: int = 0
    device: str = "cpu"
    algorithm: str = "ppo-dirichlet"

    def __post_init__(self):
        for name in ("gamma", "gae_lambda", "clip_epsilon", "actor_lr", "value_lr", "max_grad_norm",
                     "entropy_coef", "kappa_max", "mean_floor"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if not 0 <= self.gamma <= 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError("need 0 <= gamma, gae_lambda <= 1")
        if not 0 < self.clip_epsilon < 1:
            raise ValueError("need 0 < clip_epsilon < 1")
        if min(self.actor_lr, self.value_lr, self.max_grad_norm) <= 0 or self.entropy_coef < 0:
            raise ValueError("learning rates and gradient limit must be positive, entropy_coef non-negative")
        if self.epochs < 1 or self.minibatch_size < 1 or self.rollout_length % self.minibatch_size:
            raise ValueError("need epochs >= 1 and a minibatch size that divides the rollout length")

    def resolved(self, num_assets: int) -> dict:
        return dict(kappa_init=reference_kappa(num_assets) if self.kappa_init is None else self.kappa_init,
                    kappa_min=float(num_assets) if self.kappa_min is None else self.kappa_min,
                    kappa_max=self.kappa_max, mean_floor=self.mean_floor)


class StateValue(nn.Module):
    """V(s): a (holdings-aware) attention critic evaluated with its action channel at zero."""

    def __init__(self, critic: nn.Module):
        super().__init__()
        self.critic = critic

    def forward(self, state):
        return self.critic(state, torch.zeros_like(state[0]))


@contextlib.contextmanager
def _eval_mode(*modules: nn.Module):
    was = [m.training for m in modules]
    for m in modules:
        m.eval()
    try:
        yield
    finally:
        for m, w in zip(modules, was):
            m.train(w)


def _frozen(x) -> np.ndarray:
    y = np.array(x, dtype=np.float32, copy=True)
    y.setflags(write=False)
    return y


def gae(rewards, values, next_values, ends, terminals, gamma, lam):
    """Truncated GAE over one rollout (numpy, float64). next_values[t] is V of the state after
    step t; it is ignored when terminals[t]. ends[t] stops the recursion (episode ended at t).
    Returns (advantages, value targets = advantages + values)."""
    rewards, values, next_values = (np.asarray(x, dtype=np.float64) for x in (rewards, values, next_values))
    ends, terminals = np.asarray(ends, dtype=bool), np.asarray(terminals, dtype=bool)
    if terminals.any() and not ends[terminals].all():
        raise ValueError("a terminal step must also end its episode")
    adv = np.zeros_like(rewards)
    running = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        delta = rewards[t] + gamma * (0.0 if terminals[t] else next_values[t]) - values[t]
        running = delta + (0.0 if ends[t] else gamma * lam * running)
        adv[t] = running
    return adv, adv + values


def clipped_surrogate(ratio, advantages, epsilon):
    """Per-sample min(r A, clip(r, 1 - eps, 1 + eps) A) (Schulman et al. 2017, eq. 7)."""
    return torch.min(ratio * advantages, ratio.clamp(1 - epsilon, 1 + epsilon) * advantages)


class RolloutBuffer:
    """On-policy storage for one rollout. Cleared after every update; never sampled with replacement."""

    def __init__(self, length: int):
        self.length = length
        self.clear()

    def clear(self):
        self.states, self.actions, self.log_probs, self.rewards = [], [], [], []
        self.next_states, self.ends, self.terminals = [], [], []

    def __len__(self):
        return len(self.actions)

    def full(self) -> bool:
        return len(self) >= self.length

    def add(self, state, action, log_prob, reward, next_state, end: bool, terminal: bool):
        if self.full():
            raise RuntimeError("rollout is full: update before collecting more data")
        if terminal and not end:
            raise ValueError("a terminal step must also end its episode")
        self.states.append(tuple(_frozen(x) for x in state))
        self.actions.append(_frozen(action))
        self.log_probs.append(float(log_prob))
        self.rewards.append(float(reward))
        self.next_states.append(tuple(_frozen(x) for x in next_state))
        self.ends.append(bool(end))
        self.terminals.append(bool(terminal))


class PPOAgent:
    def __init__(self, actor: DirichletActor, value: StateValue, config: PPOConfig, num_assets: int,
                 converter):
        self.config = config
        self.num_assets = num_assets
        self.device = torch.device(config.device)
        self.actor = actor.to(self.device)
        self.value = value.to(self.device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=config.actor_lr)
        self.value_optimizer = torch.optim.Adam(self.value.parameters(), lr=config.value_lr)
        # The shared replay buffer class is used only to convert states to tensors.
        self.converter = converter
        self.converter.device = self.device
        self.rollout = RolloutBuffer(config.rollout_length)
        self.generators = {k: torch.Generator(device=self.device).manual_seed(config.seed + v * 1_000_003)
                           for k, v in STREAMS.items()}
        self.policy_updates = self.gradient_steps = 0
        self.trace = None   # tests: set to [] to record the minibatches of the next update

    # -- acting -----------------------------------------------------------------
    def tensor(self, state):
        return self.converter.state_to_tensor(state)

    def batch(self, states):
        return self.converter.state_to_tensor(tuple(zip(*states)))

    @torch.no_grad()
    def distribution(self, state):
        with _eval_mode(self.actor):
            m, kappa, alpha = self.actor.parameters_of(self.tensor(state))
        return m.squeeze(0), kappa, alpha.squeeze(0)

    @torch.no_grad()
    def sample_action(self, state, generator: Optional[torch.Generator] = None):
        """One Dirichlet draw (interaction stream unless `generator`) and its exact log density.
        The returned float32 weights are exactly what is submitted and stored."""
        _, _, alpha = self.distribution(state)
        g = self.generators["interaction"] if generator is None else generator
        w = torch._sample_dirichlet(alpha.unsqueeze(0), generator=g).squeeze(0).clamp_min(TINY)
        w = (w / w.sum()).to(torch.float32)
        check_finite("action", w)
        log_prob = dirichlet_log_prob(w, alpha)
        check_finite("log probability", log_prob)
        return w.cpu().numpy(), float(log_prob)

    @torch.no_grad()
    def select_action(self, state, noise: bool, generator: Optional[torch.Generator] = None) -> np.ndarray:
        """noise=False: Dirichlet mean (deterministic evaluation). noise=True: one draw."""
        if noise:
            return self.sample_action(state, generator)[0]
        m, _, _ = self.distribution(state)
        check_finite("action", m)
        return m.cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def state_value(self, state) -> float:
        with _eval_mode(self.value):
            return float(self.value(self.tensor(state)))

    def record(self, state, action, log_prob, reward, next_state, end: bool, terminal: bool = False):
        check_finite("reward", float(reward))
        self.rollout.add(state, action, log_prob, reward, next_state, end, terminal)

    def ready(self) -> bool:
        return self.rollout.full()

    # -- learning ---------------------------------------------------------------
    @torch.no_grad()
    def advantages(self):
        """Values of all rollout states and of the states after each step, then GAE."""
        r = self.rollout
        with _eval_mode(self.value):
            values = self.value(self.batch(r.states)).double().cpu().numpy()
            next_values = np.empty_like(values)
            next_values[:-1] = values[1:]
            # After an episode end the next stored state is a reset state, so V(s'_t) must come from
            # the stored next state itself; likewise for the last step of the rollout.
            boundary = [t for t in range(len(r)) if r.ends[t] or t == len(r) - 1]
            if boundary:
                v = self.value(self.batch([r.next_states[t] for t in boundary])).double().cpu().numpy()
                next_values[boundary] = v
        adv, returns = gae(r.rewards, values, next_values, r.ends, r.terminals,
                           self.config.gamma, self.config.gae_lambda)
        return values, next_values, adv, returns

    def update(self) -> dict:
        """K epochs of minibatch optimisation on the current rollout, then discard it."""
        if not self.rollout.full():
            raise RuntimeError("update called before the rollout is complete")
        c = self.config
        r = self.rollout
        values, next_values, adv_np, ret_np = self.advantages()
        states = self.batch(r.states)
        actions = torch.tensor(np.stack(r.actions), dtype=torch.float32, device=self.device)
        old_logp = torch.tensor(r.log_probs, dtype=torch.float32, device=self.device)
        advantages = torch.tensor(adv_np, dtype=torch.float32, device=self.device)
        returns = torch.tensor(ret_np, dtype=torch.float32, device=self.device)
        n = len(r)
        stats = dict(ratio=[], kl=[], clip=[], policy_loss=[], value_loss=[], entropy=[], actor_grad=[],
                     value_grad=[], epoch_kl=[], epoch_clip=[])
        self.actor.train()
        self.value.train()
        with torch.no_grad():
            first_logp = dirichlet_log_prob(actions, self.actor(states))
        for epoch in range(c.epochs):
            order = torch.randperm(n, generator=self.generators["update"], device=self.device)
            ep_kl, ep_clip = [], []
            for start in range(0, n, c.minibatch_size):
                idx = order[start:start + c.minibatch_size]
                s = tuple(x[idx] for x in states)
                alpha = self.actor(s)
                logp = dirichlet_log_prob(actions[idx], alpha)
                log_ratio = logp - old_logp[idx]
                ratio = log_ratio.exp()
                a = advantages[idx]
                if c.normalize_advantages and len(idx) > 1:
                    a = (a - a.mean()) / (a.std() + 1e-8)
                surrogate = clipped_surrogate(ratio, a, c.clip_epsilon)
                if self.trace is not None:
                    self.trace.append(dict(epoch=epoch, index=idx.clone(), old_log_prob=old_logp[idx].clone(),
                                           actions=actions[idx].clone()))
                entropy = dirichlet_entropy(alpha).mean()
                policy_loss = -surrogate.mean()
                actor_loss = policy_loss - c.entropy_coef * entropy
                check_finite("actor loss", actor_loss)
                self.actor_optimizer.zero_grad(set_to_none=True)
                actor_loss.backward()
                actor_grad = nn.utils.clip_grad_norm_(self.actor.parameters(), c.max_grad_norm)
                check_finite("actor gradient norm", actor_grad)
                self.actor_optimizer.step()

                v = self.value(s)
                value_loss = (v - returns[idx]).pow(2).mean()
                check_finite("value loss", value_loss)
                self.value_optimizer.zero_grad(set_to_none=True)
                value_loss.backward()
                value_grad = nn.utils.clip_grad_norm_(self.value.parameters(), c.max_grad_norm)
                check_finite("value gradient norm", value_grad)
                self.value_optimizer.step()
                self.gradient_steps += 1

                with torch.no_grad():
                    kl = ((ratio - 1) - log_ratio).mean().item()          # k3 estimator, >= 0
                    clipped = ((ratio - 1).abs() > c.clip_epsilon).float().mean().item()
                stats["ratio"].append(ratio.detach())
                stats["kl"].append(kl)
                stats["clip"].append(clipped)
                stats["policy_loss"].append(policy_loss.item())
                stats["value_loss"].append(value_loss.item())
                stats["entropy"].append(entropy.item())
                stats["actor_grad"].append(float(actor_grad))
                stats["value_grad"].append(float(value_grad))
                ep_kl.append(kl)
                ep_clip.append(clipped)
            stats["epoch_kl"].append(float(np.mean(ep_kl)))
            stats["epoch_clip"].append(float(np.mean(ep_clip)))
        with torch.no_grad():
            self.actor.eval()
            self.value.eval()
            alpha = self.actor(states)
            new_logp = dirichlet_log_prob(actions, alpha)
            log_ratio = new_logp - old_logp
            final_ratio = log_ratio.exp()
            v_after = self.value(states).double().cpu().numpy()
            m = alpha / alpha.sum(-1, keepdim=True)
        self.policy_updates += 1
        ratios = torch.cat(stats["ratio"]).cpu().numpy()
        var_ret = float(np.var(ret_np))
        q = np.quantile(adv_np, [.05, .5, .95])
        fr = final_ratio.cpu().numpy()
        metrics = dict(
            update=self.policy_updates, gradient_steps=self.gradient_steps,
            initial_ratio_max_error=float((first_logp - old_logp).exp().sub(1).abs().max()),
            ratio_mean=float(ratios.mean()), ratio_std=float(ratios.std()), ratio_min=float(ratios.min()),
            ratio_max=float(ratios.max()), approx_kl=float(np.mean(stats["kl"])),
            approx_kl_first_epoch=stats["epoch_kl"][0], approx_kl_last_epoch=stats["epoch_kl"][-1],
            clip_fraction=float(np.mean(stats["clip"])), clip_fraction_first_epoch=stats["epoch_clip"][0],
            clip_fraction_last_epoch=stats["epoch_clip"][-1],
            final_kl=float(((final_ratio - 1) - log_ratio).mean()),
            final_clip_fraction=float((np.abs(fr - 1) > c.clip_epsilon).mean()),
            final_ratio_p05=float(np.quantile(fr, .05)), final_ratio_p95=float(np.quantile(fr, .95)),
            policy_loss=float(np.mean(stats["policy_loss"])), value_loss=float(np.mean(stats["value_loss"])),
            entropy=float(np.mean(stats["entropy"])), kappa=float(self.actor.kappa().detach()),
            actor_grad_norm=float(np.mean(stats["actor_grad"])), value_grad_norm=float(np.mean(stats["value_grad"])),
            actor_grad_clipped=float(np.mean(np.asarray(stats["actor_grad"]) > c.max_grad_norm)),
            value_grad_clipped=float(np.mean(np.asarray(stats["value_grad"]) > c.max_grad_norm)),
            advantage_mean=float(adv_np.mean()), advantage_std=float(adv_np.std()),
            advantage_p05=float(q[0]), advantage_p50=float(q[1]), advantage_p95=float(q[2]),
            value_mean=float(values.mean()), return_mean=float(ret_np.mean()), return_std=float(np.sqrt(var_ret)),
            explained_variance=float(1 - np.var(ret_np - values) / var_ret) if var_ret > 0 else float("nan"),
            explained_variance_after=float(1 - np.var(ret_np - v_after) / var_ret) if var_ret > 0 else float("nan"),
            value_error_before=float(np.mean((values - ret_np) ** 2)),
            value_error_after=float(np.mean((v_after - ret_np) ** 2)),
            mean_max=float(m.max(-1).values.mean()), rollout_reward=float(np.mean(r.rewards)),
            episode_ends=int(sum(r.ends)))
        out = dict(metrics=metrics, advantages=adv_np, returns=ret_np, values=values)
        self.rollout.clear()
        return out

    def update_counts(self) -> dict:
        return {"policy": self.policy_updates, "gradient": self.gradient_steps}

    # -- persistence ------------------------------------------------------------
    def state_dict(self, full: bool = False) -> dict:
        out = dict(actor=self.actor.state_dict(), value=self.value.state_dict(), updates=self.update_counts())
        if full:
            out.update(actor_optimizer=self.actor_optimizer.state_dict(),
                       value_optimizer=self.value_optimizer.state_dict(),
                       generators={k: g.get_state() for k, g in self.generators.items()})
        return out

    def load_state_dict(self, state: dict) -> None:
        self.actor.load_state_dict(state["actor"])
        self.value.load_state_dict(state["value"])
        self.policy_updates = state["updates"]["policy"]
        self.gradient_steps = state["updates"]["gradient"]
        if "generators" in state:
            self.actor_optimizer.load_state_dict(state["actor_optimizer"])
            self.value_optimizer.load_state_dict(state["value_optimizer"])
            for k, g in self.generators.items():
                g.set_state(state["generators"][k])


def build_ppo_agent(num_assets: int, num_features: int, config: PPOConfig = PPOConfig(),
                    model_kwargs: Optional[dict] = None, state: str = "holdings") -> PPOAgent:
    """Seed, build the base actor (the same draws as the TD3 and SAC actors for this seed), then
    the value network (the same draws as SAC's first critic). The Dirichlet wrapper draws nothing."""
    from scripts.holdings import models
    actor_cls, critic_cls, buffer_cls = models(state)
    kwargs = dict(DDPG_NOTEBOOK_MODEL_KWARGS if model_kwargs is None else model_kwargs)
    seed_everything(config.seed)
    base = actor_cls(F=num_features, num_stocks=num_assets, **kwargs)
    value = StateValue(critic_cls(F=num_features, num_stocks=num_assets, **kwargs))
    r = config.resolved(num_assets)
    actor = DirichletActor(base, num_assets, **r)
    agent = PPOAgent(actor, value, config, num_assets, buffer_cls())
    agent.architecture = dict(num_assets=num_assets, num_features=num_features, model_kwargs=kwargs,
                              state=state, policy="dirichlet", value="critic-zero-action", **r)
    return agent
