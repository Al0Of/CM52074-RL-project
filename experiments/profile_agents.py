"""Warmed CPU microbenchmark. Report persistent tensor and replay payload bytes."""
from time import perf_counter

import torch

from experiments.synthetic import Market
from scripts.TD3 import build_agent, initial_pending_action


def profile(factory, steps=100):
    agent = build_agent(3, 5, factory(batch_size=16))
    env = Market(length=steps + 20)
    state = initial_pending_action(3), env.reset()
    interaction = learning = 0.
    for i in range(steps + 20):
        start = perf_counter()
        action = agent.select_action(state, noise=True)
        obs, reward, _, _ = env.step(action)
        nxt = action, obs
        agent.store(state, action, reward, nxt, False)
        state = nxt
        mid = perf_counter()
        agent.update()
        end = perf_counter()
        if i >= 20:
            interaction += mid - start
            learning += end - mid

    tensors = []
    for model in (agent.actor, agent.actor_target, agent.critics, agent.critic_targets):
        tensors.extend(model.state_dict().values())
        tensors.extend(p.grad for p in model.parameters() if p.grad is not None)
    for optimizer in (agent.actor_optimizer, agent.critic_optimizer):
        for state in optimizer.state.values():
            tensors.extend(v for v in state.values() if torch.is_tensor(v))
    size = sum(t.numel() * t.element_size() for t in tensors)
    size += sum(a.nbytes + 16 + sum(x.nbytes for x in (*s, *nxt))
                for s, a, _, nxt, _ in agent.replay_buffer.buffer)
    return dict(interaction_ms=interaction * 1000 / steps, update_ms=learning * 1000 / steps,
                steps_per_second=steps / (interaction + learning), persistent_bytes=size)
