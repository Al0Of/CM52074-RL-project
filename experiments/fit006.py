"""Fixed-replay policy evaluation only. Never steps an actor optimizer."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

from experiments.coverage006 import replay
from experiments.delay006 import backup, links
from experiments.paths006 import (LONG, OUT, broker, checkpoint, frozen, full_state,
                                  history, market, prefix)
from scripts.TD3 import AgentConfig, build_agent


@torch.no_grad()
def evaluate(actor, seed):
    env = broker(*market())
    _, trace = history("common", "D", seed, 5000)
    states, actions = [], []
    for i in LONG:
        p, x = prefix(env, trace, i)
        s = full_state(actor, p, x, env)
        states.append(actor.replay_buffer.state_to_tensor(s))
        actions.append([p, np.full(10, .1), np.eye(10)[p.argmax()],
                        .99*np.eye(10)[p.argmin()]+.001, actor.select_action(s, False)])
    return tuple(torch.cat(c) for c in zip(*states)), torch.tensor(np.array(actions)).float()


def predictions(agent, seed, arm, evaluation):
    states, actions = evaluation
    q = agent.critics[0].eval()
    result = []
    names = ["repeat", "equal", "concentrated", "replace", "actor"]
    for name, a in zip(names, actions.unbind(1)):
        a.requires_grad_()
        y = q(states, a)
        grad, = torch.autograd.grad(y.sum(), a)
        naive = q((*states[:2], states[0]), a)
        directions = (grad[:, None]*(actions-a[:, None])).sum(-1)
        for j, i in enumerate(LONG):
            result.append(dict(seed=seed, arm=arm, index=i, candidate=name,
                               prediction=y[j].item(), sensitivity=abs(y[j]-naive[j]).item(),
                               **dict(zip(names, directions[j].tolist()))))
    return result


def train(seed):
    torch.set_num_threads(1)
    rows, ck = replay(f"D-{seed}")
    actor = frozen(checkpoint("D", seed, 5000))
    evaluation = evaluate(actor, seed)
    p, x, h, a, r, pn, xn, hn, d = [v.float() for v in ck["replay"]]
    states = p, x.reshape(-1, 7, 10, 5), h
    nxt = pn, xn.reshape_as(states[1]), hn
    mask = torch.from_numpy(links(rows, d))
    assert torch.equal(a, pn) and mask.sum() == 4996
    for v, w in zip(states, nxt):
        assert torch.equal(v[1:][mask[:-1]], w[mask])
    with torch.no_grad():
        scores = torch.cat([actor.actor_target(tuple(v[j:j+256] for v in nxt))
                            for j in range(0, len(p), 256)])
    metrics, estimates = [], []
    for arm in ("one", "two", "corrected"):
        cfg = AgentConfig(**ck["config"])
        agent = build_agent(**ck["architecture"], config=cfg)
        agent.critic_targets.eval()
        rng = torch.Generator().manual_seed(6000+seed)
        middle = torch.Generator().manual_seed(8000+seed)
        agent.target_noise_generator.manual_seed(7000+seed)
        actor.target_noise_generator = middle
        for step in range(1, 2001):
            i = torch.randint(len(p), (cfg.batch_size,), generator=rng)
            pair = mask[i] & (arm != "one")
            j = i + pair.long()
            s = tuple(v[i] for v in states)
            with torch.no_grad():
                end = tuple(v[j] for v in nxt)
                logits = scores[j]
                if arm == "corrected":
                    u = actor.target_action(scores[i])
                    end = (torch.where(pair[:, None], u, end[0]), *end[1:])
                    logits = actor.actor_target(end)
                final = agent.target_action(logits)
                tail = torch.stack([q(end, final) for q in agent.critic_targets]).amin(0)
                y = backup(r[i], d[i], r[j], d[j], pair.float(), tail, cfg.gamma)
            q1, q2 = [q(s, a[i]) for q in agent.critics]
            loss = (q1-y).square().mean() + (q2-y).square().mean()
            assert torch.isfinite(loss)
            agent.critic_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            agent.critic_optimizer.step()
            if step % cfg.policy_delay == 0:
                # Only this agent's critic targets are used. Actor is external and fixed.
                agent.soft_update_targets()
            metrics.append(dict(seed=seed, arm=arm, step=step, mse=loss.item()/2,
                                magnitude=q1.detach().abs().max().item(),
                                twins=(q1-q2).detach().abs().mean().item()))
        estimates.extend(predictions(agent, seed, arm, evaluation))
        print(seed, arm, flush=True)
    pd.DataFrame(estimates).to_csv(OUT/f"predictions-{seed}.csv", index=False)
    df = pd.DataFrame(metrics)
    df["block"] = (df.step-1)//100+1
    df.groupby(["seed", "arm", "block"]).agg(
        mse=("mse", "mean"), peak_mse=("mse", "max"), max_q=("magnitude", "max"),
        twins=("twins", "mean")).to_csv(OUT/f"learning-{seed}.csv")


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(train, range(3)))
