"""Observe existing forwards without extra model calls or noise draws."""
from contextlib import contextmanager


def norm(module):
    return sum(p.grad.detach().norm().item() ** 2 for p in module.parameters()
               if p.grad is not None) ** 0.5


def score_gaps(scores, inverse_temperature):
    """Effective logit gaps along the asset axis, one result per state."""
    ranked = (scores * inverse_temperature).sort(dim=-1, descending=True).values

    def gap(index):
        values = ranked[..., 0] - ranked[..., index]
        return values.item() if values.numel() == 1 else values.tolist()

    return dict(score_gap=gap(-1), top_two_gap=gap(1) if ranked.shape[-1] > 1 else None)


@contextmanager
def observe(agent, enabled, *, capture_weights=False):
    row = {}
    if not enabled:
        yield row
        return
    outputs = {}

    def capture(name):
        def hook(module, inputs, output):
            if name not in outputs:
                outputs[name] = output.detach()
                if name == "target_q":
                    outputs["smoothed"] = inputs[1].detach()
        return hook

    modules = dict(scores=agent.actor, target=agent.actor_target, target_q=agent.critic_targets[0])
    modules.update({f"q{i}": c for i, c in enumerate(agent.critics)})
    handles = [module.register_forward_hook(capture(k)) for k, module in modules.items()]
    before = agent.actor_updates
    try:
        yield row
    finally:
        for handle in handles:
            handle.remove()
    scores = outputs["scores"]
    weights = agent.policy(scores)
    if capture_weights:
        row["clean_weights"] = weights.squeeze(0).cpu().numpy()
    row.update(score_gaps(scores, agent.config.inverse_temperature),
               saturated=bool(weights.max() >= 0.99))
    if "target" in outputs:
        delta = outputs["smoothed"] - agent.policy(outputs["target"])
        row.update(smoothing_l1=delta.abs().sum(-1).mean().item(),
                   critic_grad=norm(agent.critics), q1_mean=outputs["q0"].mean().item())
        if "q1" in outputs:
            row.update(q2_mean=outputs["q1"].mean().item(),
                       disagreement=(outputs["q0"] - outputs["q1"]).abs().mean().item())
        if agent.actor_updates != before:
            row["actor_grad"] = norm(agent.actor)
