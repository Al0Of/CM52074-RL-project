"""EXP-009 critic action discrimination on the generated levels (SAC; TD3 level runs saved
actors only). States come from the reference policy on the first three evaluation paths of
each level, so every critic is queried on the same states. In established opportunities
(two or more closes into the regime) the queried actions are: all weight on the opportunity
asset, equal weights, and all weight on each other asset. Under the one-step queue the
submitted action is executed at the next close, which stays inside the opportunity for most
of its expected length. Reported: P(Q1(opportunity) > Q1(equal)), P(Q1(opportunity) >
max Q1(other single asset)) and the mean soft Q gaps. These are rankings of soft values, not
financial returns.

  python -m experiments.critic009
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from experiments import levels009 as lv

OUT = lv.OUT


def states(level):
    rows = []
    act = lv.reference(level)
    for j in range(3):
        env = lv.make_broker(level, lv.generate(level, level.eval_base + j, lv.EVAL_LENGTH, "signal"))
        s, done, since, prev = env.reset(), False, 0, -1
        regime = level_regimes = env.path["regime"]
        while not done:
            z = int(regime[env.t + lv.W - 1])          # regime visible at the latest close
            since = since + 1 if z == prev else 0
            prev = z
            if z > 0 and since >= 2:
                rows.append((s, z - 1))
            s, _, done, _ = env.step(act(s, j))
    return rows


@torch.no_grad()
def discrimination(folder, level_states):
    agent = lv.make_agent("sac", 0)
    agent.load_state_dict(torch.load(folder / "networks.pt", weights_only=True))
    eye = torch.eye(lv.N)
    good_eq, good_other, gap_eq, gap_other = [], [], [], []
    for s, k in level_states:
        x = agent.replay_buffer.state_to_tensor(s)
        actions = torch.cat([eye, torch.full((1, lv.N), 1 / lv.N)])
        q = agent.critics[0](tuple(v.expand(len(actions), *v.shape[1:]) for v in x), actions)
        other = torch.cat([q[:k], q[k + 1:lv.N]]).max()
        good_eq.append(bool(q[k] > q[lv.N]))
        good_other.append(bool(q[k] > other))
        gap_eq.append(float(q[k] - q[lv.N]))
        gap_other.append(float(q[k] - other))
    return dict(states=len(level_states), beats_equal=np.mean(good_eq), beats_other=np.mean(good_other),
                gap_equal=np.mean(gap_eq), gap_other=np.mean(gap_other))


def main():
    torch.set_num_threads(1)
    rows = []
    for k, level in lv.LEVELS.items():
        ls = states(level)
        for folder in sorted(lv.ROOT.glob(f"sac-{level.name}-signal-*")):
            if (folder / "networks.pt").exists() and (folder / "completed.json").exists():
                _, _, _, seed, budget = folder.name.split("-")
                rows.append(dict(level=k, seed=int(seed), budget=int(budget), **discrimination(folder, ls)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "levels_critic.csv", index=False)
    print(df.groupby(["level", "budget"])[["states", "beats_equal", "beats_other", "gap_equal", "gap_other"]]
          .mean().round(3).to_string())


if __name__ == "__main__":
    main()
