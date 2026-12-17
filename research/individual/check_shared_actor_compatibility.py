#!/usr/bin/env python
"""Compatibility check: shared attention actor + shared action transformation.

Small synthetic follow-up to EXP-001 (not a new investigation). Reuses the
EXP-001 transforms and helpers and checks, for scripts/ModelsAttention.Actor
configured as in DDPG/DDPG.ipynb (F=5, num_attention_layers=2, defaults):

  1. batch independence of the raw actor scores (and critic values);
  2. batch dependence of the shared Enviroment.get_action (global std, "A");
  3. batch independence of unscaled softmax ("C");
  4. what the actor outputs when action_change == 0 (scores == prev_action);
  5. whether A or C maps those scores back to the previous portfolio.

Enviroment.get_action is extracted from scripts/Enviroment.py with `ast`
because importing that module requires yfinance and tradingenv, which are
not installed here; it is called with max_long=1, max_short=0 as in
DDPG.ipynb. CPU only, deterministic inputs, no data download.

Run from the repository root:
    python research/individual/check_shared_actor_compatibility.py
Exit status 1 if the attention network's raw scores are not batch-independent
or the shared ReplayBuffer/models do not compose into a finite twin-critic target.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "exp001", REPO_ROOT / "research" / "individual" / "investigation_01_score_transformation.py")
exp001 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exp001)  # hides GPUs (CPU-only) before torch initialises

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, str(REPO_ROOT))
from scripts.ModelsAttention import Actor, Critic  # noqa: E402

O, FEAT, W, BATCH = 10, 5, 7, 64
TOL = exp001.WEIGHT_ATOL[torch.float32]


def load_shared_get_action(max_long=1, max_short=0):
    src = (REPO_ROOT / "scripts" / "Enviroment.py").read_text(encoding="utf-8")
    cls = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == "Enviroment")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "get_action")
    ns = {"torch": torch, "F": F}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "scripts/Enviroment.py:get_action", "exec"), ns)
    market = SimpleNamespace(max_long=max_long, max_short=max_short)
    return lambda scores, **kw: ns["get_action"](market, scores, **kw)


def per_state(fn, scores):
    """Apply fn one state at a time, as select_action does (scores.squeeze(0) -> [O])."""
    return torch.stack([fn(s) for s in scores])


def main():
    torch.set_default_device("cpu")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    shared_a = load_shared_get_action()
    transforms = {"A shared get_action": shared_a, "C unscaled softmax": exp001.transform_c_unscaled}
    failures = []

    exp001.section("0. Shared get_action vs EXP-001 transform A")
    rows = []
    for label, x in {"s1": exp001.S1, "batch": [exp001.S1, exp001.S2], "+inf": [float("inf"), 0.0, 0.0]}.items():
        c = exp001.compare_outputs(shared_a(torch.tensor(x)), exp001.transform_a_global(torch.tensor(x)))
        rows.append([label, str(c["nan"] and c["inf"] and c["finite"]), str(c["bitwise"])])
    exp001.print_table(["input", "same NaN/inf/finite values", "bitwise (incl. sign of zero)"], rows)

    torch.manual_seed(0)
    actor = Actor(F=FEAT, num_stocks=O, num_attention_layers=2).eval()
    critic = Critic(F=FEAT, num_stocks=O, num_attention_layers=2).eval()
    gen = torch.Generator().manual_seed(1)
    obs = torch.randn(BATCH, W, O, FEAT, generator=gen)
    prev = torch.distributions.Dirichlet(torch.ones(O)).sample((BATCH,))  # global RNG, seeded above
    act = F.softmax(torch.randn(BATCH, O, generator=gen), dim=-1)

    exp001.section("1-3. Batch independence (Actor/Critic as configured in DDPG.ipynb, seed 0)")
    rows = []
    with torch.no_grad():
        single_scores = torch.stack([actor((prev[i:i + 1], obs[i:i + 1])).squeeze(0) for i in range(BATCH)])
        single_q = torch.stack([critic((prev[i:i + 1], obs[i:i + 1]), act[i:i + 1]).squeeze(0) for i in range(BATCH)])
        for bsz in (2, 8, 64):
            scores = actor((prev[:bsz], obs[:bsz]))
            q = critic((prev[:bsz], obs[:bsz]), act[:bsz])
            d_scores, d_q = exp001.max_abs(scores, single_scores[:bsz]), exp001.max_abs(q, single_q[:bsz])
            row = [str(bsz), exp001.fe(d_scores), exp001.fe(d_q)]
            for fn in transforms.values():
                row.append(exp001.fe(exp001.max_abs(fn(scores), per_state(fn, scores))))
            rows.append(row)
            if d_scores > TOL:
                failures.append(f"raw actor scores differ by {d_scores:.3e} at batch {bsz}")
    exp001.print_table(["batch", "raw scores", "critic Q"] + [f"w: {n}" for n in transforms], rows)
    print(f"Tolerance {TOL:g} (float32). Weight columns: batched transform vs one state at a time.\n")

    exp001.section("4-5. Zero residual change: final actor layer zeroed, so action_change == 0")
    with torch.no_grad():
        actor.actor[-1].weight.zero_()
        actor.actor[-1].bias.zero_()
        scores = actor((prev, obs))
    print(f"max |scores - prev_action| = {exp001.max_abs(scores, prev):.3e} (scores are the previous weights)\n")
    probes = {
        "uniform 1/O": torch.full((O,), 1.0 / O),
        "concentrated [.5,.3,.2,0..]": torch.tensor([0.5, 0.3, 0.2] + [0.0] * (O - 3)),
        "one-hot": torch.tensor([1.0] + [0.0] * (O - 1)),
        "Dirichlet sample (state 0)": prev[0],
    }
    rows = []
    for label, p in probes.items():
        row = [label]
        for fn in transforms.values():
            w = fn(p)
            row.append(f"{exp001.max_abs(w, p):.3f} (max w {w.max().item():.3f})")
        ref = F.softmax(torch.log(p), dim=-1)  # reference identity only, not a candidate
        row.append(exp001.fe(exp001.max_abs(ref, p)))
        rows.append(row)
    batch_rows = [["batch of 64 Dirichlet states"]]
    for fn in transforms.values():
        batch_rows[0].append(f"{exp001.max_abs(fn(scores), prev):.3f} (batched), "
                             f"{exp001.max_abs(per_state(fn, scores), prev):.3f} (per state)")
    batch_rows[0].append(exp001.fe(exp001.max_abs(F.softmax(torch.log(prev), dim=-1), prev)))
    exp001.print_table(["previous portfolio p", *[f"max |w - p|: {n}" for n in transforms], "softmax(log p) ref"],
                       rows + batch_rows)
    print("A previous portfolio is preserved only if max |w - p| ~ 0. softmax(log p) = p is shown as a")
    print("mathematical reference for a log-space residual; it is not one of the approved candidates.\n")

    exp001.section("6. Interface check for a configurable agent (shared ReplayBuffer + models)")
    import random
    import numpy as np
    from scripts.ReplayBuffer import ReplayBuffer
    random.seed(0)
    rng = np.random.default_rng(0)
    buf = ReplayBuffer()
    for _ in range(BATCH):  # env-shaped transitions: prev_action (O,), obs (W, O*F)
        a_prev, a = rng.dirichlet(np.ones(O)).astype(np.float32), rng.dirichlet(np.ones(O)).astype(np.float32)
        o, o_next = (rng.standard_normal((W, O * FEAT)).astype(np.float32) for _ in range(2))
        buf.add(((a_prev, o), a, float(rng.normal()), (a, o_next), False))
    states, actions, rewards, next_states, dones = buf.sample(BATCH)
    fresh_actor = Actor(F=FEAT, num_stocks=O, num_attention_layers=2)
    q1, q2 = (Critic(F=FEAT, num_stocks=O, num_attention_layers=2) for _ in range(2))
    with torch.no_grad():
        next_w = shared_a(fresh_actor(next_states))
        target = rewards + 0.99 * (1 - dones) * torch.min(q1(next_states, next_w), q2(next_states, next_w))
    single = buf.state_to_tensor((a_prev, o))
    checks = {
        "sampled shapes prev/obs/a/r/done": f"{tuple(states[0].shape)} {tuple(states[1].shape)} "
                                            f"{tuple(actions.shape)} {tuple(rewards.shape)} {tuple(dones.shape)}",
        "obs (W, O*F) -> (W, O, F) keeps asset-major order": str(torch.equal(
            single[1][0, :, 1, :], torch.tensor(o).reshape(W, O, FEAT)[:, 1, :])),
        "twin-critic target shape, finite": f"{tuple(target.shape)}, {bool(torch.isfinite(target).all())}",
        "buffer device": str(buf.device),
    }
    exp001.print_table(["check", "result"], [[k, v] for k, v in checks.items()])
    if target.shape != (BATCH,) or not torch.isfinite(target).all():
        failures.append("twin-critic target has wrong shape or non-finite values")

    exp001.section("RESULT")
    print("PASS: raw scores batch-independent; shared interfaces compose" if not failures
          else "FAIL: " + "; ".join(failures))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
