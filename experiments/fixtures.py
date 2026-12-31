"""TEST ONLY. Fake 'trained' policies in Study 1's folder format, for testing Study 2 without any training.

The actors are randomly initialised and then randomly perturbed so that they disagree. They learned nothing. Their
metadata is marked surrogate, and a real study refuses them."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.generalisation_robustness import agents, episode, evaluation, metrics
from experiments.generalisation_robustness import protocol as protocol1
from experiments.generalisation_robustness.data import (EVALUATION_CODE, TRAINING_CODE, make_data, provenance, sha256,
                                                        source_hash)


def perturb(agent, seed, scale):
    g = torch.Generator().manual_seed(1000 + seed)
    with torch.no_grad():
        for p in agent.actor.parameters():
            p.add_(scale * p.std(unbiased=False).clamp_min(.02) * torch.randn(p.shape, generator=g))


def study1_folder(folder, snapshot, modes=("permuted",), scale=1.5) -> Path:
    folder, protocol = Path(folder), protocol1.rehearsal()
    folder.mkdir(parents=True, exist_ok=True)
    protocol1.save(folder, protocol)
    data = source = None
    for k, (algorithm, mode, seed) in enumerate(c for c in protocol1.matrix() if c[1] in modes):
        cfg = protocol1.config(protocol, algorithm, mode, seed)
        if data is None:
            data = make_data(cfg, snapshot)
        source = provenance(cfg, snapshot)
        run = folder / "runs" / cfg.run_id
        (run / "policies").mkdir(parents=True)
        agent = agents.build(cfg, len(data.features))
        perturb(agent, k, scale)
        policy = run / "policies" / "epoch_001.pt"
        agents.save_policy(policy, agent, cfg, 1)
        out = run / "evaluation" / "epoch_001"
        out.mkdir(parents=True)
        rows, weights = [], []
        for split in ("train", "validation"):
            ep = episode.evaluate(data.eval_env(split), agent)
            rows.append(dict(policy="agent", split=split, **metrics.summarise(ep)))
            w = ep.executed.add_prefix("executed_").join(ep.proposed.add_prefix("proposed_"))
            weights.append(w.assign(policy="agent", split=split))
        pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
        pd.concat(weights).to_csv(out / "weights.csv", index=False)
        save = lambda path, obj: path.write_text(json.dumps(obj, indent=2, default=str))
        save(run / "run.json", dict(
            run_id=cfg.run_id, config=cfg.to_dict(), data=source, SURROGATE_DATA=True, final_test_accessed=False,
            training_code_sha256=source_hash(TRAINING_CODE), sessions=[], FIXTURE="untrained test-only policy"))
        save(run / "complete.json", dict(epochs=1, interactions=0, final_policy_sha256=sha256(policy)))
        save(out / "settings.json", dict(
            policy_sha256=sha256(policy), spreads=list(evaluation.SPREADS), fee=cfg.fee, frequencies=evaluation.FREQUENCIES,
            action="greedy", evaluation_code_sha256=source_hash(EVALUATION_CODE), final_test_accessed=False,
            validation_last=str(data.Y_val.index.max().date())))
    return folder
