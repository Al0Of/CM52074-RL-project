"""The study protocol: every setting with its status and origin, in one editable JSON file per study.

  confirmed   stated by the person named in `source`
  assumed     both team notebooks agree on it, or it is our own documented choice; allowed, always reported
  UNRESOLVED  value unknown; runs that need it are refused until `confirm` records who settled it
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from experiments.generalisation_robustness.config import ALGORITHMS, RunConfig

UNRESOLVED = "UNRESOLVED"
STUDY_MODES, SEEDS = ("real", "permuted"), (0, 1, 2)
REFERENCE = ("DDPG", "permuted", 0)
CHRIS = "Chris, message of 28 Dec 2026"
BOTH = "the same in mainPipeline.ipynb and Main.ipynb"


def _s(value, status, source):
    return dict(value=value, status=status, source=source)


def default() -> dict:
    return dict(
        rehearsal=False,
        settings=dict(
            epochs=_s(48, "confirmed", CHRIS), batch_size=_s(64, "confirmed", CHRIS), annealing=_s(.9, "confirmed", CHRIS),
            channels=_s(16, "confirmed", CHRIS), embedding_dim=_s(32, "confirmed", CHRIS), hidden_dim=_s(32, "confirmed", CHRIS),
            num_heads=_s(4, "confirmed", CHRIS), num_attention_layers=_s(0, "confirmed", CHRIS),
            gamma=_s(None, UNRESOLVED, "DDPG and TD3. mainPipeline.ipynb passes 0.95, Main.ipynb passes 0.99 (and defines an unused 0.9)"),
            sac_gamma=_s(None, UNRESOLVED, "SAC. The notebooks leave it at 0.99. Matching it to gamma needs team agreement"),
            actor_lr=_s(1e-4, "assumed", BOTH), critic_lr=_s(1e-3, "assumed", BOTH),
            exploration_eps=_s(1.0, "assumed", BOTH), min_eps=_s(.01, "assumed", BOTH),
            div_term=_s(.1, "assumed", "default in TD3.py; set explicitly in Main.ipynb"),
            window_size=_s(28, "assumed", BOTH), spread=_s(.01, "assumed", BOTH), fee=_s(.0002, "assumed", BOTH),
            universe=_s(list(RunConfig().universe), "assumed", "frozen list matching the synthetic data; team agreement still needed"),
            device=_s("cpu", "assumed", "our choice, for repeatable runs; Chris's device is unknown"),
        ),
        fixed_choices=dict(
            data_seed="equal to the training seed. The notebooks leave path sampling unseeded, so Chris's paths are not recoverable",
            primary_checkpoint="final epoch. The best epoch is reported only as a diagnostic",
            sac_other="target entropy, temperature and concentration: defaults of scripts/SAC.py",
            final_test="2024-2025 is not downloaded, built or evaluated"),
        still_unknown=dict(reported_result="is +13 the final epoch, the best epoch or an average?",
                           reported_device="CPU or GPU?", reported_commit="which commit produced it?"),
    )


def rehearsal() -> dict:
    """End-to-end test of the machinery: one epoch, surrogate data only, placeholder gamma."""
    p = default()
    p["rehearsal"] = True
    p["settings"]["epochs"] = _s(1, "rehearsal", "not a study setting")
    for k in ("gamma", "sac_gamma"):
        p["settings"][k] = _s(.95, "rehearsal", "placeholder, not a study setting")
    return p


def load(study) -> dict:
    return json.loads((Path(study) / "protocol.json").read_text())


def save(study, p) -> None:
    (Path(study) / "protocol.json").write_text(json.dumps(p, indent=2))


def confirm(study, name: str, value, by: str) -> dict:
    p = load(study)
    if name not in p["settings"]:
        raise ValueError(f"unknown setting {name}; choose from {sorted(p['settings'])}")
    if any((Path(study) / "runs").glob("*/run.json")):
        raise ValueError("runs already exist: changing a setting now would mix configurations. Start a new study folder")
    if not by.strip():
        raise ValueError("say who confirmed it")
    old = p["settings"][name]
    p["settings"][name] = _s(value, "confirmed", f"{by}, recorded {date.today()}. Before: {old['value']} ({old['status']})")
    save(study, p)
    return p


def unresolved(p, algorithm=None) -> list[str]:
    needed = [k for k in p["settings"] if algorithm is None or k != ("gamma" if algorithm == "SAC" else "sac_gamma")]
    return [k for k in needed if p["settings"][k]["status"] == UNRESOLVED or p["settings"][k]["value"] is None]


def config(p, algorithm, mode, seed) -> RunConfig:
    missing = unresolved(p, algorithm)
    if missing:
        raise ValueError(f"unresolved settings block {algorithm}: {', '.join(missing)}. Record them with `confirm`")
    v = {k: s["value"] for k, s in p["settings"].items()}
    sac = v.pop("sac_gamma")
    v["gamma"] = float(sac if algorithm == "SAC" else v["gamma"])
    return RunConfig(algorithm=algorithm, mode=mode, seed=seed, **v)


def matrix() -> list[tuple]:
    """Reference cell first, then DDPG, TD3, SAC, one whole seed at a time so partial progress stays balanced."""
    cells = [(a, m, s) for s in SEEDS for a in ALGORITHMS for m in STUDY_MODES]
    return [REFERENCE, *(c for c in cells if c != REFERENCE)]
