"""Offline entry-point checks with generated numbers and an untrained actor only."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("tradingenv")
pytest.importorskip("yfinance")
from experiments import financial
from experiments.checkpoints import read, resume, save
from experiments.env2_adapter import preprocessing
from scripts.TD3 import Agent, build_agent


def test_development_modes():
    common = "--data snapshot.csv --out run --steps 64".split()
    args = financial.arguments(["train", *common, "--variant", "ddpg"])
    assert args.steps == args.batch_size == 64
    for invalid in (["test"], ["validate", "--policy", "hold"],
                    ["validate", "--policy", "trained"], ["train", "--variant", "unknown"]):
        with pytest.raises(SystemExit):
            financial.arguments(invalid + common)


def test_validation_only(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected download or training")

    monkeypatch.setattr(financial.Enviroment, "_download_data", forbidden)
    monkeypatch.setattr(Agent, "store", forbidden)
    monkeypatch.setattr(Agent, "update", forbidden)
    factory = financial.Enviroment._make_env
    constructed = []

    def record(self, x, y):
        constructed.append((x.index[0], x.index[-1]))
        return factory(self, x, y)

    monkeypatch.setattr(financial.Enviroment, "_make_env", record)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        path = root / "fixture.csv"
        dates = pd.bdate_range("2023-01-03", periods=150)
        columns = pd.MultiIndex.from_product(
            [["Open", "High", "Low", "Close", "Volume"], list("ABCDEFGHIJ") + ["^IRX"]])
        raw = pd.DataFrame(np.random.default_rng(1).uniform(99, 101, (150, 55)),
                           index=dates, columns=columns)
        raw.to_csv(path)
        market, env, data = financial.prepare(path, "train")
        assert constructed.pop() == (dates[0], dates[89])
        assert len(market.X_splits) == len(market.Y_splits) == 2
        assert data["split"]["reserved_rows"] == 30
        assert data["reward"]["scale"] == np.log(market.Y_splits[0]).diff().std().mean()
        altered = raw.copy()
        altered.iloc[90:] *= 1.5
        other = root / "changed.csv"
        altered.to_csv(other)
        _, _, changed = financial.prepare(other, "validate")
        assert constructed.pop() == (dates[90], dates[119])
        for key in ("mean", "scale", "reward", "assets", "features"):
            assert changed[key] == data[key]
        with pytest.raises(ValueError, match="dates"):
            preprocessing(market, selected=(1, env))
        checkpoint = root / "fixture.pt"
        agent = build_agent(10, 5)
        save(checkpoint, agent, data, {})
        snapshot = root / "state.pt"
        save(snapshot, agent, data, dict(ended_by="budget"), full=True)
        assert read(snapshot)["kind"] == "mid_episode"
        with pytest.raises(ValueError, match="mid-episode"):
            resume(snapshot)
        save(snapshot, agent, data, dict(ended_by="data_end"), full=True)
        assert read(snapshot)["kind"] == "resume"

        def validate(policy, name):
            out = root / name
            args = ["validate", "--data", str(path), "--out", str(out), "--steps", "3",
                    "--policy", policy, "--seed", "42"]
            if policy in ("trained", "untrained"):
                args.extend(["--checkpoint", str(checkpoint)])
            financial.run(financial.arguments(args))
            assert constructed.pop() == (dates[90], dates[119])
            meta = json.loads((out / "run.json").read_text())["data"]
            assert meta["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
            assert meta["mean"] == data["mean"] and meta["scale"] == data["scale"]
            assert meta["reward"]["scale"] == data["reward"]["scale"]
            rows = [json.loads(line) for line in (out / "steps.jsonl").read_text().splitlines()]
            assert len(rows) == 3 and rows[0]["trades"] == 0
            assert rows[1]["value"] > 0 and len(rows[1]["executed"]) == 10
            return rows

        assert validate("trained", "a") == validate("untrained", "b")
        assert validate("random", "c") == validate("random", "d")
        equal = validate("equal-rebalance", "e")
        assert equal[1]["commissions"] > 0 and equal[1]["spread"] > 0
        raw.iloc[0, 0] += 1
        raw.to_csv(path)
        with pytest.raises(ValueError, match="sha256"):
            validate("trained", "changed")
