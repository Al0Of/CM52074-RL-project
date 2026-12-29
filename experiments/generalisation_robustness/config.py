"""Settings of one run. Where each value comes from is recorded in protocol.py."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, replace

ALGORITHMS = ("DDPG", "TD3", "SAC")
MODES = ("real", "permuted", "joint")
# First ten rows of the constituents file on 28 Dec 2026. The repository supports this universe:
# exactly these ten have 100 permuted paths in data/, and data_joint/10 contains exactly these ten.
UNIVERSE = ("MMM", "AOS", "ABT", "ABBV", "ACN", "ADBE", "AMD", "AFL", "A", "APD")


@dataclass(frozen=True)
class RunConfig:
    algorithm: str = "DDPG"
    mode: str = "permuted"
    seed: int = 0
    data_seed: int | None = None        # None -> same as seed. The team notebook leaves this unseeded.
    epochs: int = 48
    # network
    channels: int = 16
    embedding_dim: int = 32
    hidden_dim: int = 32
    num_heads: int = 4
    num_attention_layers: int = 0
    # learning
    batch_size: int = 64
    actor_lr: float = 1e-4
    critic_lr: float = 1e-3
    gamma: float | None = None          # UNRESOLVED: no default on purpose
    # DDPG/TD3 exploration only (never applied to SAC)
    exploration_eps: float = 1.0
    annealing: float = 0.9
    min_eps: float = 0.01
    div_term: float = 0.1
    # environment (shared team protocol)
    window_size: int = 28
    spread: float = 0.01
    fee: float = 0.0002
    universe: tuple = UNIVERSE
    train_start: str = "2016-01-01"
    val_start: str = "2022-01-01"
    test_start: str = "2024-01-01"
    device: str = "cpu"
    threads: int = 1
    notes: str = field(default="", compare=False)

    def __post_init__(self):
        if self.algorithm not in ALGORITHMS:
            raise ValueError(f"algorithm must be one of {ALGORITHMS} (PPO is out of scope)")
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if self.epochs < 1 or not 0 < self.annealing <= 1:
            raise ValueError("need epochs >= 1 and 0 < annealing <= 1")
        object.__setattr__(self, "universe", tuple(self.universe))

    @property
    def path_seed(self) -> int:
        return self.seed if self.data_seed is None else self.data_seed

    @property
    def model_kwargs(self) -> dict:
        return {k: getattr(self, k) for k in ("channels", "embedding_dim", "hidden_dim", "num_heads",
                                              "num_attention_layers")}

    @property
    def run_id(self) -> str:
        body = {k: v for k, v in asdict(self).items() if k not in ("notes", "threads")}
        digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:8]
        return f"{self.algorithm}_{self.mode}_s{self.seed}_e{self.epochs}_{digest}"

    def with_(self, **kw) -> "RunConfig":
        return replace(self, **kw)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "RunConfig":
        return cls(**d)


def reference(**overrides) -> RunConfig:
    """Chris's reported configuration. gamma stays None until it is confirmed: see protocol.py."""
    return RunConfig(**overrides)
