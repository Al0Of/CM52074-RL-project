"""EXP-005C orchestration: 2 x 2 x 3 training runs, frozen validation and financial tables.

Provisional individual research. Development rows only (the runner never reads the
reserved final 20%). Private runs, checkpoints and logs live outside Git in
../CM52074-EXP005/runs. Summaries go to experiments/results/EXP-005.

    python -m experiments.exp005 train      # 12 runs, parallel single-thread processes
    python -m experiments.exp005 validate   # 60 frozen checkpoints + benchmarks
    python -m experiments.exp005 protocol   # verify protocol equality across runs
    python -m experiments.exp005 report     # tables and figures
"""
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("../CM52074-EXP003/ohlcv.csv")
ROOT = Path(os.environ.get("EXP005_ROOT", "../CM52074-EXP005/runs"))
OUT = Path("experiments/results/EXP-005")
CONFIGS = {"A": ("ddpg", "original"), "B": ("ddpg", "holdings"),
           "C": ("projection", "original"), "D": ("projection", "holdings")}
LABELS = {"A": "DDPG original", "B": "DDPG holdings", "C": "TD3-proj original",
          "D": "TD3-proj holdings"}
SEEDS = (0, 1, 2)
CHECKPOINTS = (1000, 2000, 3000, 4000, 5000)
STEPS = 5000
WORKERS = int(os.environ.get("EXP005_WORKERS", "8"))


def run_id(config, seed):
    return f"{config}-{seed}"


def checkpoint(config, seed, n):
    folder = ROOT / "train" / run_id(config, seed)
    return folder / ("actor.pt" if n == STEPS else f"actor-{n}.pt")


def python(*args, log):
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONWARNINGS="ignore")
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as handle:
        code = subprocess.call([sys.executable, "-B", "-m", "experiments.financial", *map(str, args)],
                               stdout=handle, stderr=subprocess.STDOUT, env=env)
    if code:
        raise RuntimeError(f"failed ({code}): {log}")
    return log


def parallel(jobs):
    with ThreadPoolExecutor(WORKERS) as pool:
        for result in pool.map(lambda job: python(*job[0], log=job[1]), jobs):
            print("done", result, flush=True)


def train():
    jobs = []
    for config, (variant, state) in CONFIGS.items():
        for seed in SEEDS:
            out = ROOT / "train" / run_id(config, seed)
            if (out / "completed.json").exists():
                continue
            jobs.append((["train", "--data", DATA, "--out", out, "--variant", variant,
                          "--state", state, "--steps", STEPS, "--seed", seed, "--device", "cpu",
                          "--network-snapshots"], ROOT / "logs" / f"train-{run_id(config, seed)}.txt"))
    parallel(jobs)


def validation_folder(name):
    return ROOT / "validation" / name


def validate():
    jobs = []

    def add(name, policy, path=None, seed=0):
        out = validation_folder(name)
        if (out / "completed.json").exists():
            return
        args = ["validate", "--data", DATA, "--out", out, "--policy", policy, "--steps", 503,
                "--seed", seed]
        if path is not None:
            args += ["--checkpoint", path]
        jobs.append((args, ROOT / "logs" / f"validate-{name}.txt"))

    for config in CONFIGS:
        for seed in SEEDS:
            for n in CHECKPOINTS:
                add(f"{run_id(config, seed)}-{n}", "trained", checkpoint(config, seed, n))
    for seed in SEEDS:
        for config in ("A", "B"):  # untrained holdings actor must equal untrained original
            add(f"untrained-{config}-{seed}", "untrained", checkpoint(config, seed, STEPS))
    for policy in ("equal-rebalance", "buy-hold", "random"):
        add(policy, policy)
    parallel(jobs)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def protocol():
    """Everything except variant, state, seed and output folder must agree."""
    OUT.mkdir(parents=True, exist_ok=True)
    reference = None
    rows = []
    for config, (variant, state) in CONFIGS.items():
        for seed in SEEDS:
            folder = ROOT / "train" / run_id(config, seed)
            run = json.loads((folder / "run.json").read_text())
            done = json.loads((folder / "completed.json").read_text())
            cfg = dict(run["config"])
            assert cfg.pop("seed") == seed
            args = dict(run["arguments"])
            for key in ("out", "variant", "state", "seed"):
                args.pop(key)
            arch = dict(run["architecture"])
            assert arch.pop("state", "original") == state
            common = dict(data=run["data"], args=args, arch=arch,
                          config={k: v for k, v in cfg.items()
                                  if k not in ("num_critics", "policy_delay", "target_smoothing",
                                               "target_noise_std", "target_noise_clip")})
            if reference is None:
                reference = common
            for key in common:
                assert common[key] == reference[key], (config, seed, key)
            assert done["steps"] == STEPS and done["ended_by"] == "budget"
            rows.append(dict(run=run_id(config, seed), variant=variant, state=state, seed=seed,
                             git=run["git"]["head"], dirty=run["git"]["dirty"],
                             data_sha256=run["data"]["sha256"], seconds=done["seconds"],
                             episodes=done["episodes"], **{f"cfg_{k}": v for k, v in run["config"].items()
                                                           if k != "seed"}))
    # EXP-003 seed-0 runs: same data, preprocessing, reward and settings, different device.
    for key, config in (("ddpg", "A"), ("projection", "C")):
        old = json.loads((Path("../CM52074-EXP003/final/pilot") / key / "run.json").read_text())
        new = json.loads((ROOT / "train" / run_id(config, 0) / "run.json").read_text())
        same = {k: old["data"][k] == new["data"][k] for k in old["data"]}
        cfg_diff = {k: (old["config"][k], new["config"][k]) for k in old["config"]
                    if old["config"][k] != new["config"][k]}
        rows.append(dict(run=f"EXP-003 {key} seed 0", variant=key, state="original", seed=0,
                         git=old["git"]["head"], data_sha256=old["data"]["sha256"],
                         note=f"data fields equal: {all(same.values())}; config differences: {cfg_diff}"))
    pd.DataFrame(rows).to_csv(OUT / "protocol.csv", index=False)
    print("protocol equal across", len(SEEDS) * len(CONFIGS), "runs")


REVIEW_FILES = ["scripts/holdings.py", "scripts/TD3.py", "experiments/checkpoints.py",
                "experiments/env2_adapter.py", "experiments/financial.py", "experiments/capacity.py",
                "experiments/exp005.py", "experiments/critic005.py", "experiments/report005.py",
                "tests/test_holdings.py", "experiments/EXPERIMENTS.md", "experiments/FINANCIAL.md",
                "docs/PROJECT_SPECIFICATION.md"]


def review():
    """Independent review archive: changed sources, patch, results and checksums.
    Private prices, checkpoints and step logs are hashed, never included."""
    import zipfile
    repo = Path(".")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    patch = subprocess.check_output(["git", "diff", "HEAD", "--", *[f for f in REVIEW_FILES
                                     if subprocess.call(["git", "ls-files", "--error-unmatch", f],
                                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0]],
                                    text=True)
    results = [p for d in ("experiments/results/EXP-005A", "experiments/results/EXP-005")
               for p in sorted(Path(d).rglob("*")) if p.is_file()]
    files = [Path(f) for f in REVIEW_FILES] + results
    private = sorted(p for d in (ROOT, Path("../CM52074-EXP005/capacity")) for p in d.rglob("*") if p.is_file())
    target = Path("../CM52074-EXP005/EXP-005-independent-review.zip")
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.as_posix())
        z.writestr("audit/base.txt", head + "\n")
        z.writestr("audit/changes.patch", patch)
        z.writestr("audit/files.sha256", "".join(f"{sha256(f)}  {f.as_posix()}\n" for f in files))
        z.writestr("audit/private.sha256", "".join(
            f"{sha256(p)}  {p.relative_to(Path('../CM52074-EXP005')).as_posix()}\n" for p in private))
        tests = Path("../CM52074-EXP005/tests.txt")
        if tests.exists():
            z.write(tests, "audit/tests.txt")
    print(target, sha256(target), len(files), "files,", len(private), "private hashes")


if __name__ == "__main__":
    task = sys.argv[1]
    if task == "review":
        review()
        sys.exit()
    if task == "train":
        train()
    elif task == "validate":
        validate()
    elif task == "protocol":
        protocol()
    elif task == "report":
        from experiments.report005 import report
        report()
    else:
        raise SystemExit(__doc__)
