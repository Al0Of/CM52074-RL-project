#!/usr/bin/env python
"""EXP-002: TD3 target-policy smoothing for simplex (portfolio) actions.

TD3 smooths the critic target with clipped Gaussian noise on the target
action, a' = clip(pi'(s') + clip(eps, -c, c), action bounds). Our actions are
long-only, fully invested weights w = softmax(beta * scores), so plain noise
plus clipping is not feasible. This isolated diagnostic compares two
candidate ways to smooth on the simplex:

  L  logit-space:       a' = softmax(beta * (scores + clip(eps, -c, c)))
  P  simplex projection: a' = Proj_simplex(softmax(beta * scores) + clip(eps, -c, c))

eps ~ N(0, sigma^2) independently per asset and per state; c = 2.5 * sigma
(TD3's 0.5 / 0.2 ratio). Proj_simplex is the Euclidean projection onto
{w >= 0, sum w = 1} (sort-based algorithm). L noise is in score units,
P noise is in weight units, so sigmas are swept separately and are not
matched one-to-one.

Hypotheses and decision rules, fixed before the first run:
  H1  Both schemes always return finite, non-negative weights summing to 1
      (float32, |sum - 1| <= 1e-5).
  H2  L stops smoothing when the target policy saturates: at score spread 20
      its mean L1 perturbation E|a' - a|_1 is < 1 % of its value at spread 0,
      for every sigma; P keeps >= 50 % of its spread-0 perturbation.
  H3  P is biased at the simplex boundary: for a saturated policy (spread 20)
      |E[a'] - a|_1 >= 25 % of E|a' - a|_1 for every P sigma.
  H4  For a synthetic critic with a narrow spurious peak at the target action,
      Q(a) = exp(-|a - a*|^2 / (2 * 0.05^2)), P removes >= 25 % of the peak at
      every spread; L removes < 1 % at spread 20.
  H5  Both are batch-independent (bitwise, given each state's noise) and
      reproducible from a seeded generator.

Isolated: does not modify scripts/TD3.py or any shared file; only the pure
function scripts.TD3.scores_to_weights is imported. CPU only, synthetic
inputs, no data, no training. Targets are computed without gradients in TD3,
so differentiability of the smoothing is not assessed.

Run from the repository root:
    python research/individual/investigation_02_target_smoothing.py --json experiments/results/EXP-002/results.json
Exit status 1 if any invariant check fails.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import platform
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "exp001", REPO_ROOT / "research" / "individual" / "investigation_01_score_transformation.py")
exp001 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exp001)  # hides GPUs (CPU-only) before torch initialises

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(REPO_ROOT))
from scripts.TD3 import scores_to_weights  # noqa: E402

O = 10                       # assets, as in the shared actor checks
SAMPLES = 20_000             # noise draws per configuration
SPREADS = [0.0, 1.0, 3.0, 10.0, 20.0]
SIGMAS = {"L": [0.2, 0.5, 1.0], "P": [0.025, 0.05, 0.1]}
CLIP_RATIO = 2.5             # c = 2.5 * sigma
PEAK_WIDTH = 0.05
BETA = 1.0
SUM_TOL, NEG_TOL = 1e-5, 0.0
DTYPE = torch.float32


# -- candidate smoothing schemes (noise passed in, so tests control it) -----------
def project_simplex(v: torch.Tensor) -> torch.Tensor:
    """Euclidean projection of each row of v onto the probability simplex."""
    u, _ = torch.sort(v, dim=-1, descending=True)
    css = u.cumsum(dim=-1) - 1.0
    k = torch.arange(1, v.shape[-1] + 1, dtype=v.dtype)
    rho = ((u - css / k) > 0).to(v.dtype).mul(k).amax(dim=-1, keepdim=True)  # largest valid k
    theta = css.gather(-1, rho.long() - 1) / rho
    return (v - theta).clamp_min(0.0)


def smooth_logit(scores, noise):
    return scores_to_weights(scores + noise, BETA)


def smooth_project(scores, noise):
    return project_simplex(scores_to_weights(scores, BETA) + noise)


SCHEMES = {"L": smooth_logit, "P": smooth_project}


def clipped_noise(shape, sigma, generator, dtype=DTYPE):
    return (sigma * torch.randn(shape, generator=generator, dtype=dtype)).clamp(-CLIP_RATIO * sigma,
                                                                                 CLIP_RATIO * sigma)


def profile(name, spread):
    if name == "one_high":           # one preferred asset, the rest equal
        s = torch.zeros(O, dtype=DTYPE)
        s[0] = spread
    else:                             # "ranked": evenly spaced scores
        s = spread * torch.linspace(1.0, 0.0, O, dtype=DTYPE)
    return s


# -- checks -------------------------------------------------------------------
def check_projection(ledger, results):
    exp001.section("1. Simplex projection correctness (float64, against bisection)")
    g = torch.Generator().manual_seed(1)
    v = torch.cat([torch.randn(2000, O, generator=g, dtype=torch.float64) * s for s in (0.01, 0.3, 3.0)])
    w = project_simplex(v)
    lo, hi = (v.min(-1, keepdim=True).values - 1.0), v.max(-1, keepdim=True).values
    for _ in range(200):                                   # bisection on theta: sum(max(v - theta, 0)) = 1
        mid = (lo + hi) / 2
        too_low = (v - mid).clamp_min(0).sum(-1, keepdim=True) > 1
        lo, hi = torch.where(too_low, mid, lo), torch.where(too_low, hi, mid)
    ref = (v - (lo + hi) / 2).clamp_min(0)
    on_simplex = torch.from_numpy(np.random.default_rng(2).dirichlet(np.ones(O), 6000))
    idempotent = (project_simplex(on_simplex) - on_simplex).abs().max().item()
    diff = (w - ref).abs().max().item()
    rows = [["max |proj - bisection|", f"{diff:.2e}"], ["max |proj(x) - x| for x on simplex", f"{idempotent:.2e}"],
            ["min weight", f"{w.min().item():.2e}"], ["max |sum - 1|", f"{(w.sum(-1) - 1).abs().max().item():.2e}"]]
    exp001.print_table(["check (6000 random vectors)", "value"], rows)
    ok = diff < 1e-10 and idempotent < 1e-12 and w.min() >= 0
    ledger.invariant("Projection matches an independent bisection solver and is idempotent on the simplex", ok,
                     f"max diff {diff:.1e}, idempotence {idempotent:.1e}")
    results["projection"] = {"max_diff_vs_bisection": diff, "idempotence_error": idempotent}


def measure(ledger, results):
    exp001.section("2. Smoothing statistics (float32, %d draws per row, c = %.1f sigma)" % (SAMPLES, CLIP_RATIO))
    rows, table = [], []
    for prof in ("one_high", "ranked"):
        for spread in SPREADS:
            s = profile(prof, spread)
            a = scores_to_weights(s, BETA)
            for scheme, sigmas in SIGMAS.items():
                for sigma in sigmas:
                    g = torch.Generator().manual_seed(0)
                    noise = clipped_noise((SAMPLES, O), sigma, g)
                    out = SCHEMES[scheme](s.expand(SAMPLES, O), noise)
                    finite = bool(torch.isfinite(out).all())
                    min_w = out.min().item()
                    sum_err = (out.sum(-1) - 1).abs().max().item()
                    pert = (out - a).abs().sum(-1).mean().item()
                    bias = (out.mean(0) - a).abs().sum().item()
                    zeros = (out == 0).any(-1).float().mean().item()
                    peak = torch.exp(-((out - a) ** 2).sum(-1) / (2 * PEAK_WIDTH ** 2)).mean().item()
                    rec = dict(profile=prof, spread=spread, scheme=scheme, sigma=sigma, max_weight=a.max().item(),
                               finite=finite, min_weight=min_w, max_sum_error=sum_err, mean_l1_perturbation=pert,
                               l1_bias=bias, frac_with_zero_weight=zeros, peak_removed=1.0 - peak)
                    table.append(rec)
                    rows.append([prof, f"{spread:g}", f"{a.max().item():.4f}", scheme, f"{sigma:g}",
                                 f"{pert:.4f}", f"{bias:.4f}", f"{zeros:.3f}", f"{1 - peak:.3f}",
                                 f"{min_w:.1e}", f"{sum_err:.1e}"])
    exp001.print_table(["profile", "spread", "max w", "scheme", "sigma", "E|a'-a|_1", "|E a'-a|_1",
                        "P(any w=0)", "peak removed", "min w", "max|sum-1|"], rows)
    feasible = all(r["finite"] and r["min_weight"] >= NEG_TOL and r["max_sum_error"] <= SUM_TOL for r in table)
    ledger.invariant("Measurement ran for every configuration", len(table) == 2 * len(SPREADS) * 6)
    results["smoothing"] = table
    return table, feasible


def check_batch_and_seed(ledger, results):
    exp001.section("3. Batch independence and reproducibility")
    g = torch.Generator().manual_seed(3)
    scores = torch.randn(64, O, generator=g, dtype=DTYPE) * 5
    rows, ok_all = [], True
    for scheme, fn in SCHEMES.items():
        sigma = SIGMAS[scheme][1]
        noise = clipped_noise((64, O), sigma, torch.Generator().manual_seed(4))
        batched = fn(scores, noise)
        alone = torch.cat([fn(scores[i:i + 1], noise[i:i + 1]) for i in range(64)])
        repeat = fn(scores, clipped_noise((64, O), sigma, torch.Generator().manual_seed(4)))
        same_alone, same_repeat = torch.equal(batched, alone), torch.equal(batched, repeat)
        ok_all &= same_alone and same_repeat
        rows.append([scheme, str(same_alone), str(same_repeat)])
        results.setdefault("batch", {})[scheme] = {"bitwise_batch_independent": same_alone,
                                                   "bitwise_reproducible": same_repeat}
    exp001.print_table(["scheme", "batch == one state at a time (bitwise)", "same seed -> same output"], rows)
    return ok_all


def evaluate(table, feasible, batch_ok, ledger):
    get = lambda **k: next(r for r in table if all(r[x] == v for x, v in k.items()))
    ledger.hypothesis("H1", "Both schemes always return feasible portfolios", feasible,
                      f"all {len(table)} configurations finite, min weight >= 0, |sum-1| <= {SUM_TOL}"
                      if feasible else "infeasible output found")

    l_ratio = {s: get(profile="one_high", spread=20.0, scheme="L", sigma=s)["mean_l1_perturbation"]
               / get(profile="one_high", spread=0.0, scheme="L", sigma=s)["mean_l1_perturbation"] for s in SIGMAS["L"]}
    p_ratio = {s: get(profile="one_high", spread=20.0, scheme="P", sigma=s)["mean_l1_perturbation"]
               / get(profile="one_high", spread=0.0, scheme="P", sigma=s)["mean_l1_perturbation"] for s in SIGMAS["P"]}
    ledger.hypothesis("H2", "L stops smoothing at saturation; P does not",
                      all(v < 0.01 for v in l_ratio.values()) and all(v >= 0.5 for v in p_ratio.values()),
                      "perturbation at spread 20 / spread 0 (one_high): L "
                      + ", ".join(f"s={k:g}: {v:.2e}" for k, v in l_ratio.items()) + "; P "
                      + ", ".join(f"s={k:g}: {v:.2f}" for k, v in p_ratio.items()))

    p_bias = {s: get(profile="one_high", spread=20.0, scheme="P", sigma=s) for s in SIGMAS["P"]}
    p_bias = {s: r["l1_bias"] / r["mean_l1_perturbation"] for s, r in p_bias.items()}
    ledger.hypothesis("H3", "P is biased at the simplex boundary (saturated policy)",
                      all(v >= 0.25 for v in p_bias.values()),
                      "|E a'-a|_1 / E|a'-a|_1 at spread 20: " + ", ".join(f"s={k:g}: {v:.2f}" for k, v in p_bias.items()))

    p_peak = [r["peak_removed"] for r in table if r["profile"] == "one_high" and r["scheme"] == "P"]
    l_peak = {s: get(profile="one_high", spread=20.0, scheme="L", sigma=s)["peak_removed"] for s in SIGMAS["L"]}
    ledger.hypothesis("H4", "P removes a narrow spurious peak at every spread; L not at saturation",
                      min(p_peak) >= 0.25 and all(v < 0.01 for v in l_peak.values()),
                      f"P minimum peak removed {min(p_peak):.3f}; L at spread 20: "
                      + ", ".join(f"s={k:g}: {v:.2e}" for k, v in l_peak.items()))
    ledger.hypothesis("H5", "Both are batch-independent and seed-reproducible", batch_ok,
                      "bitwise equal batched vs per-state and across identical seeds" if batch_ok else "mismatch")


def observe(table, ledger):
    get = lambda **k: next(r for r in table if all(r[x] == v for x, v in k.items()))
    zeros = max(r["frac_with_zero_weight"] for r in table if r["scheme"] == "P")
    ledger.observe(f"P outputs exact zero weights in up to {zeros:.0%} of draws; the critic is trained on softmax "
                   "actions, which are strictly positive, so P targets query the critic at points it may not "
                   "have seen during training.")
    mid = {sch: get(profile="ranked", spread=3.0, scheme=sch, sigma=SIGMAS[sch][1]) for sch in "LP"}
    ledger.observe("Ranked profile, spread 3, middle sigma: perturbation L {:.3f} vs P {:.3f}; bias L {:.3f} vs P {:.3f}. "
                   "Noise units differ, so magnitudes are not directly comparable."
                   .format(mid["L"]["mean_l1_perturbation"], mid["P"]["mean_l1_perturbation"],
                           mid["L"]["l1_bias"], mid["P"]["l1_bias"]))


def environment_info():
    try:
        commit = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    return {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
            "platform": platform.platform(), "git_commit": commit, "device": "cpu",
            "script_sha256_16": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
            "torch_threads": torch.get_num_threads(),
            "settings": {"O": O, "samples": SAMPLES, "spreads": SPREADS, "sigmas": SIGMAS,
                         "clip_ratio": CLIP_RATIO, "peak_width": PEAK_WIDTH, "beta": BETA, "dtype": str(DTYPE)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--json", type=Path, help="also write machine-readable results to this path")
    args = parser.parse_args()
    torch.set_default_device("cpu")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    info = environment_info()
    exp001.section("EXP-002 - target-policy smoothing on the simplex")
    print(f"Python {info['python']} | torch {info['torch']} | numpy {info['numpy']} | CPU, 1 thread")
    print(f"Repository commit {info['git_commit']} | script sha256[:16] {info['script_sha256_16']} | {info['platform']}")
    print(f"O={O}, beta={BETA}, {SAMPLES} draws, c={CLIP_RATIO} sigma, peak width {PEAK_WIDTH}, {DTYPE}\n")

    ledger, results = exp001.Ledger(), {"environment": info}
    check_projection(ledger, results)
    table, feasible = measure(ledger, results)
    batch_ok = check_batch_and_seed(ledger, results)
    ledger.invariant("Batch independence / reproducibility harness ran for both schemes", "batch" in results)
    evaluate(table, feasible, batch_ok, ledger)
    observe(table, ledger)
    try:
        json_text, json_error = exp001.strict_json_dumps(results), ""
    except (TypeError, ValueError) as exc:
        json_text, json_error = None, str(exc)
    ledger.invariant("Results serialise to strict JSON", json_text is not None, json_error)
    exp001.print_summary(ledger, info)
    if args.json and json_text is not None:
        results.update(invariants=ledger.invariants, hypotheses=ledger.hypotheses, observations=ledger.observations)
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(exp001.strict_json_dumps(results), encoding="utf-8")
        print(f"JSON written to {args.json.as_posix()}")
    return 0 if all(c["passed"] for c in ledger.invariants) else 1


if __name__ == "__main__":
    sys.exit(main())
