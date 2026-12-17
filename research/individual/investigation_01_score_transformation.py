#!/usr/bin/env python
"""Investigation 1 - actor score transformation and batch independence.

CM52074 Area 3 (TD3). Isolated diagnostic: it changes no production code.

Compares three score -> portfolio-weight transformations (long-only, fully
invested, temperature 1, no exploration noise):

    A  global scaling     softmax(s / (s.std() + 1e-8))                 (current)
    B  per-state scaling  softmax(s / (s.std(dim=-1, keepdim=True) + 1e-8))
    C  no scaling         softmax(s)

The baseline is the real `get_action` from TD3/TD3_1.ipynb. The script
executes only the notebook's "Model Classes" and "TD3 Method Class" cells
(definitions only) and reads the max_long / max_short literals from the
environment cell as text, so no market data is downloaded.

Standard-deviation semantics: every std call uses the installed PyTorch
default, correction=1 (Bessel, divide by n-1). Consequences tested below:
  * std of a single element is NaN (degrees of freedom <= 0);
  * for B the factor sqrt(O/(O-1)) versus correction=0 is a fixed temperature;
  * for A the reduction covers all B*O elements, so the scale also depends on
    batch size, even for a batch of identical states.

Scale invariance of A/B is approximate, not exact: s/(std(s) + 1e-8) is
invariant to s -> k*s only in the limit 1e-8/std(s) -> 0.

Execution is forced onto the CPU: GPUs are hidden before torch is imported,
the notebook's `device` global is overridden, and an invariant check fails
the run if anything ends up elsewhere.

Run from the repository root (deterministic inputs):
    python research/individual/investigation_01_score_transformation.py
    python research/individual/investigation_01_score_transformation.py --json results.json

The JSON export is strict RFC 8259 JSON (no bare NaN/Infinity tokens). Non-finite
floats are written as the strings "NaN", "Infinity" and "-Infinity".

Exit status is 0 when every INVARIANT check passes and 1 otherwise.
Hypotheses (H1-H4) are reported as SUPPORTED / NOT SUPPORTED and never change
the exit status.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # enforce CPU: hide GPUs before torch initialises CUDA

import argparse
import ast
import hashlib
import json
import math
import platform
import random
import re
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
TD3_NOTEBOOK = REPO_ROOT / "TD3" / "TD3_1.ipynb"
# Renamed upstream (bf16bb1, content unchanged): prefer the new name, fall back to the old one.
DDPG_NOTEBOOK_CANDIDATES = (REPO_ROOT / "DDPG" / "DDPG_outdated.ipynb", REPO_ROOT / "DDPG" / "DDPG1.ipynb")

DTYPES = (torch.float32, torch.float64)
# Two allocations of the same state count as "identical" when their max
# absolute weight difference is <= WEIGHT_ATOL. Weights lie in [0, 1]; float32
# unit roundoff is ~6e-8, and softmax (exp, O-term sum, divide) accumulates a
# few ulps, so 1e-6 (~16 ulps at 1.0) separates rounding from real dependence.
# Economically, 1e-6 of a $1M portfolio is $1.
WEIGHT_ATOL = {torch.float32: 1e-6, torch.float64: 1e-12}
# Sum-to-one tolerance: rounding of an O-term normalisation (O <= 32 here).
SUM_ATOL = {torch.float32: 1e-5, torch.float64: 1e-12}
SATURATION = 1.0 - 1e-6  # max weight at/above this counts as saturated (one-hot)


# --------------------------------------------------------------------------
# Candidate transformations (verbatim from the investigation brief)
# --------------------------------------------------------------------------
def transform_a_global(scores):
    scaled = scores / (scores.std() + 1e-8)
    return F.softmax(scaled, dim=-1)


def transform_b_per_state(scores):
    scaled = scores / (scores.std(dim=-1, keepdim=True) + 1e-8)
    return F.softmax(scaled, dim=-1)


def transform_c_unscaled(scores):
    return F.softmax(scores, dim=-1)


CANDIDATES = {
    "A_global": transform_a_global,
    "B_per_state": transform_b_per_state,
    "C_unscaled": transform_c_unscaled,
}


# --------------------------------------------------------------------------
# Loading the production code from the notebook (read-only)
# --------------------------------------------------------------------------
def _notebook_cells(path):
    nb = json.loads(path.read_text(encoding="utf-8"))
    return [("".join(c["source"]), c["cell_type"]) for c in nb["cells"]]


def _unique_code_cell(cells, marker):
    hits = [i for i, (src, kind) in enumerate(cells) if kind == "code" and marker in src]
    if len(hits) != 1:
        raise RuntimeError(f"expected one code cell containing {marker!r}, found {hits}")
    return hits[0], cells[hits[0]][0]


def _literal_assignment(src, name):
    found = re.findall(rf"^{name}\s*=\s*([^#\n]+)", src, flags=re.M)
    if len(found) != 1:
        raise RuntimeError(f"expected one top-level assignment to {name}, found {found}")
    return float(ast.literal_eval(found[0].strip()))


def _get_action_source(src):
    match = re.search(r"^def get_action\(.*?(?=^\S)", src, flags=re.M | re.S)
    return match.group(0).rstrip() if match else None


def _sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def load_production():
    cells = _notebook_cells(TD3_NOTEBOOK)
    env_idx, env_src = _unique_code_cell(cells, "#@title Create Enviroment")
    model_idx, model_src = _unique_code_cell(cells, "#@title Model Classes")
    method_idx, method_src = _unique_code_cell(cells, "#@title TD3 Method Class")

    ns = {"__name__": "td3_notebook_cells"}
    exec(compile(model_src, f"TD3_1.ipynb[cell {model_idx}]", "exec"), ns)
    ns["max_long"] = _literal_assignment(env_src, "max_long")
    ns["max_short"] = _literal_assignment(env_src, "max_short")
    exec(compile(method_src, f"TD3_1.ipynb[cell {method_idx}]", "exec"), ns)
    ns["device"] = torch.device("cpu")  # the cell picks CUDA when available; this diagnostic is CPU-only

    ddpg_notebook = next((p for p in DDPG_NOTEBOOK_CANDIDATES if p.exists()), None)
    if ddpg_notebook is None:
        raise FileNotFoundError(f"none of {[str(p.relative_to(REPO_ROOT)) for p in DDPG_NOTEBOOK_CANDIDATES]} exists")
    ddpg_cells = _notebook_cells(ddpg_notebook)
    _, ddpg_method_src = _unique_code_cell(ddpg_cells, "#@title DDPG Method Class")
    td3_get_action = _get_action_source(method_src)
    info = {
        "td3_cells": {"environment": env_idx, "model_classes": model_idx, "method_class": method_idx},
        "cell_sha256_16": {
            "model_classes": _sha256(model_src),
            "method_class": _sha256(method_src),
        },
        "max_long": ns["max_long"],
        "max_short": ns["max_short"],
        "get_action_source": td3_get_action,
        "ddpg_notebook": ddpg_notebook.relative_to(REPO_ROOT).as_posix(),
        "ddpg_get_action_identical": td3_get_action == _get_action_source(ddpg_method_src),
    }
    return ns, info


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def tensor(values, dtype, requires_grad=False):
    return torch.tensor(values, dtype=dtype, requires_grad=requires_grad)


def entropy(w):
    return -(torch.special.xlogy(w, w)).sum(-1)


def fv(t, digits=4):
    return "[" + ", ".join(f"{x:.{digits}g}" for x in t.flatten().tolist()) + "]"


def fe(x):
    return f"{x:.3e}" if isinstance(x, float) else str(x)


def max_abs(a, b):
    return (a - b).abs().max().item()


def json_safe(obj):
    """Convert results to strict JSON: non-finite floats become explicit strings."""
    if isinstance(obj, float):
        if math.isnan(obj):
            return "NaN"
        if math.isinf(obj):
            return "Infinity" if obj > 0 else "-Infinity"
        return obj
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, torch.Tensor):
        return json_safe(obj.tolist())
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    return str(obj)


def strict_json_dumps(obj):
    text = json.dumps(json_safe(obj), indent=2, allow_nan=False)

    def reject(token):
        raise ValueError(f"non-standard JSON token {token}")

    json.loads(text, parse_constant=reject)  # round-trip with a strict parser
    return text


def compare_outputs(a, b):
    """Compare shape, dtype, NaN positions, +/-inf positions and finite values separately."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return {"shape_dtype": False, "nan": False, "inf": False, "finite": False, "bitwise": False,
                "n_nan": None, "n_inf": None, "finite_diff": float("nan")}
    nan_same = torch.equal(torch.isnan(a), torch.isnan(b))
    inf_same = torch.equal(torch.isposinf(a), torch.isposinf(b)) and torch.equal(torch.isneginf(a), torch.isneginf(b))
    both_finite = torch.isfinite(a) & torch.isfinite(b)
    finite_same = torch.equal(torch.isfinite(a), torch.isfinite(b)) and torch.equal(a[both_finite], b[both_finite])
    int_type = torch.int32 if a.dtype == torch.float32 else torch.int64
    bitwise = torch.equal(a.contiguous().view(int_type), b.contiguous().view(int_type))
    return {
        "shape_dtype": True, "nan": nan_same, "inf": inf_same, "finite": finite_same, "bitwise": bitwise,
        "n_nan": int(torch.isnan(a).sum()), "n_inf": int(torch.isinf(a).sum()),
        "finite_diff": max_abs(a[both_finite], b[both_finite]) if both_finite.any() else 0.0,
    }


def print_table(headers, rows):
    cols = [headers] + [[str(c) for c in r] for r in rows]
    widths = [max(len(r[i]) for r in cols) for i in range(len(headers))]
    line = lambda r: "  ".join(c.ljust(w) for c, w in zip(r, widths))
    print(line(headers))
    print("  ".join("-" * w for w in widths))
    for r in cols[1:]:
        print(line(r))
    print()


def section(title):
    print("=" * 78)
    print(title)
    print("=" * 78)


def run_quiet(fn, *args):
    """Call fn, capturing (not hiding) warnings so they can be reported."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = fn(*args)
    msgs = sorted({str(w.message).split(".")[0][:90] for w in caught})
    return out, msgs


class Ledger:
    def __init__(self):
        self.invariants = []
        self.hypotheses = []
        self.observations = []

    def invariant(self, name, ok, detail=""):
        self.invariants.append({"name": name, "passed": bool(ok), "detail": detail})

    def hypothesis(self, hid, statement, supported, evidence):
        self.hypotheses.append(
            {"id": hid, "statement": statement, "supported": supported, "evidence": evidence}
        )

    def observe(self, text):
        self.observations.append(text)


# --------------------------------------------------------------------------
# Test 0 - the reimplemented baseline equals production get_action
# --------------------------------------------------------------------------
def test0_baseline_fidelity(transforms, ledger):
    section("TEST 0 - simplified A reproduces the production get_action")
    prod = transforms["A_production"]
    inputs = {
        "s1 [O]": [0.2, 0.5, 0.3],
        "batch [3,O]": [[0.2, 0.5, 0.3], [2.0, 5.0, 3.0], [-1.0, 0.0, 1.0]],
        "constant zero [O]": [0.0, 0.0, 0.0],
        "large +-1e20 [O]": [1e20, -1e20, 0.0],
        "single asset [1]": [0.7],
        "contains +inf [O]": [math.inf, 0.0, 0.0],
        "contains -inf [O]": [-math.inf, 0.0, 1.0],
        "contains NaN [O]": [math.nan, 0.0, 1.0],
    }
    print("Each output pair is compared on shape/dtype, NaN positions, +inf/-inf positions and")
    print("finite values (exact ==) separately; 'bitwise' also distinguishes -0.0 from +0.0.\n")
    rows, all_ok = [], True
    for dtype in DTYPES:
        for name, vals in inputs.items():
            (wp, _), (wa, _) = run_quiet(prod, tensor(vals, dtype)), run_quiet(transform_a_global, tensor(vals, dtype))
            c = compare_outputs(wp, wa)
            ok = c["shape_dtype"] and c["nan"] and c["inf"] and c["finite"]
            all_ok &= ok
            rows.append([str(dtype).replace("torch.", ""), name, str(c["shape_dtype"]), f"{c['nan']} ({c['n_nan']})",
                         f"{c['inf']} ({c['n_inf']})", f"{c['finite']} ({fe(c['finite_diff'])})", str(c["bitwise"]),
                         "PASS" if ok else "FAIL"])
    print_table(["dtype", "input", "shape+dtype", "NaN pos. (count)", "inf pos. (count)",
                 "finite equal (max diff)", "bitwise", "result"], rows)
    ledger.invariant(
        "Simplified A equals production get_action (max_long=1, max_short=-0.0, T=1, noise 0)",
        all_ok,
        "same shape/dtype, same NaN and +/-inf positions, finite values exactly equal",
    )


# --------------------------------------------------------------------------
# Test 1 - batch independence
# --------------------------------------------------------------------------
S1 = [0.2, 0.5, 0.3]
S2 = [2.0, 5.0, 3.0]
UNRELATED = [
    [0.0, 0.0, 0.0],
    [-1.0, 0.0, 1.0],
    [10.0, -10.0, 0.0],
    [0.01, 0.02, 0.015],
    [100.0, 50.0, 75.0],
]
CONTEXTS = [
    ("alone, shape [1,O]", [S1], 0),
    ("with s2, s1 first", [S1, S2], 0),
    ("with s2, s1 last", [S2, S1], 1),
    ("with 5 unrelated, s1 first", [S1] + UNRELATED, 0),
    ("with 5 unrelated, s1 middle", UNRELATED[:2] + [S1] + UNRELATED[2:], 2),
    ("with 5 unrelated, s1 last", UNRELATED + [S1], 5),
    ("with s2 + 5 unrelated, s1 last", [S2] + UNRELATED + [S1], 6),
    ("s1 duplicated x2", [S1, S1], 0),
    ("s1 duplicated x64", [S1] * 64, 0),
]


def test1_batch_independence(transforms, ledger, results):
    section("TEST 1 - batch independence of s1 = [0.2, 0.5, 0.3]")
    print("Reference: s1 evaluated alone as shape [O] (the select_action path).")
    print("Cell value: max |w(s1 in context) - w(s1 alone)| over the O weights.\n")
    out = {}
    for dtype in DTYPES:
        tol = WEIGHT_ATOL[dtype]
        rows = []
        per_transform = {name: [] for name in transforms}
        for ctx, batch, idx in CONTEXTS:
            row = [ctx]
            for name, fn in transforms.items():
                ref = fn(tensor(S1, dtype))
                diff = max_abs(fn(tensor(batch, dtype))[idx], ref)
                per_transform[name].append(diff)
                row.append(fe(diff) + (" *" if diff > tol else ""))
            rows.append(row)
        print(f"dtype {dtype} (tolerance {tol:g}; * = exceeds tolerance)")
        print_table(["context"] + list(transforms), rows)
        out[str(dtype)] = {n: max(v) for n, v in per_transform.items()}

    print("s1 allocation alone vs alongside s2 (float32):")
    rows = []
    for name, fn in transforms.items():
        alone = fn(tensor(S1, torch.float32))
        paired = fn(tensor([S1, S2], torch.float32))[0]
        rows.append([name, fv(alone), fv(paired)])
    print_table(["transform", "s1 alone", "s1 with s2"], rows)
    results["test1_max_diff"] = out


# --------------------------------------------------------------------------
# Test 1b - the real actor network, plus the real agent call sites
# --------------------------------------------------------------------------
def test1b_actor_network(ns, transforms, ledger, results):
    section("TEST 1b - production StateToAction with fixed parameters, synthetic observations")
    O, FEAT, W = 10, 5, 7  # subset_size, features, window_size in the notebook
    torch.manual_seed(0)
    actor = ns["StateToAction"](O=O, F=FEAT, hidden_channels=16, hidden_dim=32)
    gen = torch.Generator().manual_seed(1)
    obs = torch.randn(64, W, O, FEAT, generator=gen)
    prev = F.softmax(torch.randn(64, O, generator=gen), dim=-1)
    print(f"Actor: O={O}, F={FEAT}, W={W}, hidden_channels=16, hidden_dim=32 (training-cell values), "
          "torch.manual_seed(0).")
    print("Observations ~ N(0,1), previous weights = softmax(N(0,1)); generator seed 1.\n")

    with torch.no_grad():
        single = torch.stack([actor((prev[i:i + 1], obs[i:i + 1])).squeeze(0) for i in range(64)])
        rows, actor_diffs, out = [], [], {}
        for bsz in (2, 8, 64):
            batch_scores = actor((prev[:bsz], obs[:bsz]))
            actor_diffs.append(max_abs(batch_scores, single[:bsz]))
            row = [str(bsz), fe(actor_diffs[-1])]
            for name, fn in transforms.items():
                w_batch = fn(batch_scores)
                w_single = torch.stack([fn(single[i]) for i in range(bsz)])
                diff = max_abs(w_batch, w_single)
                out.setdefault(name, []).append(diff)
                row.append(fe(diff))
            rows.append(row)
        print("Max abs difference, batched evaluation vs one state at a time (float32):")
        print_table(["batch", "actor scores"] + [f"w: {n}" for n in transforms], rows)
        per_state_std = single.std(dim=-1)
        print(f"Score scale: per-state std in [{per_state_std.min():.3e}, {per_state_std.max():.3e}], "
              f"global std over 64x{O} = {single.std():.3e}\n")

    ledger.invariant(
        "Actor network scores are batch-independent (no batch-coupling layers)",
        max(actor_diffs) <= WEIGHT_ATOL[torch.float32],
        f"max abs score diff {max(actor_diffs):.3e}",
    )
    results["test1b_actor_network"] = {"actor_score_diff": max(actor_diffs), "weight_diff": out}


def test1c_call_sites(ns, transforms, ledger, results):
    section("TEST 1c - where get_action is called inside the production agent (one synthetic update)")
    O, FEAT, W, BATCH = 10, 5, 7, 64
    ns["W"], ns["O"], ns["features"] = W, O, FEAT  # globals used by state_to_tensor
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    mk = lambda cls: cls(O=O, F=FEAT, **({"hidden_channels": 16, "hidden_dim": 32} if cls is ns["StateToAction"]
                                        else {"conv_channels": 16, "conv_hidden_dim": 32, "dnn_hidden_dim": 32}))
    agent = ns["DDPG"](actor=mk(ns["StateToAction"]), critic1=mk(ns["Critic"]), critic2=mk(ns["Critic"]),
                       action_dim=O, noise_std=0.5)
    rng = np.random.default_rng(0)
    for _ in range(BATCH):
        a_prev = rng.dirichlet(np.ones(O)).astype(np.float32)
        a = rng.dirichlet(np.ones(O)).astype(np.float32)
        o = rng.standard_normal((W, O, FEAT)).astype(np.float32)
        o_next = rng.standard_normal((W, O, FEAT)).astype(np.float32)
        agent.replay_buffer.add(((a_prev, o), a, float(rng.normal()), (a, o_next), False))

    original = ns["get_action"]
    records = []

    def recording_get_action(scores, *args, **kwargs):
        weights = original(scores, *args, **kwargs)
        records.append({
            "shape": tuple(scores.shape),
            "grad_enabled": torch.is_grad_enabled(),
            "scores": scores.detach().clone(),
            "weights": weights.detach().clone(),
        })
        return weights

    ns["get_action"] = recording_get_action
    try:
        agent.select_action((a_prev, o), noise=False)
        agent.update(batch_size=BATCH)
    finally:
        ns["get_action"] = original

    labels = ["select_action (environment interaction)",
              "update: critic target, actor_target(next_states)",
              "update: actor loss, actor(states)"]
    rows = []
    mismatch = {}
    for label, rec in zip(labels, records):
        row = [label, str(rec["shape"]), str(rec["grad_enabled"])]
        if len(rec["shape"]) == 2:
            for name, fn in transforms.items():
                batched = fn(rec["scores"])
                per_row = torch.stack([fn(r) for r in rec["scores"]])
                mismatch.setdefault(name, []).append(max_abs(batched, per_row))
            row.append(fe(mismatch["A_production"][-1]))
        else:
            row.append("n/a")
        rows.append(row)
    print("Replay buffer: 64 synthetic transitions (seeded). One update() call ran an Adam step on this")
    print("throwaway agent only. Last column: production weights in the batch vs the same scores")
    print("transformed one state at a time, as select_action would.\n")
    print_table(["call site", "scores shape", "grad", "batch vs per-state (A_production)"], rows)
    print("Same comparison for each candidate, on the recorded update-time scores:")
    print_table(["transform", "critic target", "actor loss"],
                [[n, fe(v[0]), fe(v[1])] for n, v in mismatch.items()])
    ledger.invariant("Agent calls get_action exactly 3 times (select_action, target, actor loss)",
                     len(records) == 3, f"{len(records)} calls recorded")
    modules = (agent.actor, agent.actor_target, agent.critic1, agent.critic2, agent.critic1_target, agent.critic2_target)
    devices = {p.device.type for m in modules for p in m.parameters()}
    devices |= {r["scores"].device.type for r in records}
    ledger.invariant("Diagnostic ran on CPU only (GPUs hidden, notebook device overridden)",
                     devices == {"cpu"} and ns["device"].type == "cpu" and not torch.cuda.is_available(),
                     f"parameter/score devices {sorted(devices)}, notebook device {ns['device']}, "
                     f"cuda available {torch.cuda.is_available()}")
    results["test1c_call_sites"] = {
        "calls": [{"site": l, "shape": r["shape"], "grad_enabled": r["grad_enabled"]} for l, r in zip(labels, records)],
        "batch_vs_per_state": mismatch,
    }


# --------------------------------------------------------------------------
# Test 2 - portfolio feasibility
# --------------------------------------------------------------------------
def test2_feasibility(transforms, ledger, results):
    section("TEST 2 - portfolio feasibility (shape, finite, non-negative, sums to one)")
    gen = torch.Generator().manual_seed(0)
    base = torch.randn(32, 10, generator=gen, dtype=torch.float64)
    inputs = {
        "s1 [3]": torch.tensor(S1, dtype=torch.float64),
        "s1,s2 + 5 unrelated [7,3]": torch.tensor([S1, S2] + UNRELATED, dtype=torch.float64),
        "randn [32,10]": base,
        "10 x randn [32,10]": 10 * base,
        "randn [5]": torch.randn(5, generator=gen, dtype=torch.float64),
    }
    rows, all_ok = [], True
    for dtype in DTYPES:
        for iname, x in inputs.items():
            for name, fn in transforms.items():
                w = fn(x.to(dtype))
                shape_ok = w.shape == x.shape
                finite = bool(torch.isfinite(w).all())
                nonneg = bool((w >= 0).all())
                sum_err = (w.sum(-1) - 1).abs().max().item()
                ok = shape_ok and finite and nonneg and sum_err <= SUM_ATOL[dtype]
                all_ok &= ok
                rows.append([str(dtype).replace("torch.", ""), iname, name, str(tuple(w.shape)),
                             str(finite), str(nonneg), fe(sum_err), "PASS" if ok else "FAIL"])
    print_table(["dtype", "input", "transform", "shape", "finite", "w>=0", "|sum-1|", "result"], rows)
    print("Edge-case inputs (constant, extreme, single-asset) are examined separately in Test 4.\n")
    ledger.invariant("All transforms are feasible on regular inputs (float32 and float64)", all_ok)
    results["test2_feasible"] = all_ok


# --------------------------------------------------------------------------
# Test 3 - policy expressiveness
# --------------------------------------------------------------------------
MAGNITUDES = [
    ("[0.001, 0.002, 0.003]", [0.001, 0.002, 0.003]),
    ("[0.1, 0.2, 0.3]", [0.1, 0.2, 0.3]),
    ("[1, 2, 3]", [1.0, 2.0, 3.0]),
    ("[10, 20, 30]", [10.0, 20.0, 30.0]),
]


def _max_weight_per_state(O, starts=5, steps=2000):
    best = 0.0
    for seed in range(starts):
        z = torch.randn(O, generator=torch.Generator().manual_seed(seed), dtype=torch.float64).requires_grad_()
        opt = torch.optim.Adam([z], lr=0.05)
        for _ in range(steps):
            opt.zero_grad()
            (-transform_b_per_state(z).max()).backward()
            opt.step()
        with torch.no_grad():
            best = max(best, transform_b_per_state(z).max().item())
    return best


def _entropy_extreme_per_state(O, sign, starts=5, steps=2000):
    """Max (sign=+1) or min (sign=-1) normalised entropy of B over non-constant scores."""
    best = None
    for seed in range(starts):
        z = torch.randn(O, generator=torch.Generator().manual_seed(100 + seed), dtype=torch.float64).requires_grad_()
        opt = torch.optim.Adam([z], lr=0.05)
        for _ in range(steps):
            opt.zero_grad()
            (-sign * entropy(transform_b_per_state(z))).backward()
            opt.step()
        with torch.no_grad():
            if z.std().item() < 1e-4:  # reject solutions that reach the epsilon regime
                continue
            w = transform_b_per_state(z)
            cand = (entropy(w).item() / math.log(O), w.max().item(), (w - 1 / O).abs().max().item())
            if best is None or sign * cand[0] > sign * best[0]:
                best = cand
    return best


def test3_expressiveness(transforms, ledger, results):
    section("TEST 3 - policy expressiveness under proportional score changes (single state)")
    rows = []
    out = {}
    for name, fn in transforms.items():
        for label, vals in MAGNITUDES:
            w = fn(tensor(vals, torch.float32))
            h = entropy(w).item()
            rows.append([name, label, fv(w), f"{w.max().item():.4f}", f"{h:.4f}", f"{h / math.log(3):.4f}"])
    print("float32. Entropy in nats; normalised = H / ln(O), where 1 = uniform.")
    print_table(["transform", "scores", "weights", "max w", "entropy", "norm. H"], rows)

    rows = []
    for name, fn in transforms.items():
        row = [name]
        for dtype in DTYPES:
            ws = [fn(tensor(v, dtype)) for _, v in MAGNITUDES]
            spread = max(max_abs(a, b) for a in ws for b in ws)
            out.setdefault(name, {})[str(dtype)] = spread
            row.append(fe(spread))
        rows.append(row)
    print("Largest pairwise allocation difference across the four proportional score vectors:")
    print_table(["transform", "float32", "float64"], rows)
    print("For a single state A and B are the same function: the global std is the per-state std.")
    print("B is only approximately scale-invariant: the 1e-8 epsilon makes the effective temperature")
    print("std(s)/(std(s) + 1e-8), so invariance holds only while std(s) >> 1e-8.\n")

    print("Approximate scale invariance of B for s = k * [1, 2, 3] (float64). cos(g, s) is the")
    print("normalised gradient component along s under the Test 5 diagnostic objective; 0 = exact invariance.")
    rows, sweep = [], []
    ref = transform_b_per_state(tensor([1.0, 2.0, 3.0], torch.float64))
    for k in (1e3, 1.0, 1e-3, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10):
        s = tensor([k, 2 * k, 3 * k], torch.float64, requires_grad=True)
        w = transform_b_per_state(s)
        (-(w * tensor([0.1, 0.2, 0.3], torch.float64)).sum()).backward()
        std = s.detach().std().item()
        cos = ((s.grad * s.detach()).sum() / (s.grad.norm() * s.detach().norm())).item()
        rec = {"k": k, "std": std, "eps_over_std": 1e-8 / std, "diff_vs_k1": max_abs(w.detach(), ref),
               "norm_entropy": entropy(w.detach()).item() / math.log(3), "cos_g_s": cos, "grad_norm": s.grad.norm().item()}
        sweep.append(rec)
        rows.append([f"{k:g}", fe(std), fe(rec["eps_over_std"]), fe(rec["diff_vs_k1"]),
                     f"{rec['norm_entropy']:.4f}", fe(cos), fe(rec["grad_norm"])])
    print_table(["k", "std(s)", "eps/std", "max |w - w(k=1)|", "norm. H", "cos(g, s)", "||g||"], rows)

    print("Near-uniform allocations from NON-constant scores under B: s = c + sigma * z, z fixed with")
    print("unit sample std (O=3: z=[-1,0,1]; O=10: seeded N(0,1) rescaled). Utility for ||g||: linspace(0.1, 0.3, O).")
    rows, near_uniform = [], []
    z10 = torch.randn(10, generator=torch.Generator().manual_seed(7), dtype=torch.float64)
    patterns = {3: torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64), 10: (z10 - z10.mean()) / z10.std()}
    for O, z in patterns.items():
        for offset in ((0.0, 1.0) if O == 3 else (0.0,)):
            for dtype in DTYPES:
                for sigma in (1e-4, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-12):
                    s = (offset + sigma * z).to(dtype).requires_grad_()
                    w = transform_b_per_state(s)
                    (-(w * torch.linspace(0.1, 0.3, O, dtype=dtype)).sum()).backward()
                    distinct = len(set(s.detach().tolist()))
                    rec = {"O": O, "offset": offset, "dtype": str(dtype), "sigma": sigma, "distinct": distinct,
                           "stored_std": s.detach().std().item(),
                           "max_dev_uniform": (w.detach() - 1 / O).abs().max().item(),
                           "norm_entropy": entropy(w.detach()).item() / math.log(O), "grad_norm": s.grad.norm().item()}
                    near_uniform.append(rec)
                    rows.append([str(O), f"{offset:g}", str(dtype).replace("torch.", ""), f"{sigma:g}", str(distinct),
                                 fe(rec["stored_std"]), fe(rec["max_dev_uniform"]), f"{rec['norm_entropy']:.6f}",
                                 fe(rec["grad_norm"])])
    print_table(["O", "offset c", "dtype", "sigma", "distinct", "stored std", "max |w - 1/O|", "norm. H", "||g||"], rows)

    print("Concentration limit under per-state scaling (temperature 1, correction=1):")
    print("as eps -> 0 the scaled vector has sample std 1. The analytic value is for one high score with the")
    print("rest equal; the Adam search finds the same value (not a proof that it is the global maximum).")
    print("With eps > 0 the scaled std is std/(std+eps) < 1, which can only lower the largest weight.")
    rows = []
    bounds = {}
    for O in (3, 10):
        d = math.sqrt(O)  # = sqrt(O(O-c)/(O-1)) with c=1: one high score, the rest equal
        analytic = math.exp(d) / (math.exp(d) + O - 1)
        numeric = _max_weight_per_state(O)
        c_example = transform_c_unscaled(torch.tensor([20.0] + [0.0] * (O - 1))).max().item()
        bounds[O] = {"analytic": analytic, "numeric": numeric, "C_example_[20,0,..]": c_example}
        rows.append([str(O), f"{analytic:.4f}", f"{numeric:.4f}", f"{c_example:.6f}"])
    print_table(["O", "max weight, analytic", "max weight, Adam search", "C on [20,0,...,0]"], rows)

    print("Observed allocation entropy under per-state scaling: numerical search (Adam, 5 seeded starts)")
    print("restricted to scores with std > 1e-4 (>> eps). Not a proven bound, and it does not hold when")
    print("std <~ eps (see the near-uniform table above). Under C the range is (0, 1] by construction.")
    rows = []
    for O in (3, 10):
        lo, hi = _entropy_extreme_per_state(O, -1), _entropy_extreme_per_state(O, +1)
        bounds[O].update(entropy_min=lo, entropy_max=hi)
        rows.append([str(O), f"{lo[0]:.4f}", f"{hi[0]:.4f}", f"{hi[1]:.4f}", f"{hi[2]:.4f}"])
    print_table(["O", "min norm. H", "max norm. H", "max w at max H", "max |w - 1/O| at max H"], rows)
    results["test3"] = {"allocation_spread": out, "per_state_max_weight": bounds,
                        "scale_sweep": sweep, "near_uniform": near_uniform}


# --------------------------------------------------------------------------
# Test 4 - numerical stability
# --------------------------------------------------------------------------
EDGE_CASES = [
    ("constant zero", [0.0, 0.0, 0.0]),
    ("constant 0.1", [0.1, 0.1, 0.1]),
    ("constant 5", [5.0, 5.0, 5.0]),
    ("nearly identical +-1e-6", [1.0, 1.0 + 1e-6, 1.0 - 1e-6]),
    ("nearly identical +-1e-9", [1.0, 1.0 + 1e-9, 1.0 - 1e-9]),
    ("large +-1e3", [1e3, -1e3, 0.0]),
    ("very large +-1e20", [1e20, -1e20, 0.0]),
    ("near fp32 max +-3e38", [3e38, -3e38, 0.0]),
    ("single asset [1]", [0.7]),
    ("single asset batch [1,1]", [[0.7]]),
    ("single asset batch [3,1]", [[0.7], [0.2], [-0.4]]),
    ("contains +inf (probe)", [math.inf, 0.0, 0.0]),
]


def test4_numerical(transforms, ledger, results):
    section("TEST 4 - numerical stability (forward pass)")
    print("zeros = weights that are exactly 0 (underflow: softmax is mathematically > 0).")
    print(f"saturated = max weight >= {SATURATION}. Warnings are captured, not suppressed.\n")
    out = []
    for dtype in DTYPES:
        rows = []
        for label, vals in EDGE_CASES:
            x = tensor(vals, dtype)
            distinct = len(set(x.flatten().tolist()))
            for name, fn in transforms.items():
                w, msgs = run_quiet(fn, x)
                nan = bool(torch.isnan(w).any())
                inf = bool(torch.isinf(w).any())
                finite = w[torch.isfinite(w)]
                rec = {
                    "dtype": str(dtype), "case": label, "transform": name, "nan": nan, "inf": inf,
                    "exact_zeros": int((w == 0).sum()),
                    "max_w": finite.max().item() if finite.numel() else float("nan"),
                    "sum_err": (w.sum(-1) - 1).abs().max().item(),
                    "weights": w.tolist(), "warnings": msgs, "distinct_inputs": distinct,
                }
                out.append(rec)
                rows.append([label, str(distinct), name, fv(w, 3), str(nan), str(rec["exact_zeros"]),
                             str(rec["max_w"] >= SATURATION), "; ".join(msgs) or "-"])
        print(f"dtype {dtype}")
        print_table(["case", "distinct", "transform", "weights", "NaN", "zeros", "saturated", "warnings"], rows)
    results["test4"] = out
    return out


STD_PROBES = [
    (torch.float32, "+-1e19", [1e19, -1e19, 0.0]),
    (torch.float32, "+-1e20", [1e20, -1e20, 0.0]),
    (torch.float32, "+-3e38", [3e38, -3e38, 0.0]),
    (torch.float32, "[3e38, 3e38, -3e38] (sum > fp32 max)", [3e38, 3e38, -3e38]),
    (torch.float32, "[3e38, 3e38, 3e38] (constant, sum > fp32 max)", [3e38, 3e38, 3e38]),
    (torch.float64, "+-1e200", [1e200, -1e200, 0.0]),
    (torch.float64, "+-1.7e308", [1.7e308, -1.7e308, 0.0]),
    (torch.float64, "[1.7e308, 1.7e308, -1.7e308] (sum > fp64 max)", [1.7e308, 1.7e308, -1.7e308]),
]


def test4b_std_overflow(ledger, results):
    section("TEST 4b - overflow: standard-deviation values inspected directly (CPU)")
    print("ref std = float64 std of (x / max|x|) * max|x| for the same stored values, which cannot overflow")
    print("in the intermediate squares; it is itself +inf when the true std exceeds the float64 range.\n")
    rows, out = [], []
    for dtype, label, vals in STD_PROBES:
        x = tensor(vals, dtype)
        x64 = x.to(torch.float64)
        m = x64.abs().max()
        ref = ((x64 / m).std() * m).item()
        g_std = x.std().item()                       # what A uses for this one state
        p_std = x.std(dim=-1, keepdim=True).item()   # what B uses
        rel = abs(g_std - ref) / ref if math.isfinite(g_std) and math.isfinite(ref) and ref > 0 else float("nan")
        weights = {n: fn(x).tolist() for n, fn in CANDIDATES.items()}
        rec = {"dtype": str(dtype), "case": label, "global_std": g_std, "per_state_std": p_std, "ref_std": ref,
               "finite": math.isfinite(g_std), "rel_err": rel, "weights": weights}
        out.append(rec)
        rows.append([str(dtype).replace("torch.", ""), label, fe(g_std), fe(p_std), fe(ref), str(rec["finite"]),
                     fe(rel), fv(torch.tensor(weights["B_per_state"]), 3)])
    print_table(["dtype", "scores", "std (A)", "std (B)", "ref std", "finite", "rel err", "B weights"], rows)
    results["test4b_std"] = out
    return out


# --------------------------------------------------------------------------
# Test 5 - gradient behaviour
# --------------------------------------------------------------------------
GRADIENT_CASES = [("s1", S1)] + MAGNITUDES + [
    ("nearly identical +-1e-6", [1.0, 1.0 + 1e-6, 1.0 - 1e-6]),
    ("constant zero", [0.0, 0.0, 0.0]),
    ("constant 0.1", [0.1, 0.1, 0.1]),
    ("large +-1e3", [1e3, -1e3, 0.0]),
    ("single asset [1]", [0.7]),
]


def _gradient(fn, vals, dtype):
    s = tensor(vals, dtype, requires_grad=True)
    utility = tensor([0.1, 0.2, 0.3][: s.shape[-1]], dtype)
    w, _ = run_quiet(fn, s)
    loss = -(w * utility).sum(dim=-1).mean()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # std warnings already reported in Test 4
        loss.backward()
    return s, w.detach(), s.grad


def test5_gradients(transforms, ledger, results):
    section("TEST 5 - gradient behaviour through each transformation")
    print("Diagnostic objective: loss = -(w * u).sum(-1).mean(), u = [0.1, 0.2, 0.3].")
    print("This is NOT the RL critic loss; it is a fixed, non-constant linear utility used only to")
    print("measure how gradients pass through the transformation. sum(g) ~ 0 shows shift invariance;")
    print("g.s ~ 0 means almost no gradient along the score direction (approximate scale invariance:")
    print("for A/B it is O(eps/std), not exactly zero).\n")
    out = []
    for dtype in DTYPES:
        rows = []
        for label, vals in GRADIENT_CASES:
            for name, fn in transforms.items():
                s, w, g = _gradient(fn, vals, dtype)
                nonfinite = int((~torch.isfinite(g)).sum())
                gf = torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)
                rec = {
                    "dtype": str(dtype), "case": label, "transform": name,
                    "norm": g.norm().item(), "max_abs": g.abs().max().item(), "nonfinite": nonfinite,
                    "sum": gf.sum().item(), "dot_s": (gf * s.detach()).sum().item(),
                    "max_w": w.max().item(),  # NaN if the forward pass produced NaN
                }
                out.append(rec)
                rows.append([label, name, fe(rec["norm"]), fe(rec["max_abs"]), str(nonfinite),
                             fe(rec["sum"]), fe(rec["dot_s"]), f"{rec['max_w']:.4f}"])
        print(f"dtype {dtype}")
        print_table(["scores", "transform", "||g||", "max|g|", "non-finite", "sum(g)", "g.s", "max w"], rows)

    print("Cross-state dependence: Jacobian d w[state 0] / d scores[other states] (float64).")
    rows, cross = [], {}
    batches = {
        "[s1, s2]": [S1, S2],
        "[s1, -1/0/1, 10/-10/0]": [S1, [-1.0, 0.0, 1.0], [10.0, -10.0, 0.0]],
        "[s1, constant-zero state]": [S1, [0.0, 0.0, 0.0]],
    }
    for bname, batch in batches.items():
        for name, fn in transforms.items():
            x = tensor(batch, torch.float64)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                jac = torch.autograd.functional.jacobian(lambda z: fn(z)[0], x)  # [O, B, O]
            other = jac[:, 1:, :]
            nonfinite = int((~torch.isfinite(other)).sum())
            mx = torch.nan_to_num(other, nan=0.0).abs().max().item()
            cross[(bname, name)] = {"max_abs": mx, "nonfinite": nonfinite}
            rows.append([bname, name, fe(mx), str(nonfinite)])
    print_table(["batch", "transform", "max |d w0 / d s_other|", "non-finite entries"], rows)

    print("Gradient of the batch loss w.r.t. s1, rescaled by batch size, vs s1 alone (float64):")
    rows = []
    for name, fn in transforms.items():
        _, _, g_alone = _gradient(fn, [S1], torch.float64)
        _, _, g_pair = _gradient(fn, [S1, S2], torch.float64)
        rows.append([name, fv(g_alone[0]), fv(2 * g_pair[0]), fe(max_abs(g_alone[0], 2 * g_pair[0]))])
    print_table(["transform", "grad alone", "2 x grad in [s1,s2]", "max abs diff"], rows)
    results["test5"] = {"per_case": out, "cross_state": {f"{k[0]} | {k[1]}": v for k, v in cross.items()}}
    return out, cross


# --------------------------------------------------------------------------
# Hypotheses and observations
# --------------------------------------------------------------------------
def _observe_std_probes(std_probes, ledger):
    finite_ok = [p for p in std_probes if p["finite"] and math.isfinite(p["ref_std"]) and p["rel_err"] < 1e-6]
    if finite_ok:
        ledger.observe("Std values inspected directly (CPU): finite with relative error < 1e-6 for "
                       + ", ".join(f"{p['case']} ({p['dtype'].replace('torch.', '')})" for p in finite_ok) + ".")
    for p in std_probes:
        if p not in finite_ok:
            dmax = torch.finfo(getattr(torch, p["dtype"].replace("torch.", ""))).max
            if not math.isfinite(p["ref_std"]) or p["ref_std"] > dmax:
                kind = "true std exceeds the dtype maximum, so inf is the correctly rounded value"
            else:
                kind = "spurious overflow: the true std is representable"
            ledger.observe(f"Std probe {p['case']} ({p['dtype'].replace('torch.', '')}): std = {p['global_std']:.3e}, "
                           f"ref = {p['ref_std']:.3e} ({kind}); A/B silently return uniform weights "
                           f"{fv(torch.tensor(p['weights']['B_per_state']), 3)}, no NaN.")
    ledger.observe("CUDA reductions (the notebook's Colab device) were not tested; overflow behaviour there is unknown.")


def evaluate(results, edge, grads, cross, ledger, std_probes):
    t1 = results["test1_max_diff"]
    f32, f64 = str(torch.float32), str(torch.float64)
    spread = results["test3"]["allocation_spread"]
    g = {(r["dtype"], r["case"], r["transform"]): r for r in grads}
    e = {(r["dtype"], r["case"], r["transform"]): r for r in edge}

    a_diff = t1[f32]["A_global"]
    ledger.hypothesis("H1", "Global scaling violates batch independence for some inputs.",
                      a_diff > WEIGHT_ATOL[torch.float32],
                      f"A: max diff for s1 {a_diff:.3e} (float32); actor-network batch of 64: "
                      f"{max(results['test1b_actor_network']['weight_diff']['A_global']):.3e}")

    b_ind = all(t1[str(d)]["B_per_state"] <= WEIGHT_ATOL[d] for d in DTYPES)
    b_spread = spread["B_per_state"][f64]
    ledger.hypothesis("H2", "Per-state scaling restores batch independence but approximately removes "
                      "sensitivity to proportional changes in score magnitude.",
                      b_ind and b_spread < 1e-4,
                      f"B batch diff {t1[f32]['B_per_state']:.3e} (f32), {t1[f64]['B_per_state']:.3e} (f64); "
                      f"allocation spread across x0.001..x10 magnitudes {b_spread:.3e} (f64)")

    c_ind = all(t1[str(d)]["C_unscaled"] <= WEIGHT_ATOL[d] for d in DTYPES)
    c_spread = spread["C_unscaled"][f64]
    ledger.hypothesis("H3", "Removing scaling restores batch independence and preserves sensitivity to "
                      "relative score magnitude.",
                      c_ind and c_spread > 1e-2,
                      f"C batch diff {t1[f32]['C_unscaled']:.3e} (f32); allocation spread {c_spread:.3e}")

    c_sat = g[(f32, "[10, 20, 30]", "C_unscaled")]
    c_mid = g[(f32, "[1, 2, 3]", "C_unscaled")]
    c_large = e[(f32, "large +-1e3", "C_unscaled")]
    h4a = c_sat["max_w"] > 0.99 and c_sat["norm"] < 0.1 * c_mid["norm"]
    b_small = g[(f32, "[0.001, 0.002, 0.003]", "B_per_state")]
    c_small = g[(f32, "[0.001, 0.002, 0.003]", "C_unscaled")]
    b_near = e[(f32, "nearly identical +-1e-6", "B_per_state")]
    c_near = e[(f32, "nearly identical +-1e-6", "C_unscaled")]
    h4b = b_small["norm"] > 10 * c_small["norm"] and b_near["max_w"] - 1 / 3 > 0.1 > c_near["max_w"] - 1 / 3
    ledger.hypothesis("H4a", "Removing scaling may introduce softmax saturation.", h4a,
                      f"C on [10,20,30]: max w {c_sat['max_w']:.6f}, ||g|| {c_sat['norm']:.3e} vs "
                      f"{c_mid['norm']:.3e} on [1,2,3]; C on +-1e3: {c_large['exact_zeros']} exact-zero weights")
    ledger.hypothesis("H4b", "Std scaling may amplify small score differences and gradients.", h4b,
                      f"||g|| on [0.001..0.003]: B {b_small['norm']:.3e} vs C {c_small['norm']:.3e}; "
                      f"nearly identical (+-1e-6) max w: B {b_near['max_w']:.4f} vs C {c_near['max_w']:.4f}")

    # Observations that were not pre-registered: generated from the data, only if they occur.
    for name in ("A_global", "B_per_state"):
        if e[(f32, "single asset [1]", name)]["nan"]:
            ledger.observe(f"{name}: single-asset state returns NaN weights (std of 1 element with correction=1).")
        for case in ("constant zero", "constant 0.1"):
            r = g[(f32, case, name)]
            if r["nonfinite"]:
                ledger.observe(f"{name}: '{case}' scores give {r['nonfinite']} non-finite gradient entries "
                               "(std backward at zero spread), although the forward weights are uniform.")
            elif r["norm"] > 1e3:
                ledger.observe(f"{name}: '{case}' scores give a finite but huge gradient norm {r['norm']:.3e} "
                               "(std = 0, so 1/(std + 1e-8) = 1e8), although the forward weights are uniform.")
        near32 = torch.tensor(e[(f32, "nearly identical +-1e-6", name)]["weights"], dtype=torch.float64)
        near64 = torch.tensor(e[(f64, "nearly identical +-1e-6", name)]["weights"], dtype=torch.float64)
        g32 = g[(f32, "nearly identical +-1e-6", name)]
        if max_abs(near32, near64) > 1e-3:
            ledger.observe(f"{name}: for scores differing by 1e-6 the allocation depends on precision "
                           f"(float32 vs float64 max diff {max_abs(near32, near64):.3e}); in float32 the gradient "
                           f"loses shift invariance (sum(g) = {g32['sum']:.3e}, expected ~0).")
        if e[(f32, "nearly identical +-1e-9", name)]["max_w"] < 0.34 < e[(f64, "nearly identical +-1e-9", name)]["max_w"]:
            ledger.observe(f"{name}: differences of 1e-9 vanish in float32 (uniform) but move weights to "
                           f"{e[(f64, 'nearly identical +-1e-9', name)]['max_w']:.3f} in float64.")
    for key, val in cross.items():
        if key[1] == "B_per_state" and val["nonfinite"]:
            ledger.observe(f"B_per_state: in batch {key[0]}, d w[s1] / d s_other has {val['nonfinite']} NaN entries; "
                           "a single constant-score state can put NaN into the whole actor gradient.")
    _observe_std_probes(std_probes, ledger)
    bound = results["test3"]["per_state_max_weight"][10]
    ledger.observe(f"Per-state scaling at temperature 1: largest weight found {bound['numeric']:.4f} for O=10, equal to "
                   f"the analytic one-high-score value {bound['analytic']:.4f} (search result, not a proof); eps > 0 can "
                   "only lower it. select_action (A on one state) behaves the same.")
    ledger.observe(f"Numerical observation, scores with std > 1e-4 only: normalised entropy under B stayed within "
                   f"[{bound['entropy_min'][0]:.3f}, {bound['entropy_max'][0]:.3f}] for O=10 (closest to equal "
                   f"weights: max |w - 1/O| = {bound['entropy_max'][2]:.3f}).")
    nu = [r for r in results["test3"]["near_uniform"]
          if r["O"] == 10 and r["dtype"] == f64 and r["max_dev_uniform"] < 1e-2 and r["distinct"] > 1]
    if nu:
        r = max(nu, key=lambda r: r["sigma"])
        ledger.observe(f"B can produce near-uniform weights from non-constant scores once std <~ eps: O=10, "
                       f"sigma={r['sigma']:g} gives max |w - 1/O| = {r['max_dev_uniform']:.3e}, but with ||g|| = "
                       f"{r['grad_norm']:.3e} (vs ~1e-2 at std ~ 1).")
    sweep = {r["k"]: r for r in results["test3"]["scale_sweep"]}
    ledger.observe(f"B is approximately, not exactly, scale-invariant: max |w(k s) - w(s)| = {sweep[1e-3]['diff_vs_k1']:.3e} "
                   f"at eps/std = {sweep[1e-3]['eps_over_std']:.1e}, {sweep[1e-6]['diff_vs_k1']:.3e} at "
                   f"{sweep[1e-6]['eps_over_std']:.1e}, {sweep[1e-8]['diff_vs_k1']:.3e} at {sweep[1e-8]['eps_over_std']:.1e}.")
    for name in ("A_global", "B_per_state"):
        r10, r1 = g[(f64, "[10, 20, 30]", name)], g[(f64, "[1, 2, 3]", name)]
        ledger.observe(f"{name}: gradients scale as ~1/|s| along proportional scores (||g|| {r1['norm']:.3e} on [1,2,3], "
                       f"{r10['norm']:.3e} on [10,20,30]); g.s = {r1['dot_s']:.1e} on [1,2,3] (C: "
                       f"{g[(f64, '[1, 2, 3]', 'C_unscaled')]['dot_s']:.1e}), so the score scale gets almost no gradient "
                       "signal while std >> eps.")
    mismatch = results["test1c_call_sites"]["batch_vs_per_state"]["A_production"]
    ledger.observe(f"Production agent: the same scores give different weights in update() than in select_action() "
                   f"(max diff {max(mismatch):.3e} for the critic target / actor loss).")


def print_summary(ledger, env_info):
    section("SUMMARY")
    print("Invariant checks (a FAIL means the harness or an assumption is wrong, not a hypothesis result):")
    for c in ledger.invariants:
        print(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['name']}" + (f" - {c['detail']}" if c["detail"] else ""))
    print("\nPre-registered hypotheses (results for the tested inputs only):")
    for h in ledger.hypotheses:
        print(f"  {h['id']}: {'SUPPORTED' if h['supported'] else 'NOT SUPPORTED'} - {h['statement']}")
        print(f"       evidence: {h['evidence']}")
    print("\nObservations not covered by a hypothesis:")
    for o in ledger.observations:
        print(f"  - {o}")
    print()


def environment_info(prod_info):
    try:
        commit = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    return {
        "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
        "platform": platform.platform(), "git_commit": commit, "device": "cpu",
        "script_sha256_16": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch_threads": torch.get_num_threads(), "production": prod_info,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--json", type=Path, help="also write machine-readable results to this path")
    args = parser.parse_args()

    torch.set_default_device("cpu")
    torch.set_num_threads(1)  # fixed reduction order for reproducible float results
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)

    ns, prod_info = load_production()
    info = environment_info(prod_info)
    section("INVESTIGATION 1 - actor score transformation")
    print(f"Python {info['python']} | torch {info['torch']} | numpy {info['numpy']} | CPU, 1 thread")
    print(f"Repository commit {info['git_commit']} | script sha256[:16] {info['script_sha256_16']} | {info['platform']}")
    print(f"TD3 notebook cells {prod_info['td3_cells']} sha256[:16] {prod_info['cell_sha256_16']}")
    print(f"max_long={prod_info['max_long']} max_short={prod_info['max_short']} (from environment cell text)")
    print(f"DDPG get_action identical to TD3: {prod_info['ddpg_get_action_identical']}")
    print("Production get_action (default temperature=1, noise_std=0 used throughout):")
    print("    " + prod_info["get_action_source"].replace("\n", "\n    "))
    print("std correction: installed default correction=1 (Bessel); single-element std is NaN.\n")

    prod = ns["get_action"]
    transforms = {"A_production": lambda s: prod(s), **CANDIDATES}

    ledger, results = Ledger(), {"environment": info}
    test0_baseline_fidelity(transforms, ledger)
    test1_batch_independence(transforms, ledger, results)
    test1b_actor_network(ns, transforms, ledger, results)
    test1c_call_sites(ns, transforms, ledger, results)
    test2_feasibility(transforms, ledger, results)
    test3_expressiveness(CANDIDATES, ledger, results)
    edge = test4_numerical(CANDIDATES, ledger, results)
    std_probes = test4b_std_overflow(ledger, results)
    grads, cross = test5_gradients(CANDIDATES, ledger, results)
    evaluate(results, edge, grads, cross, ledger, std_probes)

    try:
        json_text, json_error = strict_json_dumps(results), ""
    except (TypeError, ValueError) as exc:
        json_text, json_error = None, str(exc)
    ledger.invariant("Results serialise to strict JSON (allow_nan=False, strict re-parse)", json_text is not None,
                     json_error or "non-finite floats encoded as \"NaN\" / \"Infinity\" / \"-Infinity\"")
    print_summary(ledger, info)

    if args.json and json_text is not None:
        results.update(invariants=ledger.invariants, hypotheses=ledger.hypotheses, observations=ledger.observations)
        args.json.write_text(strict_json_dumps(results), encoding="utf-8")
        print(f"JSON written to {args.json}")
    return 0 if all(c["passed"] for c in ledger.invariants) else 1


if __name__ == "__main__":
    sys.exit(main())
