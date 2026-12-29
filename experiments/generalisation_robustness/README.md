# Study 1: generalisation and robustness

Trains DDPG, TD3 and SAC on historical and permuted synthetic data (seeds 0, 1, 2: 18 runs), then evaluates the saved policies on
**training (2016-2021) and validation (2022-2023) data only**. No team file is edited.

| Read | For |
|---|---|
| [GUIDE.md](GUIDE.md) | step-by-step execution on Colab or a local machine |
| [REPORT.md](REPORT.md) | how the pipeline works, findings, design decisions, runtime, open questions |
| [STUDY2_PROPOSAL.md](STUDY2_PROPOSAL.md) | the next study: documented, not implemented |
| [AI_USE_LOG.md](AI_USE_LOG.md) | AI-assistance record |

## Files

| File | Role |
|---|---|
| `study1_colab.ipynb` | the guide as a notebook |
| `__main__.py` | commands |
| `protocol.py` | every setting with its status (confirmed, assumed, UNRESOLVED) and the 18-run matrix |
| `study.py` | reference gate, sequential runner, consistency checks, combined analysis |
| `training.py`, `agents.py`, `episode.py` | training loop, checkpoints and resumption, one episode with broker accounting |
| `evaluation.py`, `benchmarks.py`, `metrics.py`, `analysis.py`, `plots.py` | evaluation of frozen policies |
| `data.py`, `snapshot.py` | frozen price snapshot, final-test guard, download |
| `notebook_env.py` | **team code**, verbatim from mainPipeline.ipynb cell 7, hash-checked by a test |
| `surrogate.py`, `synthetic_audit.py`, `legacy.py`, `tests/` | fake prices for testing, audit of the synthetic paths, check against EXP-009B, tests |

## Output of one run (`STUDY/runs/<run_id>/`)

| File | Content |
|---|---|
| `run.json`, `complete.json` | settings and their origin, data and code hashes, versions, every session; completion record |
| `epochs.csv` | per epoch: reward, net return, turnover, cost, epsilon, sampled paths, time |
| `policies/epoch_000.pt` ... `epoch_048.pt` | initial policy, then the policy after every epoch |
| `final_state.pt` | trained actor, critics and optimisers (`resume.pt` exists only while a run is unfinished) |
| `evaluation/epoch_048/` | `summary`, `gap`, `adaptation`, `static_mean`, `costs`, `frequency`, `regimes`, `daily`, `weights` (daily proposed and executed) |
| `figures/` | learning, wealth, gap, costs, frequency, regimes, weights |

`STUDY/analysis/` holds the combined tables across seeds and six report figures.
