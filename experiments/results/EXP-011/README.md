# EXP-011 | Checking a new way to explore

> **In simple words**
>
> - **Question:** Does Chris's new way of exploring try more kinds of portfolio?
> - **What we found:** It reached all 100 cells of our portfolio map, against 22 to 24 for the usual method. This was almost certain, because the map was built from the same kind of random portfolios.
> - **What it means:** The new method makes bigger, more varied changes. Whether it helps learning is unknown, because no full training run was started.

## 1. Problem

**Closed as an implementation audit and controlled sampling investigation.** The original protocol and budget stop stand. No reduced run is planned. The recorded suite had 268 passes and 289 warnings. See [integration note](CHRIS.md) and [test record](checks.txt).

Can changing how TD3 explores feasible portfolios help it learn actions that generalise after costs?

## 2. Motivation

Previous agents often concentrated or traded heavily. A local score perturbation may sample nearly identical portfolios, especially once the actor saturates. Chris Pitcher's reported training and synthetic improvements have not been independently replicated.

## 3. Intervention

Chris introduced Dirichlet replacement, SOM visualisation, actor diversity and synthetic trajectories. Ablaye's EXP-011 isolates the changes on the validated Area 3 TD3-logit architecture and checks the notebook integration. Compare Gaussian exploration (A), constant replacement (B), decay (C) and decay with actor diversity (D). See [frozen design](PROTOCOL.md), [implementation audit](METHODS.md), [literature](LITERATURE.md) and [reproduction](REPRODUCE.md).

## 4. Main results

**Budget stop after correctness checks. Zero of twelve primary runs launched.** Each arm completed 96 historical smoke steps at seed 0, with 33 critic and 16 actor/target updates. The newer notebook passed an unsupported config argument. The existing standard deviation setter left replacement probability unchanged. Direct probability assignments worked.

Separate sampler diagnostic with fixed equal logits, 20000 draws per arm per seed and a shared map. Ranges across seeds 0, 1 and 2 follow.

| Arm | Random replacement | Cells of 100 | Entropy, nats | Mean TV from equal |
|---|---:|---:|---:|---:|
| A | 0% | 22-24 | 1.71-1.73 | .038 |
| B | 74.38-74.55% | 100 | 3.89-3.90 | .259-.260 |
| C, D | 74.22-74.34% | 100 | 3.89-3.90 | .259-.260 |

[Per-seed diagnostics](fixed.csv) and [cell counts](counts.csv). Gaussian noise was applied on every A draw. C and D coincide without optimisation. TV means half the sum of absolute asset-weight differences.

![Report figure](report.png)

Colour shows the fraction of draws per cell averaged across seeds. White means no visits. Headings give per-seed occupancy.

## 5. What we learned

**Report-ready summary.** To test whether local score noise limits portfolio exploration, we compared Gaussian perturbations with Chris Pitcher’s uniform Dirichlet replacement using his self-organising map (SOM) approach. With fixed equal actor logits and 20,000 draws per seed across three seeds, constant replacement visited all 100 shared SOM cells versus 22–24 for Gaussian noise. Mean displacement from equal weights rose from 3.8% to 26.0% of portfolio mass. Replacement changes both exploration geometry and magnitude. Visiting every cell does not prove complete coverage of the continuous simplex or improved learning.

H1 has supporting evidence only at this fixed input. H1 in replay and H2-H5 remain unresolved. There are no primary learning curves, financial benchmark comparisons, validation results, turnover or trained concentration plots. No risk penalty was added. Diversification and measured risk alone do not establish risk-aware optimisation.

## 6. Next decision

Keep Area 3 closed and retain validated TD3-logit A as a reference alongside equal rebalancing, genuine buy-and-hold, matched untrained and random policies. No final agent was selected. TD3-logit is a reference baseline only. Before any group test, agree the evaluation protocol and cost assumptions, resolve the notebook API mismatch, obtain generator provenance and reserve the holdout for the agreed final comparison. Prioritise the seven-page report, video, integration and submission checks. No further training scheduled.

## 7. Review qualifications (independent audit, 29 December 2026)

Added after review. Sections 1–6, the frozen protocol and all result files are unchanged.

1. **The map favours arm B by construction.** The shared SOM was fitted to 10,000 draws from the uniform Dirichlet(1) distribution, which is the distribution arm B samples when it replaces an action. Every one of the 100 cells received at least 43 of the 10,000 fitting points. An independent check with 200,000 fresh Dirichlet(1) draws puts at least 0.49% of the Dirichlet(1) mass in every cell. With about 14,900 replaced draws per seed, the probability that any cell stays empty is below 5 × 10⁻³². Full occupancy by B was therefore **observed, but practically certain given the construction**. It is not independent evidence of better coverage. Occupancy compares the spread of the samplers on this map, not unbiased coverage of the simplex.
2. **A and B differ in more than one respect.** Arm A perturbs every draw with Gaussian logit noise (SD .1) around equal weights. Arm B differs in three ways at once:
   - distribution: uniform Dirichlet samples instead of logit noise;
   - magnitude: mean TV from equal weights .26 instead of .038;
   - replacement behaviour: about 74% of draws are replaced, and the remaining 26% are **exactly** equal weights with no noise.
   The B−A contrast cannot be attributed to geometry alone. Arms C and D share B's sampler and coincide at fixed input because the diversity term needs optimisation.
3. **The report figure averages across seeds.** `report.png` colours each cell by the fraction of draws in that cell, averaged over seeds 0–2.
   - A cell visited in any seed is coloured. For arm A the figure therefore shows 26 coloured cells (the union across seeds), while each seed occupies 22, 24 or 22 cells. Only 20 cells are shared by all three seeds.
   - Per-seed counts are kept in `counts.csv` and per-seed summaries in `fixed.csv`.
   - About 40% of every A seed's draws fall in the single cell containing equal weights.

Classification unchanged: an implementation audit and fixed-input sampling diagnostic. There are no trained-policy, annealing-effectiveness or financial results.
