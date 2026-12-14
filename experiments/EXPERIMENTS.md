# Experiments

Record experiments when they are conducted, including unsuccessful runs where informative. Use the structure below consistently. Store actual results and figures in `experiments/results/` when available, and link to them from the corresponding entry. Keep final-test evaluation separate from development and validation.

## Planned experiments

The following is an example of the proposed format, not an experiment that has been run or a finalised plan.

### Experiment 01 — Effect of delayed policy updates

**Research question:** Does delaying actor updates improve TD3's learning stability?

**Hypothesis:** Updating the actor less frequently allows the critic to develop more reliable value estimates.

**Method:** Compare the twin-critic baseline against a variant with delayed policy updates, keeping other parameters constant.

**Configuration:** Record dataset version, split, random seeds, learning rates, training steps, policy update frequency, code version and other settings needed to reproduce the comparison.

**Results:** Pending.

**Comparison:** Pending.

**Interpretation:** Pending.

**Limitations and unexpected behaviour:** Pending.

**Conclusion and next steps:** Pending.

## Completed experiments

No new experiments have been conducted for this record. Historical notebook outputs require provenance and controlled evaluation before they can support a comparison.
