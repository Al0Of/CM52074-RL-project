# EXP-011 | frozen design, primary runs not started

Recorded after correctness and fixed-input diagnostics, before any primary outcomes. No outcome-based tuning. The fallback below is a proposal only.

H1 replacement broadens coverage. H2 decay improves exploitation while retaining exploration. H3 broader replay improves action ranking and net performance. H4 diversity raises responsiveness and may raise costs. H5 exploratory or frozen train gains can fail on validation.

## Controls
Use 51ef0bf EXP-007 D settings for all arms. CPU, one thread per worker, two workers maximum. Seeds 0,1,2 matched for network initialization and replay sampling. Recreate each agent separately. Original two attention layers, original observation plus pending vector, softmax temperature 1, two critics, actor/critic rates .0001/.001, gamma .99, tau .005, target Gaussian score SD .2 clipped at .5, delay 2. FIFO 10000, batch 64, update every step starting at 64, 19937 critic and 9968 actor/target updates. No common random warm-up. Include first 63 behaviour decisions. Truncations bootstrap. Stop at 20000 per run.

Use diagnose.development prefix only and EXP-007 broker, assets and costs (METHODS). A Gaussian SD .1 before softmax. B full replacement with probability .7419025137871968, arithmetic mean over the 20000 decisions. C and D p(t)=max(.01,.95^floor(t/1494)), zero-based. Decay after each completed training episode. D alone subtracts .1 times mean pairwise TV. Independent Bernoulli and portfolio streams aligned by step. Contrast B-A (scale plus distribution), C-B (schedule), D-C (loss). No extrapolation to the floor, p still .5133 at the end.

## Readouts
At 0/1000/3000/5000/10000/15000/20000 freeze models in evaluation mode, no noise or RNG consumption by training streams. Replay the full chronological train and validation separately from cash. Include matched step zero, independent seeded uniform Dirichlet every day, equal rebalance and equal purchase once then suppress trading via execution.install hold mode and verify constant quantities. Compare final paired validation log wealth and trapezoidal time-average over checkpoints. Retain each seed and mean, no best selection or significance claims.

Record sum of clipped scaled daily log returns and 252 times mean per step separately for exploratory and frozen runs. Report final NLV, simple cumulative return, daily simple return sample SD times sqrt(252), zero-rate Sharpe sqrt(252)*mean/SD (undefined at zero SD), peak-to-trough drawdown including initial cash, gross executed notional/pretrade wealth summed, spread and commissions, execution loss. Record wall time, counts and EXP-007 common-history Q1 pair ranking against its counterfactual returns at final weights.

Per 1000 decisions and final replay sample (all retained actions), use fixed011 common map, counts, occupied cells, natural log entropy, non-overlapping paired TV, clean-to-submitted TV, replacement rate, HHI, clean saturation. Compare holdings and pending separately. Match dates across epochs and measure within-date TV, then evaluate frozen clean actors with identical pending equal weights over distinct dates to separate market sensitivity. Report consecutive clean TV and longest same dominant asset streak at >=.95. Market dates are exogenous.

## Gates
Require zero accounting or simplex failures. Require positive paired mean final log wealth difference and strict wins on at least two seeds separately against A, random and matched untrained, and positive mean curve difference against A. Show both passive comparators separately. Reject if higher turnover and execution loss than A on average, or if saturation (clean max >=.99) rises >5 percentage points on average or >15 for any seed vs A on train or validation. Reject any seed with effective count (sum risky weights)^2 / risky HHI <=1.25 for >=80% invested validation closes or 60 consecutive invested closes, or >=95% cash for 60 closes. Reject any seed with mean clean TV to equal <.05 and >=95% successive moves <.01, one asset >=.95 on >=95% days, or mean fixed-pending between-date TV <.01. Require positive mean ranking gain over A for a critic improvement claim.

H1 needs higher replay entropy and paired TV in >=2 seeds. H2 needs C above B on final and curve in >=2 seeds with lower late displacement. H3 requires H1 plus ranking and improvement gates. H4 compare paired responsiveness and costs separately in >=2 seeds. H5 inspect paired sign reversals for frozen train versus validation gains. No causal mediation inference.

## Budget fallback
If revisited separately, retain all arms and seeds at 5000 steps, checkpoints through 5000 only, recompute B over 5000 and re-freeze first. Four epochs including a partial one, so weak annealing contrast. This cuts training by 75%. No additional runs authorised by this document.
