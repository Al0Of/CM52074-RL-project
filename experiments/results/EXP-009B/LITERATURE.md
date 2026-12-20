# EXP-009B literature synthesis

Written before any EXP-009B training. EXP-009's `LITERATURE.md` covers SAC (Haarnoja et
al. 2018a, 2018b), implicit reparameterisation (Figurnov et al. 2018), Dirichlet portfolio
policies (André and Coqueret 2020) and the PyTorch distributions. That synthesis is
retained, not repeated.

## Kruthof and Müller (2025), "Can deep reinforcement learning beat 1/N?"

Finance Research Letters 75, DOI 10.1016/j.frl.2025.106866. **Source limitation:** the
publisher's full text was not accessible (ScienceDirect returned HTTP 403, and no open copy
was found). Only the bibliographic record and abstract on IDEAS/RePEc were read
(https://ideas.repec.org/a/eee/finlet/v75y2025ics154461232500131x.html). Everything below is
from the abstract. The data, budgets, action parameterisation and statistical tests are
unknown to us, and nothing here should be cited as more than the abstract states.

What the abstract reports:

- SAC was evaluated across seven equity datasets, spanning over 300 years of out-of-sample
  data.
- SAC "demonstrates market timing potential", but "does not systematically outperform a 1/N
  benchmark in a frictionless setting".
- SAC's high turnover gives negative net returns under modest transaction costs (0.1%),
  while 1/N and lower-turnover strategies remain robust.
- Distribution-based and tail-risk measures show no consistent SAC advantage.
- The authors call for cost-aware DRL methods and robust validation protocols.

Relation to our results:

1. **Turnover and costs.** Our historical SAC pilot showed the same mechanism, at a cost
   level ten times higher (1% quoted spread, of which half is paid, plus 2 bp). SAC traded
   heavily (505 per validation period), and execution costs dominated the losses. Our
   costs were in the training reward as well as at evaluation; whether theirs were is
   unknown.
2. **1/N.** In every historical experiment so far, equal rebalancing (+.088 log wealth) and
   the untrained near-uniform actor (+.089) beat every trained policy. That agrees with the
   abstract's conclusion, but on one market path and with far fewer interactions.
3. **What does not transfer.** Their study is much larger (seven datasets, about 300 years
   out of sample), and probably uses a different policy class and training budget. Their
   result says nothing about whether longer training on our single development history
   improves our agents. EXP-009B answers that narrower question on our own data, and cannot
   speak to generalisation.
4. **Implication for EXP-009B.** Beating our matched untrained actor, or the very poor
   5000-step baselines, is not evidence of financial usefulness. Each 20,000-interaction
   policy must also beat equal rebalancing and buy-and-hold net of costs (protocol, H4 and
   decision rule).

## Reliable deep-RL evaluation

- **Henderson et al. (2018), "Deep Reinforcement Learning that Matters"** (AAAI;
  arXiv:1709.06560, abstract read). Non-determinism in environments, combined with variance
  intrinsic to the methods, makes reported results hard to interpret. Without significance
  metrics and standardised reporting, it is difficult to tell whether improvements are
  meaningful. Our three seeds share one market history, so seed variance captures only
  algorithmic randomness, not market variation.
- **Agarwal et al. (2021), "Deep RL at the Edge of the Statistical Precipice"** (NeurIPS;
  arXiv:2108.13264, abstract read). Report interval estimates of aggregate performance,
  performance profiles and robust aggregates such as the interquartile mean, rather than
  point estimates from few runs. With three runs per configuration, interval estimates are
  extremely wide and an interquartile mean is undefined in any useful sense. EXP-009B
  therefore reports every seed, paired differences, means, and minimum and maximum. It
  makes no significance claims, and calls a result consistent only when it holds in a
  stated number of seeds.

## SAC elements relevant to longer training

- **Soft values.** The soft Q-function includes future entropy bonuses (Haarnoja et al.
  2018b), so its contrasts between actions are not net financial contrasts. Comparing it
  with realised 20-close net returns is an economic-return ranking diagnostic, not soft-Q
  error. Entropy bonuses along continuation paths can differ between candidate actions
  (EXP-009 qualification 4).
- **Temperature.** Automatic temperature adjustment keeps entropy near its target, so
  longer training does not anneal exploration by itself. In EXP-009 the temperature first
  fell and then rose once the mean concentrated.
- **Replay capacity.** At 10,000, replay holds only the most recent 10,000 interactions.
  After 20,000 interactions, the earliest experience has been discarded.

## Repeated interactions are not new observations

The training split holds 1,508 sessions, and each training episode is one pass of 1,494
decisions. 5000 interactions is about 3.3 passes and 20,000 about 13.4 passes over the same
market history. Extra interactions add exploration of different actions and states on
the same prices, not new market information. That is why EXP-009B evaluates frozen
checkpoints on the training period as well as on validation (H5).
