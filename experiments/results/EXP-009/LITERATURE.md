# EXP-009 literature synthesis: maximum-entropy RL on the simplex

## Sources and what was read

| Source | Read | Notes |
|---|---|---|
| Haarnoja, Zhou, Abbeel and Levine (2018a), *Soft Actor-Critic*, ICML, PMLR 80 | PMLR PDF text (pdftotext); arXiv 1801.01290 HTML for Sections 3-4 and Algorithm 1 | Quotes below were checked against the PDF text. |
| Haarnoja et al. (2018b), *Soft Actor-Critic Algorithms and Applications*, arXiv 1812.05905 | arXiv HTML (v2) and the PDF text, including Appendix D Table 1 | Table 1 values were read from the PDF. |
| Figurnov, Mohamed and Mnih (2018), *Implicit Reparameterization Gradients*, NeurIPS | arXiv HTML. Verbatim to about Section 4.1, model summary after that. | Appendix figures were not verified. |
| André and Coqueret (2020/2021), *Dirichlet Policies for Reinforced Factor Portfolios*, arXiv 2011.05381 | Full arXiv PDF text (v3) | Quotes checked against the PDF text. |
| PyTorch 2.10 `torch.distributions` | Official documentation (2.14) via Context7, plus source inspection of the pinned 2.10.0+cpu build | See the implementation notes below. |

## Maximum-entropy RL and soft values

SAC maximises sum_t E[r(s_t, a_t) + alpha H(pi(.|s_t))] (2018b, Eq. 1). The conventional
objective is recovered as alpha goes to 0.

The soft Bellman operator is T^pi Q(s,a) = r + gamma E[V(s')], with
V(s) = E_{a~pi}[Q(s,a) - alpha log pi(a|s)] (2018b, Eqs. 2-3). Soft Q-values therefore
include discounted future entropy bonuses. They are not expected task returns. The 2018a
paper says so for its own curves: the training curves show "the sum of rewards, which is
different from the objective optimized by SAC". In this study, Q estimates are compared
with net financial returns only through rankings across actions at one state. A future
entropy bonus that is roughly constant across those actions cancels in a ranking. Soft
return references (net return plus discounted policy entropy) are reported separately.

**Stochastic policy and deterministic evaluation.** SAC learns a stochastic policy. For
evaluation, 2018a "approximate[s] the maximum a posteriori action by choosing the mean of
the policy distribution". This is a heuristic. The mean is not claimed to optimise the
entropy-regularised objective, and for a Dirichlet the mean and the mode differ. This study
reports the mean (primary) and seeded samples (secondary) separately.

**Algorithm.** The 2018b version drops the separate value network: "we introduced an
additional function approximator for the value function, but later found it to be
unnecessary" (footnote 1). It trains two soft Q-functions independently, uses their minimum
in the critic target and the policy gradient, and Polyak-averages the target critics
(tau .005, interval 1). The policy is optimised by reparameterisation:
J_pi = E[alpha log pi(f(eps; s)|s) - Q(s, f(eps; s))] (Eqs. 7-9).

**Automatic temperature.** SAC maximises return subject to E[-log pi] >= H for all t
(Eq. 11). Dual gradient descent gives J(alpha) = E[-alpha log pi - alpha H] (Eq. 18). So
alpha rises when the policy's entropy is below H and falls when it is above. The authors
note that "for fully observed MDPs, the policy that optimizes the expected return is
deterministic, so we expect this constraint to usually be tight". In other words, the
target entropy, not the reward, largely fixes how random the learned policy stays.

Table 1 of 2018b lists Adam, learning rate 3e-4, gamma .99, replay 1e6, two hidden layers of
256 units, minibatch 256, tau .005 and one gradient step, with entropy target "-dim(A)
(e.g., -6 for HalfCheetah-v1)". That heuristic applies to tanh-squashed Gaussians on boxes
of dimension dim(A). On a simplex, differential entropy has a different scale and depends on
N and on the mean allocation. For N = 10, the symmetric Dirichlet with total concentration
999 has entropy -29.85, against -10 from the heuristic. The heuristic is therefore not
transferable, and the target was derived from exploration displacement instead
(calib009.py). The 2018a paper also reports that SAC "is particularly sensitive to the
scaling of the reward signal, because it serves the role of the temperature". The initial
temperature here is therefore tied to the reward scale through the broker's execution cost
of exploration noise, not taken from benchmark defaults.

## Reparameterised simplex distributions

Figurnov et al. (2018) differentiate a sample with respect to distribution parameters
through its standardisation function: grad_phi z = -grad_phi F(z|phi) / q(z|phi)
(Section 3, Eq. 8). For the Gamma shape, the CDF derivative is computed numerically by
forward-mode differentiation of the CDF routine. Dirichlet samples are normalised Gamma
draws, so their gradients follow from the Gamma case. Their Table 2 reports
autodifferentiation as more accurate and faster than the closed-form approximation of
Jankowiak and Obermeyer (2018), which they cite as PyTorch's implementation at the time.

**Implementation notes for the pinned build.** In PyTorch 2.10.0+cpu, `Dirichlet.has_rsample`
is true and `Dirichlet.rsample` calls `_Dirichlet.apply`. Its backward pass uses
`torch._dirichlet_grad`, a pathwise (implicit) gradient through the Gamma CDF. That rsample
accepts no generator. `scripts/dirichlet.py` therefore wraps `torch._sample_dirichlet`
(which does accept one) in an autograd function that reuses PyTorch's own
`_Dirichlet_backward`. A Monte Carlo test confirms that the average pathwise gradient of c·w
matches the exact gradient of c·E[w] to within 3e-3. Densities and entropies are the
Dirichlet's own, matching `torch.distributions.Dirichlet` to float64 precision. No Gaussian
logits are transformed, so no change-of-variables correction is needed.

## Dirichlet portfolio policies and the pull to 1/N

André and Coqueret map firm characteristics to Dirichlet concentration parameters, linearly
(F1) or exponentially (F2). They train with REINFORCE on monthly data for 100 US stocks. For
F1 they show E[w_{t,n}] = 1/N + w~_{t,n} with sum_n w~ = 0 (Eq. 12). The policy is therefore
"targeting an investment in the Equally Weighted portfolio and a long-short portfolio", and
"if the RL algorithm is unable to find a long-short portfolio that improves the return of the
Equally Weighted portfolio, then it will fall back on the latter".

Empirically, "RL-based portfolios are very close to the equally-weighted (1/N) allocation"
(abstract) and "allocate almost uniformly across assets, except after major market crashes".
Average monthly returns lie between 1.08% and 1.2%, against 1.14% for 1/N, and t-tests give
p-values of 0.82 to 0.998. Turnover is about 9-10% per month. A reward corrected for
transaction costs gave results that "were disappointing". The authors attribute the
behaviour mainly to the data: characteristics are weakly and unstably priced, and 1/N is
optimal under high ambiguity (Section 5).

## Relevance to this study, and what differs

- **Equal weights as an attractor.** Two parts of our design pull towards 1/N. First, the
  initial actor is near uniform: the attention actor's initial scores are almost equal.
  Second, the Dirichlet entropy at fixed concentration is highest at the uniform mean. The
  calibration shows it falls from -29.85 to -31.71 when one asset takes half the weight
  (N = 10, kappa 999). The temperature term therefore acts partly as a concentration
  penalty. EXP-008B found that an explicit concentration penalty at the original
  coefficient produced equal weights. Without a reliable critic signal, SAC may therefore
  fall back to 1/N as André and Coqueret observed. The 2x2 analysis must separate this from
  genuine diversification. EXP-008B's static-copy screen is extended here with distance
  from 1/N and executed changes.
- **Differences from André and Coqueret.**
  - We use off-policy actor-critic with twin soft Q critics, not Monte Carlo REINFORCE.
  - Our actions go through a one-step execution queue, a 2% threshold and a 1% quoted
    spread at daily frequency over ten assets. Theirs are monthly, with costs evaluated ex
    post.
  - Our mean comes from a neural attention network over price windows and holdings, with
    total concentration as a separate learned scalar. Their concentration parameters are
    linear or exponential in characteristics.
  - We test learning first on generated tasks with a known feasible reference.
- **What SAC does not change.** Maximum entropy changes exploration and the policy update.
  It does not change how the critic learns the delayed, cost-dominated action effects that
  made TD3's action rankings unreliable (EXP-005 to EXP-007). Twin-critic minimum targets
  are shared with TD3. The reparameterised actor gradient still flows through
  dQ/da. Any improvement must therefore show up in signal response on the generated levels
  and in critic action discrimination, not only in wealth.
