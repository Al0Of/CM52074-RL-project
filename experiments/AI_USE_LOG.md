# AI-assistance record, Study 2

Input for the coursework Generative AI Use Declaration. Check it against the module's rules.

| Date | Tool | What the AI did | Verification performed |
|---|---|---|---|
| 29 Dec 2026 | Claude (Opus 5.6) | Reviewed the new main and Arvin snapshots; audited Study 1's state, timing and broker code | file comparison; short scripts that print actual timing |
| 29 Dec 2026 | Claude (Opus 5.6) | Wrote all code, tests, the notebook and the documents in this folder | 36 automated tests; two surrogate rehearsals; hash comparison of existing files |
| 29 Dec 2026 | Claude (Opus 5.6) | Proposed: details of the high-risk branch, the matched and random controls, the borrowing limit, holdings after the pending order, the bootstrap, the success criteria | awaiting Aya's review and approval |
| 29 Dec 2026 | Claude (Opus 5.6) | Version 2: reviewed Vivek's EXP-012; implemented Aya's seven refinements; proposed `min_active_days` = 20, the verdict categories and the 2 x 2 layout | 45 automated tests; new surrogate rehearsals; hash comparison. Vivek's code was read and tested, not copied or changed |
| 30 Dec 2026 | Claude (Opus 5.6) | Version 2.1: corrected its own bootstrap Sharpe, which ignored Study 1's minimum volatility, and its verdict, which could read an undefined value as negative. Aya identified both problems | 4 new regression tests, which fail on the old code; 49 tests in total |

**Aya's refinements (version 2):** the risk-only ablation; matched individual agents; separating estimated from realised borrowing; training-frequency random days with 20 draws; measuring real activity and treating rare activity as inconclusive;
the primary configuration and its justification; the order of the criteria.

**From Aya's specification:** the research question and hypotheses; the principle that not trading can be risky; the four conditions and both ensemble types; the disagreement and risk formulas;
the fixed-frequency and constant-step controls; the candidate parameter values; data separation; the approval stages.

No real-data result was produced. No existing file was modified.

## To be completed by Aya
- Settings I approved or changed, and why:
- Code I read, tested or modified myself:
- AI suggestions I rejected, and why:
- What I learned, and what I would do differently:
