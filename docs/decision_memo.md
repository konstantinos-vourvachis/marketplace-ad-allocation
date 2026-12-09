# Decision memo: external ads vs internal promotions vs organic in the feed

*All figures are from a seeded simulation of a fictional marketplace. They are not observed business results.*

**Decision.** For each eligible feed opportunity choose a paid external ad, an internal service promotion, or the organic result, to maximise net contribution per 1,000 opportunities subject to a user-experience guardrail (early exits at most +10% over organic-only, a business target) and daily campaign budgets.

**Recommendation: run the learned policy as a guarded A/B test against the heuristic.** The simulated gain is real relative to its noise, but it is simulated: confirm it online before any rollout.

**Evidence** (20 independent evaluation seeds, same traffic and random draws for every policy, paired differences):

- The learned ridge policy beats the heuristic by +1.14 [+1.10, +1.18] EUR per 1,000 opportunities (95% CI excludes 0).
- Net contribution per 1,000 opportunities: organic-only 48.02 EUR; heuristic 48.21; learned 49.35. The organic marketplace margin dominates the base: the learned policy adds +2.8% over organic-only, so absolute differences between policies are small.
- Guardrail: learned policy inside the guardrail in 20/20 seeds (exits +7.5% vs organic); heuristic 20/20 (+2.0%).
- Complexity: gradient boosting minus ridge = +0.15 EUR per 1,000 (95% CI +0.11 to +0.19), so gradient boosting pays off here. The structured ridge (promotion margin + retained organic margin) vs a direct per-arm ridge on net: -0.30 (-0.36 to -0.23).
- The three popular metrics answer different questions: a click maximiser reaches 22.0 clicks per 1,000 (organic: 0) but +20% exits; a receipts maximiser earns 2.00 EUR of ad receipts per 1,000 but +22% exits and cannibalises 24 EUR of GMV per 1,000; GMV is highest with no ads at all (1227 EUR per 1,000). Only net contribution under the guardrail ranks policies by what the business keeps.

**Off-policy check.** On held-out randomized logs the doubly robust CI covered the known simulator value for 7/9 policies (net) and 41/45 policy-metric pairs overall. Row-wise estimates assume every chosen ad can be served; budget depletion changes realized net by -2.28 EUR per 1,000 for the receipts maximiser, which logs cannot reveal.

**Assumption sweeps.** The preferred paid action type changes inside the tested range: at service-margin x1 the best paid type flips between partner-price x0.75 and x1; at service-margin x1.5 the best paid type flips between partner-price x1 and x1.25; at service-margin x2 the best paid type flips between partner-price x1.25 and x1.5. The learned policy's modal paid action also changes across the grid.

**Failure case.** With few logged days the learned ridge policy falls below the benchmark it is meant to beat (train days: 2; see results/failure_learning_curve.csv).

**Main risks.** (1) Everything rests on simulator assumptions (click, cannibalization, exit effects); real exit harm and long-run value are unmeasured. (2) Offline estimates have thin overlap for rarely logged ads. (3) The guardrail threshold is a business choice, not a result. (4) Test-period shift (holiday-like demand) was deliberately included and is not fully modelled.

**Next step.** Collect a small randomized exploration slice in production with the same logging fields (eligibility, action, propensity) and re-run this benchmark on it before trusting any number here.
