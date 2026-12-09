# Limitations and data caveats

1. **Synthetic world.** All effects (click-through, cannibalization, exit harm, margins) are assumptions chosen by the author
   before running any policy. A policy that does well here is not shown to do well on a real marketplace; the benchmark checks
   the *method*, not the world.
2. **Exit harm is measured but unpriced.** `early_exit` is a harm indicator, not money. Real exits also lose future sessions and
   long-run retention; none of that is simulated. The guardrail (+10% over organic-only) is a business target, not a derived value.
3. **Slot-level attribution.** Each opportunity gets an independent, 24h-attributed organic purchase probability. Summing these over a
   session approximates, but does not exactly equal, a visitor's purchases. Opportunities share only visitor-level latent traits.
4. **No dynamic session state.** Session signals (depth, dwell) are exogenous to the policy; actions do not change the number of later
   opportunities in a session and there is no ad fatigue across opportunities. Real systems have both.
5. **Fixed user behaviour under what-if economics.** The partner-price and service-margin sweeps re-price events; clicks do not
   change when a partner pays more.
6. **Budgets are slack for guardrail-compliant policies** at the configured 30%-of-full-delivery level; the budget-tightness sweep is the
   scenario where pacing matters.
7. **Exploration logs ignore budgets.** The logged receipts are uncapped; capping is applied in the sequential simulator only.
8. **Overlap.** The logging policy gives every eligible arm at least 10%/n_eligible, but arms in rare contexts (a new campaign, small
   markets) have few matched rows for deterministic target policies; ESS and maximum weights are reported.
9. **Only a single exploration dataset** is used for the offline evaluation (one realization). Coverage statements ("CI covers truth") are
   therefore counts over policies/metrics, not frequentist coverage.
10. **Compute.** The sequential evaluation is Python-level and sequential per seed; 20 seeds use `n_jobs` processes.

## Development note (what was and was not changed after looking at results)

The full pipeline was run end to end more than once during development, so the test period is **not a pristine hold-out in the strict sense**:
it was looked at while debugging. Two estimation-procedure changes were made after looking, and the reported numbers come from a final full
run of the committed code:

1. The guardrail feasibility check (exit price lambda, heuristic parameters) uses the paired doubly robust difference to organic-only and its
   clustered SE instead of the SE of the policy's own exit level, because the validation frontier showed the latter selecting an implausible lambda.
2. The exit-risk model was restructured from independent per-arm logistic models to `exit_0(x) + uplift_a(x)` (organic baseline plus a strongly
   regularized per-arm residual), because the first full run's data-volume experiment showed policies at the maximum exit price still raising exits by
   16-24% - noise in separately fitted per-arm exit models swamped the arm differences. The first full run's numbers were discarded.

The simulator, the economic assumptions, the budgets, the guardrail target and the evaluation protocol were not changed in response to any result.
