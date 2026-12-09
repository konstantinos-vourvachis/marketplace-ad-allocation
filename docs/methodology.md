# Method

## Pipeline

1. **Simulate** (`adalloc/simulator.py`). Seeded sessions of repeat visitors in 5 markets, 3 surfaces, 6 categories; each
   opportunity has an eligible arm set (campaign targeting, market, surface, flight dates). For every opportunity and every
   eligible arm the simulator draws potential outcomes from shared uniforms (common random numbers across arms).
2. **Explore.** A randomized, context-dependent logging policy chooses one eligible arm with a known probability
   (>= 10% / n_eligible for every eligible arm). Only the chosen arm's outcome is written to the observed log.
3. **Split chronologically.** Days 0-27 train, 28-34 validation, 35-48 test (config `full`). The test period contains a
   holiday-like demand shift.
4. **Fit and tune on train/validation only** (`pipeline.fit_bundle`; it has no test argument):
   * ridge/logistic models for expected net contribution and exit risk
     (structured: `net(a|x) = promotion contribution_a(x) + organic baseline(x) * retention_a`;
     `exit(a|x) = organic exit(x) + uplift_a(x)`);
     ablations: a direct per-arm ridge on net, and gradient boosting;
   * regularization by validation loss;
   * the **exit price** lambda (score = net - lambda * exit) = the smallest value in a grid for which the doubly robust
     *paired* estimate of the exit increase over organic-only is within the guardrail on validation, with a 1-SE margin;
   * per-campaign **budget duals** so predicted mean daily spend on validation traffic fits the budget;
   * the heuristic's `(min session depth, share of opportunities)` is tuned on validation by DR net subject to the same guardrail.
   Tuned parameters are written to `results/tuning.json` before the test period is opened.
5. **Question 1 - row-wise OPE of fixed, unconstrained policies** on the randomized test logs: IPW, self-normalised IPW and
   doubly robust (with the training-period models), overlap (matched share, minimum propensity, ESS, maximum weight), SEs clustered by
   visitor, and agreement with the simulator's known (analytic) values.
6. **Question 2 - sequential, budget-constrained evaluation** (`adalloc/sequential.py`): fresh traffic per seed (new visitor
   pool, new draws) for the first test days; every policy walks the same opportunity stream in time order and realizes the
   same pre-drawn outcome for the arm it chooses; daily budgets, lagged spend reports and billing caps are enforced. 20 seeds; paired
   differences with t-intervals.
7. **Sweeps** re-run steps 4 and 6 under what-if economics (CPC x0.5-1.5, internal-service margin x0.25-2, and a budget-tightness
   stress test). **Failure case**: re-fit with 2-28 training days.

## Why a row-wise offline estimate cannot validate pacing or inventory depletion

Row-wise IPW/DR estimates the value of a policy as an average over *independent* opportunities, assuming that whatever action the
policy picks can be delivered. Budgets and pacing are properties of the *sequence*: a click at 10:00 uses budget that is no longer
there at 18:00, the benefit of spending early vs late depends on the order and rate of arrivals, and reporting lag turns
depletion into overspend. In the logs, the exploration policy spends a different, small amount of every budget; evaluating a
different policy on that data cannot reproduce *its* spend path, so the estimator has no way to know when a campaign would have run dry. Row-wise
estimates are also silent on state that evolves with the policy (frequency, fatigue). The sequential simulator exists for exactly
those effects, and `results/budget_effect.csv` measures how much realized net differs from the unconstrained value for the same policies and
seeds.

## What the two evaluations do not share

OPE covers the whole test period and the policies *without* budgets or pacing (`learned_ridge_no_pacing`, not
`learned_ridge`). The sequential evaluation covers the first days of the test period with budgets. The two tables are therefore
not expected to match number for number; each answers its own question.
