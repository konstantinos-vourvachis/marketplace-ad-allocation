# Economic assumptions and metric definitions

Everything here is an **assumption** about a fictional marketplace ("Kleinmarkt"); none of it is observed data.
The values are in [`configs/world.yaml`](../configs/world.yaml) and were fixed before any policy was evaluated.

## Realized net contribution (one definition for all actions)

```
net = collectible external ad receipts
    + marketplace margin   (buyer fee 5% + EUR 0.50, minus payment cost 1.5% + EUR 0.20, on an organic purchase)
    + service margin       (service price - direct service cost, on an internal-promotion conversion)
    - attributable variable costs
        ad-ops cost per valid external click
        + (voucher incentive + support cost) per service conversion
        + EUR 0.15 support cost per marketplace order
```

* Implemented once in `adalloc/economics.py`; mirrored in SQL in [`sql/10_money.sql`](../sql/10_money.sql). Tests assert
  that both give identical integers on a hand-calculated fixture and on the generated logs.
* **GMV is never added.** It only determines the fee/payment margin of an organic purchase. Test: doubling GMV changes net by
  the fee margin, not by the GMV.
* **Downstream organic purchases count after every action.** An organic purchase is credited to the opportunity if it happens
  within 24h; under any action it is subject to displacement.
* **Cannibalization.** The organic purchase that would have happened is displaced with probability 2% when an external ad is
  seen (1% for an internal promotion), 60% when the external ad is clicked (the user leaves the marketplace), 50% when an internal
  service is bought, and 35% when the user exits early. Promotions can only displace purchases, never create them.
* **Collectible receipts.** A valid click is billable up to the campaign's daily budget (integer cents). Clicks delivered after the
  cap are not collectible; the amount is reported as *overspend*. Ad-ops cost is still incurred on them.
* **Harm measure.** `early_exit` is a separate simulated outcome. It is not priced into net contribution; instead it is a guardrail
  (exits must not exceed organic-only by more than a business target) and the policy trades it off with an exit price lambda.

## Why clicks, GMV and receipts are different questions

| Metric | Question it answers | Why it cannot replace net contribution |
|---|---|---|
| Clicks | Does the unit attract attention? | Free to the business: internal promotions and low-CPC ads get clicks that earn little, and a click on an external ad can displace an organic purchase. |
| GMV | How much trade moves through the marketplace? | Ads can only displace GMV, so GMV is maximised by showing none; and GMV is not revenue (only the fee margin is). |
| Ad receipts | How much do partners pay? | Ignores cannibalized margin, service margin, variable costs, budget caps and the UX harm. |
| Net contribution under a guardrail | What does the business keep, without breaking the experience? | - |

The benchmark includes diagnostic policies that each maximise one of these metrics (see the policy table) to show the
disagreement in measured numbers.

## Parameters worth knowing

* 5 markets, 3 surfaces, 6 categories, 6 external campaigns (CPC EUR 0.12-0.90), 3 internal promotions (EUR 0.81-2.54 per conversion
  after direct cost, vouchers and support), 12,000 opportunities per day in the full configuration.
* Daily external budgets are ~30% of each campaign's full-delivery receipts (measured on 8 simulated days at 12k opportunities
  per day, before any policy was evaluated). Under the exit guardrail this means budgets are slack for the guardrail-compliant policies
  and bind only for policies that ignore the guardrail; a budget-tightness stress test (x0.05 to x1) covers the binding case.
* Calendar: weekly pattern, mild trend, and a holiday-like shift that starts with the test period (+30% volume, higher purchase
  intent in electronics and kids/family) so the evaluation period is not identically distributed with training.
* Spend reports lag by 1.5% of the daily opportunities (180 opportunities in the full configuration), so a campaign can overshoot
  its budget by at most `(lag + 1) x CPC`.
