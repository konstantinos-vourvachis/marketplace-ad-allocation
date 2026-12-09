-- Budget utilization and overspend per (seed, policy).
-- Input: campaign_day(seed, policy, arm, day, budget_cents, raw_spend_cents, billed_cents,
--                     overspend_cents, active)
-- utilization = collectible receipts / budget over campaign-days where the flight is active;
-- overspend   = delivered-but-unbillable spend (raw spend above budget, from lagged reporting).
SELECT
    seed,
    policy,
    SUM(CASE WHEN active THEN budget_cents ELSE 0 END)           AS active_budget_cents,
    SUM(CASE WHEN active THEN billed_cents ELSE 0 END)           AS billed_cents,
    SUM(raw_spend_cents)                                         AS raw_spend_cents,
    SUM(overspend_cents)                                         AS overspend_cents,
    SUM(CASE WHEN active THEN billed_cents ELSE 0 END) * 1.0
        / NULLIF(SUM(CASE WHEN active THEN budget_cents ELSE 0 END), 0) AS budget_utilization,
    SUM(overspend_cents) * 1.0 / NULLIF(SUM(raw_spend_cents), 0) AS overspend_share_of_raw,
    SUM(CASE WHEN active AND raw_spend_cents >= budget_cents THEN 1 ELSE 0 END) AS exhausted_campaign_days
FROM campaign_day
GROUP BY seed, policy
ORDER BY seed, policy;
