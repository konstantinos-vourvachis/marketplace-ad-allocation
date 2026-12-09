-- Per (seed, policy) summary on the sequential simulator output.
-- Requires views from 10_money.sql over events(seed, policy, opp_id, arm, early_exit, click, ...).
-- Metrics are per 1,000 eligible opportunities unless the name says otherwise.
SELECT
    seed,
    policy,
    COUNT(*)                                                     AS opportunities,
    1000.0 * SUM(net_cents) / COUNT(*) / 100.0                   AS net_eur_per_1k,
    1000.0 * SUM(ad_receipts_cents) / COUNT(*) / 100.0           AS ad_receipts_eur_per_1k,
    1000.0 * SUM(marketplace_margin_cents) / COUNT(*) / 100.0    AS marketplace_margin_eur_per_1k,
    1000.0 * SUM(service_margin_cents) / COUNT(*) / 100.0        AS service_margin_eur_per_1k,
    1000.0 * SUM(variable_cost_cents) / COUNT(*) / 100.0         AS variable_cost_eur_per_1k,
    1000.0 * SUM(gmv_cents) / COUNT(*) / 100.0                   AS gmv_eur_per_1k,
    1000.0 * SUM(early_exit) / COUNT(*)                          AS early_exits_per_1k,
    1000.0 * SUM(click) / COUNT(*)                               AS clicks_per_1k,
    SUM(early_exit)                                              AS early_exits,
    SUM(click)                                                   AS clicks,
    SUM(org_purchase)                                            AS organic_orders,
    SUM(svc_conv)                                                AS service_conversions,
    SUM(valid_click)                                             AS valid_external_clicks,
    AVG(CASE WHEN action_kind = 'organic'       THEN 1.0 ELSE 0 END) AS share_organic,
    AVG(CASE WHEN action_kind = 'external_ad'   THEN 1.0 ELSE 0 END) AS share_external,
    AVG(CASE WHEN action_kind = 'internal_promo' THEN 1.0 ELSE 0 END) AS share_internal
FROM event_net
GROUP BY seed, policy
ORDER BY seed, policy;
