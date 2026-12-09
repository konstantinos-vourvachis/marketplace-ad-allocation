-- Off-policy estimators for a deterministic target policy (point estimates; clustered
-- uncertainty is computed in Python from the same influence values).
-- Input: ope_rows(policy, y, p, logged_arm, target_arm, q_target, q_logged)
--   y        realized metric of the logged action     p  known logging probability (> 0)
--   q_*      model predictions of the metric under the target / logged arm
SELECT
    policy,
    COUNT(*)                                                                    AS n,
    SUM(CASE WHEN logged_arm = target_arm THEN 1 ELSE 0 END)                    AS n_matched,
    AVG(CASE WHEN logged_arm = target_arm THEN y / p ELSE 0 END)                AS ipw,
    SUM(CASE WHEN logged_arm = target_arm THEN y / p ELSE 0 END)
        / NULLIF(SUM(CASE WHEN logged_arm = target_arm THEN 1 / p ELSE 0 END), 0) AS snips,
    AVG(q_target + CASE WHEN logged_arm = target_arm THEN (y - q_logged) / p ELSE 0 END) AS dr,
    AVG(q_target)                                                               AS direct_method,
    POWER(SUM(CASE WHEN logged_arm = target_arm THEN 1 / p ELSE 0 END), 2)
        / NULLIF(SUM(CASE WHEN logged_arm = target_arm THEN 1 / (p * p) ELSE 0 END), 0) AS ess,
    MIN(CASE WHEN logged_arm = target_arm THEN p END)                           AS min_matched_propensity,
    MAX(CASE WHEN logged_arm = target_arm THEN 1 / p ELSE 0 END)                AS max_weight
FROM ope_rows
GROUP BY policy
ORDER BY policy;
