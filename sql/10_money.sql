-- Net-contribution accounting (SQL mirror of adalloc.economics.money).
-- Inputs : events(opp_id, arm, valid_click, svc_conv, org_purchase, gmv_cents, billed_cents, ...)
--          arms(arm, kind, cpc_cents, adops_cost_cents, svc_price_cents, svc_direct_cost_cents,
--               svc_incentive_cents, svc_support_cost_cents)
--          econ(fee_bp, fee_fixed_cents, pay_bp, pay_fixed_cents, order_support_cents)
-- All amounts are integer euro cents. GMV only feeds the marketplace margin; it is never
-- added to net contribution.
CREATE OR REPLACE VIEW event_money AS
SELECT
    e.*,
    a.kind AS action_kind,
    -- collectible external ad receipts (already capped by the campaign budget upstream)
    e.billed_cents AS ad_receipts_cents,
    -- marketplace margin = buyer fee revenue - payment processing cost, on organic purchases
    CASE WHEN e.org_purchase = 1
         THEN (e.gmv_cents * g.fee_bp) // 10000 + g.fee_fixed_cents
              - (e.gmv_cents * g.pay_bp) // 10000 - g.pay_fixed_cents
         ELSE 0 END AS marketplace_margin_cents,
    -- service margin = service price - direct service cost, on internal-promotion conversions
    e.svc_conv * (a.svc_price_cents - a.svc_direct_cost_cents) AS service_margin_cents,
    -- attributable variable costs
    e.valid_click * a.adops_cost_cents
      + e.svc_conv * (a.svc_incentive_cents + a.svc_support_cost_cents)
      + e.org_purchase * g.order_support_cents AS variable_cost_cents
FROM events e
JOIN arms a ON a.arm = e.arm
CROSS JOIN econ g;

CREATE OR REPLACE VIEW event_net AS
SELECT
    *,
    ad_receipts_cents + marketplace_margin_cents + service_margin_cents - variable_cost_cents
        AS net_cents
FROM event_money;
