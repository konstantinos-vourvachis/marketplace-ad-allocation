# Data schema

Bulk data lives in `data/<config>/` (git-ignored) and is rebuilt deterministically from the seed
by `python -m adalloc generate --config configs/full.yaml`.

Two DuckDB files keep what a production system could observe apart from what only the simulator knows:

| File | Visible to training / policy code? | Contents |
|---|---|---|
| `logs.duckdb` | yes | `opportunities` (the randomized exploration log), `arms`, `econ` |
| `sim_truth.duckdb` | **no** (evaluation harness only) | `truth_test`: per-arm *expected* metrics and latent variables for the test period |

Potential outcomes of the arms that were not chosen exist only in memory inside the simulator
(`simulator.Traffic.pot`) and are used by the sequential evaluator, never by training.

## `opportunities` (one row per eligible feed opportunity)

| Column | Type | Meaning |
|---|---|---|
| `opp_id` | int | unique id; `day * 1e6 + index within day` |
| `event_time` | timestamp | event time (day 0 = Monday 2025-10-27) |
| `day`, `split` | int, text | day index; `train` / `val` / `test` (chronological) |
| `visitor_id`, `session_id` | int | repeat-visitor key (used for clustered SEs) and session key |
| `market`, `surface`, `category`, `device` | text | coarse context |
| `tenure_band`, `prior_ad_click_band` | text | coarse visitor signals (`new/returning/loyal`; `0/1-2/3+`) |
| `dwell_band`, `session_depth` | text, int | session-level signals at decision time |
| `hour_band`, `dow`, `demand_band` | text | time of day, weekday, market-day demand level (`low/mid/high`) |
| `item_price_band` | text | band of the organic item's price relative to category/market (`p1`..`p4`) |
| `eligible_mask`, `n_eligible` | int | bit `a` set iff arm `a` was eligible; organic (arm 0) always is |
| `action`, `action_name` | int, text | chosen arm: 0 organic, 1-6 external campaigns, 7-9 internal promotions |
| `propensity` | float | known probability the exploration policy assigned to the chosen arm; > 0 for every eligible arm |
| `click` | 0/1 | click on the shown ad / promotion |
| `valid_click` | 0/1 | billable external click (invalid traffic removed) |
| `svc_conv` | 0/1 | internal service purchase |
| `org_purchase` | 0/1 | downstream organic purchase credited to this opportunity (24h) |
| `gmv_cents` | int | transaction value of that purchase (an *input* to margin, never added to net) |
| `early_exit` | 0/1 | session ended right after the opportunity (the harm measure) |
| `ad_receipts_cents`, `marketplace_margin_cents`, `service_margin_cents`, `variable_cost_cents`, `net_cents` | int | money components and realized net contribution, see [economics.md](economics.md) |

**Features** (`adalloc.features.FEATURES`): `market, surface, category, device, tenure_band,
prior_ad_click_band, dwell_band, hour_band, dow, demand_band, item_price_band, session_depth`.
Everything else (ids, time, outcomes, money, action, propensity, eligibility mask) is forbidden as a model input and
guarded by `check_features`.

## Simulator-only (never in `logs.duckdb`)

Latent visitor traits (`lat_affinity_ad`, `lat_intent`, `lat_svc_aff`, `lat_exit_prone`), the exact item price and base purchase
probability, per-arm potential outcomes (click, valid click, service conversion, organic purchase, exit) and per-arm
expected values (net, receipts, exit, clicks, GMV).

## `arms` and `econ`

`arms`: price/cost parameters per arm (`cpc_cents`, `adops_cost_cents`, `svc_price_cents`,
`svc_direct_cost_cents`, `svc_incentive_cents`, `svc_support_cost_cents`). `econ`: `fee_bp`, `fee_fixed_cents`, `pay_bp`,
`pay_fixed_cents`, `order_support_cents`. All money is integer euro cents.
