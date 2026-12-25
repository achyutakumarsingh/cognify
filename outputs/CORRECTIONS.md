# Corrections to the first version's results

The reports, plots, predictions and submission documents in this folder come from the first version of Cognify.
**Do not quote their numbers.** They are left unchanged as a record of what was submitted.

## What went wrong

**The model could see the answer.** One input, `is_zero_sales`, was calculated from the same day's sales the model
was predicting. On days with no sales the forecast never went above 0.004 units, and on days with sales it never went
below 1.0. That is only possible if the model already knows which kind of day it is.

**Orders were sized with hindsight.** The risk score included the gap between forecast and actual sales for the day
being decided. A planner does not have that number when placing an order.

**The test covered very little.** Results came from 20 products in 10 stores over 28 days (5,600 rows), out of 30,490
product and store pairs. The simulation did not carry stock from one day to the next or allow for delivery time.

## Which claims are affected

| Claim in the documents | Status |
|---|---|
| 15.6% lower operating cost | Not valid: orders used actual sales |
| Service level up 8.9 points, 83.3% to 92.2% | Not valid, same reason |
| 5.6x penalty mitigation ratio | Not valid, same reason |
| 44.3% forecast error (WAPE) | Not valid: the model saw the answer. A plain 28-day average scores 76.0% on the same rows |
| 90.2% interval coverage | The saved predictions give 87.5%, and 76.1% on days with sales |
| 838 high-risk SKUs | These are product, store and day rows. They cover 50 product and store pairs |

## What replaces them

The rebuilt engine is in `cognify/` and its measured results are in `artifacts/report.json`. The main
[README](../README.md) summarises them. The two sets of numbers are not comparable: the new test covers 29,350 product
and store pairs, orders weekly with a delivery delay, and compares against a moving average plus safety stock.

The new test shows 90.3% where 90% was promised, close to the old 90.2% claim. It is a different measurement: how often stock
ordered for a 90% target lasted the full 10 days, across 322,850 cases.
