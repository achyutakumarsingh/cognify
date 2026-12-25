# Superseded

This is the first version of the forecasting pipeline. **Its results are not valid. Use the `cognify/` package instead.**
Nothing in the dashboard or the tests imports this folder. It is kept for the record.

Two steps let the answer into the inputs:

| Where | Problem |
|---|---|
| `data/feature_engineer.py`, `is_zero_sales` | Worked out from the same day's sales that the model is asked to predict. It was the model's strongest input by a factor of about 160. |
| `decision/risk_scorer.py`, `raw_error` | The risk score uses the actual sales for the day being decided, so order sizes were set with hindsight. |

Details and the effect on the published numbers: [outputs/CORRECTIONS.md](../outputs/CORRECTIONS.md).

Its packages are listed in `src/requirements.txt`.
