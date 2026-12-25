# Cognify

Cognify decides how much of each product a store should order. It forecasts demand, measures how wrong that forecast
tends to be, and orders enough to stay in stock as often as the costs justify.

It runs on the public [M5 dataset](https://www.kaggle.com/competitions/m5-forecasting-accuracy): five years of daily
Walmart sales for 3,049 products in 10 stores.

![Landing page with 3D shelves, each container as full as its department is today](docs/landing.jpg)

## Results

Measured on 29 February to 22 May 2016. Every forecast came from models that had seen no sale after the day it was made.
The comparison is the usual textbook method, a four-week moving average plus safety stock, given the same costs and
delivery times.

| | Cognify | Textbook method |
|---|---|---|
| Inventory cost over 70 days | **$191K** | $242K |
| Demand met from stock | **99.0%** | 97.1% |
| Stayed in stock when promised 90% | **90.3%** | 87.8% |
| Stayed in stock when promised 95% | **95.2%** | 90.8% |
| Forecast error on 10-day totals | **29.5%** | 33.1% |

- **Cost is 21.2% lower.** Cognify holds 11% more stock and misses 65% fewer sales.
- **At the same service level it needs 19.8% less stock**, so the gain is not just from holding more.
- **It still wins if the textbook method gets its best safety level in hindsight**, by 18.4%.
- **The saving held in all 12 cost settings tested**, from 9.4% to 43.1%, and in all 10 stores and 3 categories.
- **It is unlikely to be luck in the choice of products:** resampling them gives 19% to 23%.

When money is short, Cognify lowers the in-stock target for every product by the same amount. On past weeks with half the
budget, that lost 35% less in sales than cutting every order equally, and 56% less than filling the biggest risks first.
(Opening stock was random, sales were real.)

![Orders page: approving an order fills the container to its target](docs/orders.jpg)

### What the machine learning adds

An earlier version used one model, trained once, and a four-number formula for uncertainty. It cost $217K on the same
weeks. The design below was chosen on the 12 weeks before the test, then scored on the test weeks:

| Design, on the 12 weeks used to choose | Cost | Error on 10-day totals |
|---|---|---|
| Textbook method | $252K | 36.5% |
| Trees only, version 1's uncertainty formula | $209K | 32.3% |
| Trees only, learned uncertainty | $195K | 32.3% |
| **Four models combined, learned uncertainty** | **$192K** | **31.9%** |
| The same plus two classic methods | $194K | 32.9% |

- **Learning the uncertainty matters most.** On the test weeks, going back to the formula would raise the cost from $191K
  to $206K.
- **The neural networks hold their own against the trees**, reading raw sales with no prepared averages. On 10-day error
  the recurrent network does best and matches the combination. On deviance, which punishes being badly wrong about slow
  sellers, the trees are better, and the combination beats every single model by at least 2%.
- **Forecasts can only improve so far.** Daily sales of single products are mostly chance: the best error is 11% below a
  four-week average.

### What these results do not show

- **Sales are not demand.** When a shelf was empty, M5 shows zero sales, so true demand is understated.
- **Stock is simulated.** M5 has no inventory records. Orders were replayed against real sales, not tried in a store.
- **Costs are assumptions:** 1% of price to hold a unit for a week, 40% of price for a missed sale, 3 days' delivery.
- **Known prices.** Forecasts use the actual prices of the weeks ahead, which a retailer sets but an outsider would not know.
- **Established products only.** 1,140 of the 30,490 product and store pairs were not on sale throughout and are left out.
- **The test weeks were not new to the project.** The earlier version was scored on them too. No choice in this design used them.
- **The demand range on the charts is cautious.** The "8 times in 10" band held 86% of the time.

> **The first version of this project reported a 15.6% saving. That number was wrong**, because the model could see the
> sales it was predicting. See [outputs/CORRECTIONS.md](outputs/CORRECTIONS.md).

## Run it

Needs Python 3.13. The dashboard uses saved results, so there is nothing to train or download.

```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py
```

Or with Docker:

```bash
docker build -t cognify . && docker run -p 8501:8501 cognify
```

The pages, the stock upload format and the terms are described in the [dashboard guide](README_DASHBOARD.md).

## How it works

1. **Forecast four ways.** Each model predicts daily sales 1 to 28 days ahead for every product and store:
   - gradient-boosted trees over 51 prepared inputs, trained on all products together;
   - the same trees trained separately for each category;
   - a dense neural network that reads the last 16 weeks of days and 52 weeks of totals;
   - a recurrent neural network that walks through the last 52 weeks.
2. **Retrain every four weeks**, on sales up to that day only, and combine the four with weights learned for each category
   from forecasts that have already finished. Another model learns from the same finished forecasts how far off each new
   one is likely to be. That is 90 trained models across 13 dates.
3. **Size the buffer.** Each week, the last 12 finished forecasts are compared with what sold, by category and sales
   volume. The stock target is the forecast plus the error that was exceeded only as often as the target
   allows. This is split conformal prediction. It does not assume a bell curve, which slow sellers do not follow.
4. **Choose the target.** The cost of a missed sale against the cost of holding a unit sets how often to stay in stock.
5. **Order weekly**, up to the stock target, counting what is on hand and already on its way. With a budget, find the
   highest shared target that fits it.

## Reproduce the results

Uses about 1.1 GB of disk. The download is 50 MB and its checksum is verified. Training takes about 45 minutes on a MacBook Air
(M4, 16 GB); keep it plugged in. If it stops, run the same command again and it continues.

```bash
pip install -r requirements-dev.txt
```

```bash
python -m cognify.pipeline download
```

```bash
python -m cognify.pipeline all
```

This rewrites `artifacts/`, which is everything the dashboard reads. Settings are in `config/engine.yaml`. Neural network
training on a GPU is not exactly repeatable, so expect small differences.

Two optional steps show how the design was chosen:

```bash
python -m cognify.pipeline tune
```

```bash
python -m cognify.pipeline choose
```

## Tests

```bash
python -m pytest -q
```

The most important ones scramble every sale after a forecast date and check that nothing changes: the prepared inputs
(`test_no_leakage.py`), the trees' training data (`test_trees.py`), the trained neural networks (`test_networks.py`), and
the learned weights and uncertainty (`test_models.py`).

## Layout

```text
app.py              Dashboard entry point
cognify/            The models and everything computed from them
  features.py         Prepared inputs for the trees
  model.py, deep.py   Trees and neural networks
  contest.py          Trains every model on the four-week schedule
  ensemble.py         Learns how much each model counts
  uncertainty.py      Learns how far off each forecast is likely to be
  conformal.py        Turns that into stock levels with a checked chance of being enough
  explain.py          Why a forecast is what it is
  engine.py           Orders, budgets and replays, used by the app
dashboard/          Pages, charts, 3D shelves and styles
artifacts/          Saved results the dashboard reads
config/engine.yaml  Settings
tests/              Tests
src/, models/, outputs/, data/processed/, other config/ files
                    The superseded first version, kept for the record
```
