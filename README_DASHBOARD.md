# Dashboard guide

Start it with `streamlit run app.py`, then open http://localhost:8501. The first page explains the method on real products. **Take the tour** walks through the four pages.

| Page | What it answers |
|---|---|
| Overview | How many products will run out if nothing is ordered today, and what the ordering method was worth in testing |
| Orders | What to order today, product by product, and why, with or without a budget |
| Simulator | What happens to cost and service with other delivery times, order cycles, costs or demand |
| Evidence | Whether the promises were kept, how each model did, what drives them, and the limits of the method |

## Using your own stock levels

M5 has no stock records, so the app starts from simulated stock. On the Orders page, open **Use your own stock levels**
and upload a CSV. Exports that use semicolons or tabs also work:

```csv
item_id,store_id,on_hand,on_order
FOODS_3_090,CA_3,120,0
HOBBIES_1_354,TX_3,40,24
```

- `on_order` is optional and counts as zero when it is missing.
- Rows with an unknown product, or stock that is negative or not a number, are skipped and the app says how many.
- Products you leave out keep their simulated stock.
- The file is used only in your browser session and is not saved.

## Working to a budget

Turn on **Limit today's spend** on the Orders page and enter an amount. Cognify finds the highest in-stock target that
fits, the same one for every product, so the money goes where running out is likeliest. The chart shows what a larger or
smaller budget would leave at risk.

Orders are valued at selling price, because M5 has no purchase costs. If you know your margin, scale the budget to match.

## Approving orders

The board shows one card for each order. Its container is as full as today's stock, and approving pours the order in.
**Look closer** shows the reasons, and **Undo** takes an order back. Switch to **List** to approve many rows at once or change
quantities. Approved orders are kept for the session only, so download the
CSV before you leave. Quantities you set by hand are kept when you approve the whole list again. The app does not send orders anywhere.

## Why a forecast is what it is

On the Orders page, open **Any product**. **What moves this forecast** shows how far each reason, such as price, trend or
holidays, pushes it above or below the product's recent average. It explains the tree model, which is one of the four
models combined, so read it as a guide to the forecast and not an exact breakdown.

## The 3D shelves

Every liquid level is a real figure from the data, not decoration. Drag a shelf to turn it. The drawing uses
[three.js](https://threejs.org), loaded from a public CDN. Where 3D or that library is not available, flat drawings with the
same levels appear instead. If your device is set to reduce motion, nothing moves unless you drag it.

## What the terms mean

- **Chance of running out**: how likely demand is to exceed the stock on hand and on order before the *next* order
  could arrive, if nothing is ordered today.
- **Sales at risk**: the average value of sales missed over that time if nothing is ordered.
- **High risk**: more likely than not to run out. **Medium risk**: a 20% to 50% chance.
- **In-stock target**: how often stock should last until the next delivery. It is worked out from two costs, missing a
  sale and holding a unit, unless you set it yourself.
- **Textbook method**: a four-week moving average plus safety stock based on a bell curve.
- **Deviance**: a measure of forecast error that suits products with many zero-sale days. Lower is better. Unlike the
  average miss, it cannot be improved by always forecasting low.
