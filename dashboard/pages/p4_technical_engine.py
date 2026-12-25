"""Evidence: kept promises, the model contest, drivers and limits, all measured on unseen weeks."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from cognify.insights import MODEL_NAMES
from dashboard.drawings import kept
from dashboard.components import charts
from dashboard.components.products import PLAIN
from dashboard.components.ui import board, heading, money, pin, stat, title
from dashboard.data_loader import numbers, report

FEATURE_NAMES = {
    "mean_7": "Average, last 7 days", "mean_14": "Average, last 14 days", "mean_28": "Average, last 4 weeks",
    "mean_56": "Average, last 8 weeks", "mean_112": "Average, last 16 weeks", "mean_364": "Average, last year",
    "fast_average": "Smoothed average, quick to react", "slow_average": "Smoothed average, slow to react",
    "std_28": "Day-to-day variation", "zero_share_28": "Share of days with no sales, 4 weeks", "zero_share_112": "Days without a sale, 16 weeks",
    "days_since_sale": "Days since last sale", "size_when_sold": "Units on days it sells", "max_28": "Best day, last 4 weeks", "last_day": "Sales yesterday",
    "trend_7_28": "Last week against last month", "trend_28_112": "Last month against last 4 months", "last_year_ratio": "Same season last year",
    "item_mean_28": "Same product, all stores", "item_trend": "Same product's trend, all stores", "share_of_item": "Store's share of the product",
    "shelf_trend": "Department's trend in the store", "snap_lift": "Usual lift on food-benefit days",
    "discount": "Discount from the year's top price", "price_vs_shelf": "Price against its department", "price_vs_other_stores": "Price against other stores",
    "weeks_at_price": "Weeks since a price change", "age": "Time on sale",
    "weekday_mean_8w": "Average for that weekday, 8 weeks", "weekday_last": "Same weekday last week", "weekday_ratio": "Weekday pattern",
    "weekday_mean_3w": "Average for that weekday, 3 weeks", "shelf_weekday": "Department's weekday pattern", "shelf_last_year": "Department on the same dates last year",
    "price": "Price", "price_vs_recent": "Price against recent weeks", "price_vs_origin": "Price change ahead", "snap": "Food-benefit day",
    "event_sporting": "Sporting event", "event_cultural": "Cultural event", "event_national": "National holiday",
    "event_religious": "Religious holiday", "event_tomorrow": "Event the next day", "holiday": "Which holiday", "holiday_tomorrow": "Which holiday the next day",
    "horizon": "Days ahead", "weekday": "Weekday", "day_of_month": "Day of month", "month": "Month", "dept": "Department", "store": "Store"}
SPREAD_NAMES = {
    "forecast": "Size of the forecast", "days": "Days covered", "forecast_vs_recent": "Forecast against recent sales", "std_vs_forecast": "Variation against the forecast",
    "disagreement": "How much the models disagree", "max_vs_mean": "Best day against the average", "mean_364_vs_recent": "Last year against recent sales",
    "price_change": "Price change ahead", "holidays": "Holidays ahead", "snap_days": "Food-benefit days ahead"}

SHORT = {"trees": "Trees, all", "specialists": "Trees, by category", "mixer": "Dense network", "recurrent": "Recurrent network"}


def _why_combine(acc: dict) -> str:
    """Says plainly when a single model is as good, instead of leaving the reader to spot it."""
    ours, singles = acc["cognify"], {k: acc[k] for k in SHORT}
    best = min(singles, key=lambda k: singles[k]["window_wape"])
    gain = 1 - ours["window_deviance"] / min(v["window_deviance"] for v in singles.values())
    level = abs(singles[best]["window_wape"] - ours["window_wape"]) < 0.001
    lead = f"The {MODEL_NAMES[best].lower()} does as well on its own here." if level else \
        "Combining beats every single model here." if ours["window_wape"] < singles[best]["window_wape"] else \
        f"The {MODEL_NAMES[best].lower()} does better on its own here."
    return (f"{lead} Combining still earns its place: on deviance, which punishes being badly wrong about slow sellers, it is "
            f"<b>{gain:.1%} better</b> than the best single model, and nobody knew in advance which model would lead.") if gain > 0 else lead


def _promises(cal: dict, n: dict) -> None:
    with board("promises"):
        with pin("kept", "sky"):
            st.html(stat(f"{n['cover90_ours']:.1%}", "kept, out of a promised 90%", f"The textbook method, which assumes errors follow a bell curve, reached {n['cover90_book']:.1%}.")
                    + kept(n["cover90_ours"]) + '<p class="pin-text">It overshoots low targets and falls short of high ones, which is where running out costs most.</p>')
        with pin("reliability"):
            heading("Promised against delivered", f"{cal['windows']:,} ordering decisions, each covering {cal['window_days']} days.")
            st.plotly_chart(charts.reliability(cal["levels"]), width="stretch", config=PLAIN)
        with pin("bands"):
            heading("Slow and fast sellers", "An average can hide groups that are let down, so each is checked on its own.")
            level = st.segmented_control("Target", [0.8, 0.9, 0.95, 0.975], default=0.9, required=True, format_func=lambda x: f"{x:.1%}", key="e_level")
            st.plotly_chart(charts.by_band(cal["by_band"], level), width="stretch", config=PLAIN)
        with pin("weeks"):
            heading("Week by week", "Whether the 90% target held for the orders decided each week.")
            st.plotly_chart(charts.weekly_coverage(cal["by_week"]), width="stretch", config=PLAIN)
    with st.expander("Table view"):
        st.dataframe(pd.DataFrame(cal["levels"])[["level", "cognify", "textbook"]].mul(100).rename(
            columns={"level": "Promised (%)", "cognify": "Cognify (%)", "textbook": "Textbook (%)"}).round(1), hide_index=True, width="stretch")


def _models(r: dict, n: dict, days: int) -> None:
    acc, m = r["accuracy"], r["model"]
    names = {"cognify": "Cognify, combined", **MODEL_NAMES}
    with board("models"):
        with pin("contest"):
            heading("Every model on the same unseen weeks", f"Average miss on {days}-day totals, as a share of units sold. Shorter is better.")
            role = {"cognify": "ours", "moving_average": "rival"}
            st.plotly_chart(charts.contest([(names[k], v["window_wape"], role.get(k, "other")) for k, v in acc.items()]), width="stretch", config=PLAIN)
        with pin("error", "butter"):
            st.html(stat(f"{n['error_cut']:.0%}", "lower error than a four-week average",
                         "Daily sales of single products are mostly chance, so no model can remove most of it."))
        with pin("trained", "lilac"):
            st.html(stat(f"{m['trained']}", "models trained", f"four designs, refitted {len(m['refits'])} times as the weeks moved on"))
        with pin("weights"):
            heading("How much each one counts", "Learned from finished forecasts and updated every four weeks. Latest shares shown.")
            st.plotly_chart(charts.weights({c.capitalize(): dict(zip(m["models"], w[-1])) for c, w in m["weights"].items()}, {k: SHORT[k] for k in m["models"]}),
                            width="stretch", config=PLAIN)
        with pin("combine", "pistachio"):
            st.html(f'<p class="pin-text big">{_why_combine(acc)}</p>')
    with st.expander("Table view, with more measures"):
        st.dataframe(pd.DataFrame([{
            "Model": names[k], f"Error on {days}-day totals": f"{v['window_wape']:.1%}", "Error on single days": f"{v['daily_wape']:.1%}",
            "Scaled error (RMSSE)": f"{v['rmsse']:.3f}", "Deviance": f"{v['window_deviance']:.3f}", "Runs high or low": f"{v['bias']:+.1%}"}
            for k, v in sorted(acc.items(), key=lambda kv: kv[1]["window_wape"])]), hide_index=True, width="stretch")


def _drivers(r: dict) -> None:
    m, cost = r["model"], r["spread"]["cost"]
    with board("drivers"):
        for name, rows, names, head, sub in (
                ("leans", m["importance"], FEATURE_NAMES, "What the forecast leans on", "Share of the trees' total improvement from each input."),
                ("hard", m["spread_importance"], {**FEATURE_NAMES, **SPREAD_NAMES}, "What makes a product hard to predict",
                 "Share of the uncertainty model's improvement from each input.")):
            with pin(name):
                heading(head, sub)
                st.plotly_chart(charts.bars([names[k] for k, _ in rows[:12]], [v * 100 for _, v in rows[:12]], "{:.1f}%"), width="stretch", config=PLAIN)
        with pin("formula", "peach"):
            st.html(f'<p class="pin-text big">A second model studies past misses and predicts how far off each forecast is likely to be. Replacing it with the formula used in '
                    f"version 1 would raise the total cost from <b>{money(cost['learned'])}</b> to <b>{money(cost['formula'])}</b>, with everything else the same.</p>")


def _method(r: dict) -> None:
    m, p = r["model"], r["portfolio"]
    with board("method"):
        with pin("steps"):
            st.markdown(f"""
### How an order is worked out
1. **Forecast four ways.** Two sets of gradient-boosted trees read {m['inputs']} prepared inputs, and two neural networks read the raw sales history. Each predicts daily units 1 to 28 days ahead for every product and store.
2. **Retrain as time moves on.** Every model was refitted {len(m['refits'])} times, four weeks apart, on sales up to that day only: {m['trained']} trained models in all.
3. **Combine them.** Weights are learned for each category from forecasts that had already finished.
4. **Predict the miss.** Another model learns from finished forecasts how far off each new one is likely to be.
5. **Check the promise.** Each week, the last 12 finished windows are used to turn that into a stock level that is enough as often as intended. This is split conformal prediction, calibrated by group.
6. **Choose the target.** The cost of missing a sale against the cost of holding a unit sets how often to stay in stock.
""")
        with pin("limits", "butter"):
            st.markdown(f"""
### What to keep in mind
- **Sales are not demand.** M5 records what sold. When a shelf was empty the data shows zero, so true demand is understated.
- **Stock is simulated.** M5 has no inventory records, so savings come from replaying orders against real sales, not from a live trial.
- **Costs are assumptions.** Results against the textbook method hold across the 12 cost settings tested, but the size of the saving changes with them.
- **Calibration assumes the near future resembles the recent past.** Recalibrating weekly helps, but a sudden shift would break the promise until new errors are seen.
- **{p['series_total'] - p['series']:,} products** that were not on sale throughout the test period are left out. New products need a different method.
- **Prices and events are treated as known in advance.** The forecasts use the actual prices of the weeks ahead, which a retailer sets but an outsider would not know.
- **These weeks had been looked at before.** An earlier version of Cognify was scored on the same test period. The new design was chosen on earlier weeks only, then scored here once.
""")


def render() -> None:
    r, n = report(), numbers()
    p, cal = r["period"], r["calibration"]
    day = lambda k: f"{pd.Timestamp(p[k]):%-d %B %Y}"
    title("Does it keep its word?", f"Everything here is measured on {day('first_day')} to {day('last_day')}. "
                                       "Each forecast came from models that had seen no sale after the day it was made.")
    t1, t2, t3, t4 = st.tabs(["Kept promises", "The models", "What drives them", "Method and limits"])
    with t1:
        _promises(cal, n)
    with t2:
        _models(r, n, cal["window_days"])
    with t3:
        _drivers(r)
    with t4:
        _method(r)
