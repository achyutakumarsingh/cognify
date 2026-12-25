import numpy as np
import pandas as pd
import pytest

from cognify import conformal as cf
from cognify.engine import Engine, Policy
from cognify.publish import calibrate
from cognify.uncertainty import simple_scale


def simple(path):
    return np.stack([simple_scale(path[:, :, :d].sum(2)) for d in cf.KNOTS], 2)


@pytest.fixture(scope="module")
def engine():
    """Poisson demand with a correct forecast, so the right answers are known."""
    rng = np.random.default_rng(0)
    n, weeks = 600, 28
    rate = np.exp(rng.normal(0.3, 0.9, n))
    origins = np.arange(400, 400 + 7 * weeks, 7)
    sales = rng.poisson(rate[:, None], (n, origins[-1]))
    path = np.repeat(np.repeat(rate[None, :, None], weeks, 0), 28, 2).astype(np.float32)
    std = np.stack([sales[:, t - 28:t].std(1) for t in origins]).astype(np.float32)
    mean = np.stack([sales[:, t - 28:t].mean(1) for t in origins]).astype(np.float32)
    cum = np.stack([np.pad(np.cumsum(sales[:, t:t + 28], 1).astype(np.float32),
                           ((0, 0), (0, 28 - sales[:, t:t + 28].shape[1])), constant_values=np.nan) for t in origins])
    cat = np.arange(n) % 3
    groups = cf.volume_band(path) + 5 * cat[None]
    first = weeks - 13
    scale = simple(path)
    tables = calibrate(path, scale, origins, cum, groups, 15, origins[first:], 12)
    series = pd.DataFrame({"item_id": [f"I{i}" for i in range(n)], "store_id": "S1", "dept_id": "D",
                           "cat_id": [["A", "B", "C"][c] for c in cat], "state_id": "X", "price": np.float32(5)})
    return Engine(series, origins[first:], path[first:], mean[first:], std[first:], sales[:, -196:],
                  tables, scale[first:], np.datetime64("2016-05-22"))


def test_target_covers_demand_as_often_as_promised(engine):
    demand = engine.test_demand()
    for level in (0.8, 0.95):
        hits = [(demand[:, 7 * o:7 * o + 10].sum(1) <= engine.quantile(o, 10, level)).mean() for o in range(10)]
        assert np.mean(hits) == pytest.approx(level, abs=0.03)


def test_calibration_never_uses_unfinished_windows(engine):
    rng = np.random.default_rng(1)
    origins = np.arange(0, 70, 7)
    path = np.ones((10, 300, 28), np.float32)
    cum = np.cumsum(rng.poisson(1, (10, 300, 28)), 2).astype(np.float32)
    groups = np.zeros((10, 300), int)
    a = calibrate(path, simple(path), origins, cum, groups, 1, [42], 12)
    late = cum.copy()
    for k, t in enumerate(origins):                       # corrupt everything not finished by day 42
        late[k, :, max(42 - t, 0):] = 1e6
    b = calibrate(path, simple(path), origins, late, groups, 1, [42], 12)
    np.testing.assert_array_equal(a[0, :28], b[0, :28])


def test_orders_top_up_to_target_and_respect_uploaded_stock(engine):
    p = Policy(3, 7)
    base = engine.orders(p)
    gap = np.maximum(base.target_stock - base.on_hand - base.on_order, 0)
    np.testing.assert_allclose(base.order_units, gap)
    up = pd.DataFrame({"item_id": ["I0", "I1", "NOPE"], "store_id": "S1", "on_hand": [0, 9999, 5]})
    o = engine.orders(p, up)
    assert o.order_units[0] == o.target_stock[0] and o.order_units[1] == 0
    assert o.run_out_chance[0] > 0.9 and o.run_out_chance[1] < 0.05
    assert (o.stock_source == "uploaded").sum() == 2


def test_risk_and_exposure_fall_as_stock_rises(engine):
    now = len(engine.origins) - 1
    prev = None
    for units in (0, 5, 20, 100):
        u = np.full(len(engine.series), units, np.float32)
        cur = engine.chance_above(now, 10, u).mean(), engine.expected_short(now, 10, u).mean()
        assert prev is None or (cur[0] <= prev[0] and cur[1] <= prev[1])
        prev = cur


def test_higher_shortage_cost_means_more_stock(engine):
    lo, hi = (engine.compare(Policy(3, 7, 0.02, s), ("cognify",))["cognify"] for s in (0.1, 0.9))
    assert hi["stock_value"] > lo["stock_value"] and hi["fill_rate"] > lo["fill_rate"]


def test_save_and_load_round_trip(engine, tmp_path):
    engine.save(tmp_path)
    again = Engine.load(tmp_path)
    a, b = engine.compare(Policy())["cognify"], again.compare(Policy())["cognify"]
    assert b["total_cost"] == pytest.approx(a["total_cost"], rel=0.01)


def test_policy_limits(engine):
    with pytest.raises(ValueError):
        engine.replay(Policy(lead=25, review=7))


def test_outputs_are_finite(engine):
    o = engine.orders(Policy())
    assert np.isfinite(o.select_dtypes("number").to_numpy()).all()
    assert all(np.isfinite(engine.spread(k, d)).all() for k in range(13) for d in (1, 10, 28))


def test_running_demand_agrees_with_the_order_quantile(engine):
    now = len(engine.origins) - 1
    band = engine.running_demand(now, 5, (0.5, 0.9))
    assert band[0.9][9] >= engine.quantile(now, 10, 0.9)[5] - 1e-3
    assert (np.diff(band[0.5]) >= 0).all() and (band[0.9] >= band[0.5]).all()


def test_budget_is_respected_and_buys_the_most_protection(engine):
    p, now = Policy(3, 7), len(engine.origins) - 1
    rng = np.random.default_rng(3)
    stock = engine.series[["item_id", "store_id"]].assign(on_hand=rng.integers(0, 12, len(engine.series)))
    full = engine.orders(p, stock)
    position, price = (full.on_hand + full.on_order).to_numpy(), full.price.to_numpy()
    left = lambda units: float((engine.expected_short(now, p.window, position + units) * price).sum())
    budget = full.order_value.sum() * 0.4
    cut, level = engine.within_budget(full, p, budget)
    assert 0.98 * budget <= cut.order_value.sum() <= budget and level < p.target_level
    assert (cut.order_units <= full.order_units).all() and (cut.order_units % 1 == 0).all()
    scaled = np.floor(full.order_units * 0.4)                                                  # the same cut for everyone
    urgent = full.sort_values("sales_at_risk", ascending=False)
    first = urgent.order_units.where(urgent.order_value.cumsum() <= budget, 0).sort_index()    # biggest risks in full
    assert left(cut.order_units.to_numpy()) < min(left(scaled.to_numpy()), left(first.to_numpy()))


def test_budget_edges(engine):
    p = Policy(3, 7)
    empty = engine.series[["item_id", "store_id"]].assign(on_hand=0)
    full = engine.orders(p, empty)
    same, level = engine.within_budget(full, p, full.order_value.sum())
    pd.testing.assert_frame_equal(same, full)
    assert level == p.target_level
    assert engine.within_budget(full, p, 0)[0].order_units.sum() == 0
    tiny, _ = engine.within_budget(full, p, 100)                   # less than even the lowest level needs
    assert 0 < tiny.order_value.sum() <= 100
