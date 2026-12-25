import numpy as np
import pytest

from cognify.simulate import simulate, summarise


def test_hand_worked_example():
    # Target 5, review every 2 days, delivery one day after ordering would arrive.
    r = simulate(np.array([[3, 4, 1, 1]]), np.array([[5, 5]]), lead=1, review=2)
    # Day1: 5-3=2. Day2: sell 2, lose 2. Order 5. Day3: nothing yet, lose 1. Day4: +5, sell 1, 4 left.
    assert r.lost[0] == 3 and r.on_hand[0] == 4
    assert r.unit_days[0] == 2 + 0 + 0 + 4
    assert r.out_days[0] == 2


@pytest.mark.parametrize("lead,review", [(0, 7), (3, 7), (14, 7), (2, 1)])
def test_units_are_conserved(lead, review):
    rng = np.random.default_rng(lead)
    demand = rng.poisson(2, (50, 84))
    targets = rng.integers(0, 60, (50, -(-84 // review)))
    r = simulate(demand, targets, lead, review)
    sold = r.demand - r.lost
    np.testing.assert_allclose(targets[:, 0] + r.ordered, sold + r.on_hand + r.on_order.sum(1), rtol=1e-6)
    assert (r.lost >= 0).all() and (r.on_hand >= 0).all()


def test_more_stock_never_loses_more_sales():
    demand = np.random.default_rng(5).poisson(3, (80, 56))
    lost = [simulate(demand, np.full((80, 8), s), 3).lost.sum() for s in (10, 20, 30, 60)]
    assert lost == sorted(lost, reverse=True) and lost[-1] < lost[0]


def test_summary_uses_price_and_rates():
    r = simulate(np.array([[2, 0]]), np.array([[1]]), lead=0, review=2)
    s = summarise(r, np.array([10.0]), holding_rate_weekly=0.07, stockout_rate=0.4)
    assert s["lost_units"] == 1 and s["stockout_cost"] == pytest.approx(4)
    assert s["fill_rate"] == pytest.approx(0.5)


def test_wrong_target_shape_is_rejected():
    with pytest.raises(ValueError):
        simulate(np.zeros((2, 14)), np.zeros((2, 5)), 3)
