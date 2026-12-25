import numpy as np
import pytest

from cognify import conformal as cf
from cognify.policy import service_target, textbook_target, whole_units


@pytest.mark.parametrize("level", [0.5, 0.8, 0.9, 0.95, 0.99])
def test_coverage_holds_in_every_group_when_errors_are_exchangeable(level):
    rng = np.random.default_rng(3)
    n = 60000
    groups = rng.integers(0, 3, n)
    scores = rng.gamma(1.5, 1, n) * (1 + groups) - 1            # skewed, and different per group
    cal, test = slice(0, n // 2), slice(n // 2, n)
    q = cf.interpolate(cf.score_quantiles(scores[cal], groups[cal], 3), level)
    for g in range(3):
        s = scores[test][groups[test] == g]
        assert (s <= q[g]).mean() == pytest.approx(level, abs=0.012)


def test_quantiles_never_cross():
    rng = np.random.default_rng(0)
    table = cf.score_quantiles(rng.normal(size=5000), rng.integers(0, 4, 5000), 4)
    assert (np.diff(table, axis=1) >= 0).all()


def test_small_groups_fall_back_to_pooled_scores():
    s = np.arange(1000.0)
    groups = np.zeros(1000, int); groups[:5] = 1
    table = cf.score_quantiles(s, groups, 2)
    assert table[1, -1] > 900


def test_probability_exceeds_inverts_the_quantiles():
    rows = np.tile(np.quantile(np.random.default_rng(1).normal(size=20000), cf.LEVELS), (3, 1))
    f, s = np.array([10.0, 20, 30]), np.array([2.0, 3, 4])
    for level in (0.5, 0.9, 0.975):
        units = f + cf.interpolate(rows, level) * s
        np.testing.assert_allclose(cf.probability_exceeds(units, f, s, rows), 1 - level, atol=1e-6)
    p = cf.probability_exceeds(np.array([-99.0, 20, 999]), f, s, rows)
    assert p[0] > 0.98 and p[2] < 0.01


def test_service_target_follows_the_costs():
    assert service_target(0.4, 0.01, 7) == pytest.approx(0.4 / 0.41)
    assert service_target(0.4, 0.05, 7) < service_target(0.4, 0.01, 7) < service_target(0.9, 0.01, 7)


def test_rounding_down_keeps_the_same_coverage():
    d = np.random.default_rng(2).poisson(4, 10000)
    for x in (2.2, 4.0, 7.9):
        assert (d <= x).mean() == (d <= whole_units(np.array(x))).mean()


def test_textbook_target_rises_with_service_level():
    a, b = (textbook_target(np.array([2.0]), np.array([1.5]), 10, q)[0] for q in (0.8, 0.98))
    assert 20 < a < b
