"""Tree training and explanations. Skipped where only the dashboard's packages are installed."""
import dataclasses

import numpy as np
import pytest

xgb = pytest.importorskip("xgboost")

from cognify import model                                               # noqa: E402
from cognify.explain import REASONS, reasons                            # noqa: E402
from cognify.features import NAMES, origin_stats                        # noqa: E402

SETTINGS = dict(origins=20, rows=20_000, trees=25, half_life_weeks=50, params=dict(learning_rate=0.2, max_depth=4))


def test_training_examples_ignore_sales_after_the_cut_off(panel):
    end = 700
    scrambled = panel.sales.copy()
    scrambled[:, end:] = np.random.default_rng(1).integers(0, 500, scrambled[:, end:].shape)
    other = dataclasses.replace(panel, sales=scrambled)
    draw = lambda p: model.training_rows(p, end, 20, 20_000, np.random.default_rng(0))[:3]
    for a, b in zip(draw(panel), draw(other)):
        np.testing.assert_array_equal(a, b)


def test_trees_learn_the_weekly_pattern(panel):
    booster = model.train(panel, 700, SETTINGS)
    stats = origin_stats(panel, 700)
    ours, flat = model.predict_path(booster, panel, stats), np.repeat(stats.mean_28[:, None], 28, 1)
    actual = panel.sales[:, 700:728]
    assert np.isfinite(ours).all() and (ours >= 0).all()
    assert ((actual - ours) ** 2).mean() < ((actual - flat) ** 2).mean()


def test_specialists_only_forecast_their_own_products(panel):
    crew = panel.codes("cat_id") == 0
    booster = model.train(panel, 700, SETTINGS, members=crew)
    out = model.predict_path(booster, panel, origin_stats(panel, 700), members=crew)
    assert out[crew].sum() > 0 and out[~crew].sum() == 0


def test_reasons_cover_every_input_and_add_up_to_the_forecast(panel):
    used = [f for fs in REASONS.values() for f in fs]
    assert sorted(used) == sorted(NAMES)
    booster, stats = model.train(panel, 700, SETTINGS), origin_stats(panel, 700)
    rows, day = np.flatnonzero(stats.active)[:40], 5
    logs = reasons(booster, panel, stats, rows, (day,)).sum(1)
    forecast = model.predict_path(booster, panel, stats)[rows, day - 1]
    constant = np.log(forecast / stats.base[rows]) - logs                # the same for every product
    np.testing.assert_allclose(constant, constant[0], atol=2e-3)
