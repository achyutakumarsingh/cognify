"""The original project trained on a flag computed from the answer. These tests stop that recurring."""
import dataclasses

import numpy as np

from cognify.features import NAMES, id_codes, origin_stats, target_features


def _matrix(panel, origin):
    stats = origin_stats(panel, origin)
    rows, h = np.repeat(np.arange(len(panel.ids)), 28), np.tile(np.arange(1, 29), len(panel.ids))
    return target_features(panel, stats, rows, h, id_codes(panel))


def test_features_ignore_every_sale_after_the_origin(panel):
    origin = 700
    scrambled = panel.sales.copy()
    scrambled[:, origin:] = np.random.default_rng(1).integers(0, 500, scrambled[:, origin:].shape)
    a, ma = _matrix(panel, origin)
    b, mb = _matrix(dataclasses.replace(panel, sales=scrambled), origin)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(ma, mb)


def test_features_do_use_the_last_known_day(panel):
    """Guards the test above against passing because features ignore sales altogether."""
    changed = panel.sales.copy()
    changed[:, 699] += 50
    a, _ = _matrix(panel, 700)
    b, _ = _matrix(dataclasses.replace(panel, sales=changed), 700)
    assert not np.array_equal(a, b)


def test_no_feature_separates_zero_from_nonzero_days(panel):
    """is_zero_sales split the target perfectly; no legitimate feature can."""
    origin = 700
    x, _ = _matrix(panel, origin)
    y = panel.sales[:, origin:origin + 28].ravel() > 0
    for j, name in enumerate(NAMES):
        order = np.argsort(x[:, j], kind="stable")
        ranks = np.empty(len(y)); ranks[order] = np.arange(len(y))
        n1, n0 = y.sum(), (~y).sum()
        auc = (ranks[y].sum() - n1 * (n1 - 1) / 2) / (n1 * n0)
        assert max(auc, 1 - auc) < 0.97, name


def test_weekday_features_line_up_with_the_target_weekday(panel):
    sales = np.zeros_like(panel.sales)
    sales[:, 703 % 7::7] = 9                      # sells only on the weekday of day index 703
    x, _ = _matrix(dataclasses.replace(panel, sales=sales), 700)
    path = x[:28, NAMES.index("weekday_mean_8w")]
    assert np.flatnonzero(path > 0).tolist() == [3, 10, 17, 24]
