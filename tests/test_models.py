"""The learned parts: combining models, predicting the miss, and the schedule that keeps both honest."""
from importlib.util import find_spec

import numpy as np
import pytest

from cognify import classic, contest
from cognify import conformal as cf
from cognify.config import load_config
from cognify.contest import origins_of
from cognify.ensemble import combine, learn_weights, rolling_combination
from cognify.features import origin_stats
from cognify.metrics import deviance, pinball, wape
from cognify.pipeline import timeline
from cognify.tune import SCORED, STEP, seasons
from cognify.uncertainty import rolling_scale, simple_scale


@pytest.fixture(scope="module")
def forecasts():
    """Three models of a known average: one good, one noisy, one useless."""
    rng = np.random.default_rng(0)
    rate = np.exp(rng.normal(0.5, 0.8, 900))[:, None] * np.ones(28)
    actual = np.stack([rng.poisson(rate) for _ in range(20)]).astype(np.float32)
    noisy = lambda s: np.stack([rate * np.exp(rng.normal(0, s, (900, 1))) for _ in range(20)])
    return np.stack([noisy(0.05), noisy(0.5), np.full((20, 900, 28), 2.0)]).astype(np.float32), actual, rate


needs_scipy = pytest.mark.skipif(find_spec("scipy") is None, reason="only needed for retraining")
needs_xgboost = pytest.mark.skipif(find_spec("xgboost") is None or find_spec("scipy") is None, reason="only needed for retraining")


@needs_scipy
def test_the_better_model_earns_the_most_weight(forecasts):
    members, actual, _ = forecasts
    w = learn_weights(members[:, :8].reshape(3, -1, 28), actual[:8].reshape(-1, 28), np.zeros(8 * 900, int), 1)[0]
    assert (w >= 0).all() and w[0] == w.max() and w[0] > 0.8 and w.sum() == pytest.approx(1, abs=0.1)


@needs_scipy
def test_combining_beats_every_member_when_they_err_differently():
    rng = np.random.default_rng(1)
    rate = np.exp(rng.normal(1, 0.7, 2000))[:, None] * np.ones(28)
    members = np.stack([rate * np.exp(rng.normal(0, 0.4, (2000, 1))) for _ in range(3)]).astype(np.float32)
    actual, group = rng.poisson(rate).astype(np.float32), np.zeros(2000, int)
    w = learn_weights(members[:, :1000], actual[:1000], group[:1000], 1)
    both = deviance(actual[1000:].sum(1), combine(members[:, 1000:], w, group[1000:]).sum(1))
    assert both < min(deviance(actual[1000:].sum(1), m[1000:].sum(1)) for m in members)


@needs_xgboost
def test_weights_and_spread_never_use_unfinished_forecasts(forecasts, panel):
    """Corrupt everything not yet seen at a refit; what that refit produces must not move."""
    members, actual, _ = forecasts
    n = len(panel.ids)
    origins, refits = np.arange(500, 640, 7), [500, 570]
    members, actual = members[:, :, :n], actual[:, :n].copy()
    stats = [origin_stats(panel, int(t)) for t in origins]
    settings = dict(rows_per_window=100, trees=10, params=dict(max_depth=3, learning_rate=0.3))

    def run(a):
        path, weights = rolling_combination(members, a, origins, refits, np.zeros(n, int), 1)
        scale, _ = rolling_scale(panel, stats, members, path, np.cumsum(a, 2), origins, refits, settings)
        return path, weights, scale

    late = actual.copy()
    for o, t in enumerate(origins):
        late[o, :, max(570 - t, 0):] = 500
    for a, b in zip(run(actual), run(late)):
        np.testing.assert_array_equal(a, b)
    early = actual.copy(); early[:5] += 40                                     # guards against ignoring the data altogether
    assert not np.array_equal(run(actual)[2], run(early)[2])


def test_periods_do_not_overlap():
    cfg = load_config()
    tl = timeline(1941, cfg)
    assert tl["first_refit"] < tl["contest_start"] < tl["first_contest"] < tl["first_test"] < tl["today"]
    assert max(seasons(tl)) + STEP * (SCORED - 1) + 28 <= tl["contest_start"]    # settings never saw a contest week
    served = [t for refit in tl["refits"] for t in origins_of(refit, tl)]
    assert served == tl["origins"]                                             # every origin forecast exactly once
    assert all(refit <= t for refit in tl["refits"] for t in origins_of(refit, tl))


@pytest.mark.parametrize("name", classic.MAKERS)
def test_classic_methods_give_sane_forecasts(panel, name):
    f = classic.MAKERS[name](panel, origin_stats(panel, 700))
    assert f.shape == (len(panel.ids), 28) and np.isfinite(f).all() and (f >= 0).all()
    assert f.sum() == pytest.approx(panel.sales[:, 672:700].sum(), rel=0.15)


def test_spread_is_interpolated_between_windows():
    scale = np.array([[1.0, 2, 3, 4, 5, 6, 7]])
    assert cf.spread_for(scale, 10)[0] == 4 and 4 < cf.spread_for(scale, 12)[0] < 5
    with pytest.raises(ValueError):
        cf.spread_for(scale, 29)


def test_scores_reward_the_truth():
    rng = np.random.default_rng(2)
    rate = np.exp(rng.normal(0, 1, 40000))
    y = rng.poisson(rate).astype(float)
    assert deviance(y, rate) < min(deviance(y, rate * 0.8), deviance(y, rate * 1.25))
    q = np.quantile(y, 0.9)
    assert pinball(y, q, 0.9) <= min(pinball(y, q - 1, 0.9), pinball(y, q + 1, 0.9))
    assert wape(np.array([1.0, 3]), np.array([2.0, 3])) == 0.25
    assert (np.diff(simple_scale(np.array([0.0, 1, 10, 100]))) > 0).all()


def test_saved_forecasts_are_never_mixed_with_other_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(contest, "RUNS", tmp_path)
    cfg = dict(trees=dict(trees=10), networks={}, backtest={}, seed=1)
    contest.claim("trees", cfg)
    contest.save("trees", 700, [700], np.zeros((1, 2, 28)))
    contest.save("mixer", 700, [700], np.zeros((1, 2, 28)))
    contest.claim("trees", cfg)                                                # unchanged settings may resume
    with pytest.raises(SystemExit, match="--fresh"):
        contest.claim("trees", dict(cfg, trees=dict(trees=20)))
    contest.claim("trees", dict(cfg, trees=dict(trees=20)), fresh=True)
    assert not (tmp_path / "trees_700.npz").exists() and (tmp_path / "mixer_700.npz").exists()
