"""Search for good tree settings on weeks that end before the model contest begins.

Two seasons are scored so the winner is not just lucky with one of them. Results
go to ``data/cache/tuning.db``; the chosen settings are copied into config/engine.yaml by hand.
"""
from __future__ import annotations

import numpy as np

from .config import ROOT, load_config
from .features import id_codes, origin_stats, target_features
from .metrics import deviance
from .pipeline import panel_from_config, timeline

STEP = 21                       # days between scored forecasts
SCORED = 4                      # forecasts scored per season


def seasons(tl: dict) -> list[int]:
    """Training cut-offs whose scored weeks all finish before the contest starts."""
    last = tl["contest_start"] - 28 - STEP * (SCORED - 1)
    return [last - 7 - 112, last - 7]


def prepare(panel, cutoff: int, rows: int, n_origins: int):
    import xgboost as xgb

    from .model import MATRIX, training_rows

    x, y, m, _ = training_rows(panel, cutoff, n_origins, rows, np.random.default_rng(cutoff))
    per_origin = len(y) // n_origins
    weeks_old = np.repeat(np.arange(1, n_origins + 1), per_origin)
    train = xgb.QuantileDMatrix(x, y, base_margin=m, **MATRIX)
    checks = []
    for t in range(cutoff, cutoff + STEP * SCORED, STEP):
        stats = origin_stats(panel, t)
        live = np.flatnonzero(stats.active)[::3]
        xv, mv = target_features(panel, stats, np.repeat(live, 28), np.tile(np.arange(1, 29), len(live)), id_codes(panel))
        checks.append((xgb.QuantileDMatrix(xv, base_margin=mv, ref=train, **MATRIX), panel.sales[live, t:t + 28].astype(np.float32)))
    return train, weeks_old, checks


def score(booster, checks, days: int = 10) -> float:
    """Average of the daily and ordering-window deviance."""
    total = 0.0
    for d, actual in checks:
        f = booster.predict(d).reshape(actual.shape)
        total += deviance(actual, f) + deviance(actual[:, :days].sum(1), f[:, :days].sum(1))
    return total / len(checks) / 2


def tune(trials: int = 40, rows: int = 800_000, threads: int = 8) -> None:
    import optuna
    import xgboost as xgb

    cfg = load_config()
    panel = panel_from_config()
    data = [prepare(panel, c, rows, 110) for c in seasons(timeline(panel.n_days, cfg))]

    def objective(trial) -> float:
        lr = trial.suggest_float("learning_rate", 0.03, 0.12, log=True)
        params = dict(
            objective="reg:tweedie", tree_method="hist", nthread=threads, seed=0, learning_rate=lr,
            max_depth=trial.suggest_int("max_depth", 6, 11),
            min_child_weight=trial.suggest_float("min_child_weight", 20, 1000, log=True),
            subsample=trial.suggest_float("subsample", 0.5, 0.95),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.3, 0.9),
            colsample_bynode=trial.suggest_float("colsample_bynode", 0.4, 1.0),
            reg_lambda=trial.suggest_float("reg_lambda", 0.5, 50, log=True),
            tweedie_variance_power=trial.suggest_float("tweedie_variance_power", 1.1, 1.6))
        trees = int(trial.suggest_float("trees_x_rate", 10, 35) / lr)
        half_life = trial.suggest_float("half_life_weeks", 15, 200, log=True)
        total = 0.0
        for i, (train, weeks_old, checks) in enumerate(data):
            train.set_weight(0.5 ** (weeks_old / half_life))
            total += score(xgb.train(params, train, trees), checks)
            trial.report(total / (i + 1), i)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return total / len(data)

    study = optuna.create_study(study_name="trees", storage=f"sqlite:///{ROOT / 'data' / 'cache' / 'tuning.db'}",
                                load_if_exists=True, sampler=optuna.samplers.TPESampler(seed=1, multivariate=True, n_startup_trials=10),
                                pruner=optuna.pruners.PercentilePruner(40, n_startup_trials=6))
    if not study.trials:
        study.enqueue_trial(dict(learning_rate=0.06, max_depth=7, min_child_weight=50, subsample=0.8, colsample_bytree=0.8,
                                 colsample_bynode=1.0, reg_lambda=2.0, tweedie_variance_power=1.3, trees_x_rate=21, half_life_weeks=100))
    study.optimize(objective, n_trials=trials, callbacks=[lambda s, t: print(
        f"trial {t.number} {t.state.name} {t.value} best {s.best_value:.5f} in {t.duration.total_seconds():.0f}s", flush=True)])
    print(study.best_params, study.best_value)
