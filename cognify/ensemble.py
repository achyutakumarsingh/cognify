"""Combine the models: learn from finished forecasts how much weight each one deserves.

Weights are refitted every four weeks, per product category, using only forecasts whose
28 days had already been seen. They are never negative, and are pulled towards an equal
split, so one lucky month cannot hand everything to one model.
"""
from __future__ import annotations

import numpy as np

SPANS = (7, 10, 14, 28)            # totals the weights are judged on, in days
PULL = 0.02                        # strength of the pull towards equal weights


def _moments(paths: np.ndarray, actual: np.ndarray, power: float) -> tuple[np.ndarray, np.ndarray]:
    """Weighted least-squares totals. Errors on big sellers are scaled down to match how demand varies."""
    k = len(paths)
    xx, xy = np.zeros((k, k)), np.zeros(k)
    for days in SPANS:
        f = paths[:, :, :days].sum(2, dtype=np.float64)
        a = actual[:, :days].sum(1, dtype=np.float64)
        w = 1 / np.maximum(f.mean(0), 0.05) ** power
        scale = 1 / (w * a * a).sum()
        xx += scale * np.einsum("ir,jr->ij", f * w, f)
        xy += scale * np.einsum("ir,r->i", f * w, a)
    return xx / len(SPANS), xy / len(SPANS)


def learn_weights(paths: np.ndarray, actual: np.ndarray, groups: np.ndarray, n_groups: int, power: float = 1.5) -> np.ndarray:
    """(groups, models) weights. ``paths`` is (models, rows, 28) finished forecasts, ``actual`` (rows, 28)."""
    from scipy.optimize import nnls

    k = len(paths)
    equal = np.full(k, 1 / k)
    parts = [_moments(paths[:, groups == g], actual[groups == g], power) for g in range(n_groups)]
    everyone = tuple(sum(p[i] for p in parts) / n_groups for i in (0, 1))

    def solve(xx, xy, prior, pull):
        size = pull * np.trace(xx) / k
        root = np.linalg.cholesky(xx + size * np.eye(k)).T
        return nnls(root, np.linalg.solve(root.T, xy + size * prior))[0]

    shared = solve(*everyone, equal, PULL)
    return np.stack([solve(xx, xy, shared, PULL) for xx, xy in parts])


def combine(paths: np.ndarray, weights: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """(rows, 28) weighted sum of (models, rows, 28)."""
    return np.einsum("rk,krh->rh", weights[groups].astype(np.float32), paths)


def rolling_combination(members: np.ndarray, actual: np.ndarray, origins: np.ndarray, refits: list[int], groups: np.ndarray,
                        n_groups: int, look_back: int = 26) -> tuple[np.ndarray, np.ndarray]:
    """Combine ``members`` (models, O, N, 28) with the weights known at each refit.

    ``actual`` is (O, N, 28) daily units. Returns the combined paths and the (refits, groups, models) weights.
    """
    k = members.shape[0]
    path = np.empty(members.shape[1:], np.float32)
    history = np.empty((len(refits), n_groups, k))
    for r, refit in enumerate(refits):
        until = refits[r + 1] if r + 1 < len(refits) else np.inf
        done = np.flatnonzero(origins + 28 <= refit)[-look_back:]
        if len(done) < 2:
            history[r] = 1 / k
        else:
            history[r] = learn_weights(members[:, done].reshape(k, -1, 28), actual[done].reshape(-1, 28),
                                       np.tile(groups, len(done)), n_groups)
        for o in np.flatnonzero((origins >= refit) & (origins < until)):
            path[o] = combine(members[:, o], history[r], groups)
    return path, history
