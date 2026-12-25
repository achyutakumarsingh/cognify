"""Combine the models, calibrate them, replay the policies on unseen weeks and write artifacts/."""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from . import classic, contest
from . import conformal as cf
from .config import ARTIFACTS, load_config
from .data import Panel
from .engine import POLICIES, Engine, Policy
from .ensemble import rolling_combination
from .features import OriginStats, origin_stats
from .metrics import deviance, pinball, wape
from .pipeline import panel_from_config, timeline
from .uncertainty import formula_scale, rolling_scale

HISTORY_DAYS = 196                      # daily sales shipped with the app
CHECK_LEVELS = (0.5, 0.8, 0.9, 0.95, 0.975)


@dataclass
class Rolling:
    """Every rolling forecast up to day ``today``, and what was known when each was made."""
    panel: Panel                 # cut off at ``today``: nothing later can be read by mistake
    today: int
    kept: np.ndarray             # rows of the full panel that were on sale throughout the scored weeks
    origins: np.ndarray
    refits: list[int]
    names: list[str]
    members: np.ndarray          # (models, O, N, 28)
    stats: list[OriginStats]
    actual: np.ndarray           # (O, N, 28) units sold, NaN after ``today``

    @property
    def cum(self) -> np.ndarray:
        return np.cumsum(self.actual, axis=2)


def gather(full: Panel, today: int, weeks: int, names: list[str], tl: dict) -> Rolling:
    """Load the saved forecasts of ``names`` for all origins up to ``today``, the last ``weeks`` of which are scored."""
    origins = np.array([t for t in tl["origins"] if t <= today])
    refits = [t for t in tl["refits"] if t < today]
    scored = origins >= today - 7 * weeks
    cut = Panel(full.ids, full.sales[:, :today], full.price, full.dates, full.events, full.snap, full.holiday)
    kept = np.ones(len(full.ids), bool)
    for t in origins[scored]:
        kept &= origin_stats(cut, t).active
    kept = np.flatnonzero(kept)
    # Averages across stores and departments are taken over all products, then cut down to the kept ones.
    stats = [_rows_of(origin_stats(cut, t), kept) for t in origins]
    panel = cut.subset(kept)
    panel.shelf, panel.item = cut.shelf[kept], cut.item[kept]          # keep the codes the averages were stored under
    for column in ("dept_id", "store_id", "cat_id"):
        panel.__dict__.setdefault("_codes", {})[(column,)] = cut.codes(column)[kept]
    members = np.zeros((len(names), len(origins), len(kept), 28), np.float16)
    for m, name in enumerate(names):
        if name in classic.MAKERS:
            for o in range(len(origins)):
                members[m, o] = classic.MAKERS[name](panel, stats[o])
            continue
        for refit in refits:
            at, paths = contest.load(name, refit)
            for k in np.flatnonzero(at <= today):
                members[m, np.flatnonzero(origins == at[k])[0]] = paths[k][kept]
    actual = np.full((len(origins), len(kept), 28), np.nan, np.float32)
    for o, t in enumerate(origins):
        part = panel.sales[:, t:t + 28]
        actual[o, :, :part.shape[1]] = part
    return Rolling(panel, today, kept, origins, refits, names, members, stats, actual)


def _rows_of(s: OriginStats, rows: np.ndarray) -> OriginStats:
    return OriginStats(s.origin, s.level[rows], s.weekday_mean[rows], s.weekday_near[rows], s.weekday_last[rows], s.shelf_weekday,
                       s.shelf_last_year, s.recent_price[rows], s.origin_price[rows], s.active[rows])


@dataclass
class Design:
    """One way of turning the saved forecasts into decisions."""
    path: np.ndarray             # (O, N, 28)
    scale: np.ndarray            # (O, N, knots)
    weights: np.ndarray          # (refits, categories, models)
    spread_model: object = None


def design(r: Rolling, cfg: dict, use: list[str] | None = None, learned_spread: bool = True) -> Design:
    pick = [r.names.index(n) for n in (use or r.names)]
    members, category = r.members[pick], r.panel.codes("cat_id")
    path, weights = rolling_combination(members, r.actual, r.origins, r.refits, category, category.max() + 1)
    if learned_spread:
        scale, model = rolling_scale(r.panel, r.stats, members, path, r.cum, r.origins, r.refits, cfg["spread"], cfg["seed"])
        return Design(path, scale, weights, model)
    return Design(path, formula_scale(r.stats, path, r.cum, r.origins, int(r.refits[len(r.refits) // 2])), weights)


def engine_for(r: Rolling, d: Design, weeks: int, calibration_weeks: int) -> Engine:
    first = int(np.flatnonzero(r.origins == r.today - 7 * weeks)[0])
    groups = cf.volume_band(d.path) + 5 * r.panel.codes("cat_id")[None, :]
    groups = np.where(np.stack([s.active for s in r.stats]), groups, -1)      # a product not yet on sale teaches nothing
    tables = calibrate(d.path, d.scale, r.origins, r.cum, groups, 15, r.origins[first:], calibration_weeks)
    series = r.panel.ids.copy()
    series["price"] = r.panel.price[:, r.today - 1].astype(np.float32)
    level = lambda name: np.stack([s[name] for s in r.stats[first:]])
    return Engine(series, r.origins[first:], d.path[first:], level("mean_28"), level("std_28"), r.panel.sales[:, -HISTORY_DAYS:],
                  tables, d.scale[first:], r.panel.dates[r.today - 1])


def calibrate(path, scale, origins, actual_cum, groups, n_groups, decision_origins, weeks):
    """Score-quantile tables for every decision origin and window length.

    An origin only counts once its whole window has been observed. Rows with group -1 are ignored.
    """
    horizon = path.shape[2]
    cum = np.cumsum(path, axis=2)
    tables = np.empty((len(decision_origins), horizon, n_groups, len(cf.LEVELS)), np.float32)

    def one(days: int) -> None:
        scores = (actual_cum[:, :, days - 1] - cum[:, :, days - 1]) / cf.spread_for(scale, days)
        for i, t in enumerate(decision_origins):
            done = np.flatnonzero(origins + days <= t)[-weeks:]
            g = groups[done].ravel()
            tables[i, days - 1] = cf.score_quantiles(scores[done].ravel()[g >= 0], g[g >= 0], n_groups)

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(one, range(1, horizon + 1)))
    return tables


def accuracy(r: Rolling, paths: dict[str, np.ndarray], weeks: int, days: int) -> dict:
    """Error of each forecast on days no model had seen. ``paths`` maps a name to (O, N, 28)."""
    scored = [o for o in range(len(r.origins)) if r.today - 7 * weeks <= r.origins[o] < r.today]
    begin = r.origins[scored[0]]
    steps = np.diff(r.panel.sales[:, begin - 365:begin].astype(np.float32), axis=1)
    scale = np.sqrt((steps ** 2).mean(1))
    out = {}
    for name, path in paths.items():
        totals = dict(miss=0.0, sold=0.0, bias=0.0)
        square, count, wins = np.zeros(path.shape[1]), 0, []
        for o in scored:
            seen = int(min(28, r.today - r.origins[o]))
            a, f = r.actual[o][:, :seen], path[o][:, :seen].astype(np.float32)
            totals["miss"] += np.abs(a - f).sum(dtype=float); totals["sold"] += a.sum(dtype=float); totals["bias"] += (f - a).sum(dtype=float)
            square += ((a - f) ** 2).sum(1); count += seen
            if seen >= days:
                wins.append((a[:, :days].sum(1), f[:, :days].sum(1)))
        a, f = (np.concatenate(w) for w in zip(*wins))
        ok = scale > 0
        out[name] = dict(daily_wape=totals["miss"] / totals["sold"], window_wape=wape(a, f), window_deviance=deviance(a, f),
                         bias=totals["bias"] / totals["sold"], rmsse=float(np.mean(np.sqrt(square[ok] / count) / scale[ok])))
    return out


def calibration_report(e: Engine, actual_cum, policy: Policy) -> dict:
    """How often stock lasted the window, for the whole units each method would really hold."""
    days = policy.window

    def held(kind: str, level: float) -> np.ndarray:
        p = Policy(policy.lead, policy.review, policy.holding, policy.stockout, level)
        return np.stack([e.target_stock(o, p, kind) for o in usable])

    usable = [o for o in range(len(e.origins) - 1) if np.isfinite(actual_cum[o, 0, days - 1])]
    a = np.stack([actual_cum[o, :, days - 1] for o in usable])
    band = np.stack([cf.volume_band(e.path[o]) for o in usable])
    rows, by_band = [], []
    for level in CHECK_LEVELS:
        ours, book = held("cognify", level), held("textbook", level)
        rows.append(dict(level=level, cognify=float((a <= ours).mean()), textbook=float((a <= book).mean()),
                         cognify_loss=pinball(a, ours, level), textbook_loss=pinball(a, book, level)))
        for b, label in enumerate(cf.VOLUME_LABELS):
            m = band == b
            by_band.append(dict(level=level, band=label, windows=int(m.sum()), cognify=float((a <= ours)[m].mean()),
                                textbook=float((a <= book)[m].mean())))
    curve = [dict(level=q / 100, **{k: round(float((a <= held(k, q / 100)).mean()), 4) for k in ("cognify", "textbook")})
             for q in range(50, 100)]
    central = []
    for width in (0.8, 0.9):
        lo = np.stack([e.quantile(o, days, (1 - width) / 2) for o in usable])
        hi = np.stack([e.quantile(o, days, (1 + width) / 2) for o in usable])
        central.append(dict(width=width, coverage=float(((a >= np.floor(lo)) & (a <= hi)).mean())))
    by_week = [dict(date=str(e.last_date - np.timedelta64(int(e.origins[-1] - e.origins[o]), "D")),
                    cognify=float((actual_cum[o, :, days - 1] <= e.quantile(o, days, 0.9)).mean())) for o in usable]
    return dict(window_days=days, windows=int(a.size), levels=rows, curve=curve, by_band=by_band, central=central, by_week=by_week)


def fair_comparison(e: Engine, policy: Policy) -> dict:
    """Two stricter tests than "same settings": same service, and each method at its own best setting.

    Both let the textbook method pick its safety level with hindsight, which a
    planner could not do, so they understate our advantage if anything.
    """
    def sweep(kind, levels):
        runs = [e.compare(Policy(policy.lead, policy.review, policy.holding, policy.stockout, q), (kind,))[kind]
                for q in levels]
        return {k: np.array([r[k] for r in runs]) for k in ("fill_rate", "stock_value", "total_cost")}

    ours = sweep("cognify", (0.7, 0.8, 0.85, 0.9, 0.925, 0.95, 0.96, 0.97, 0.98, 0.99, 0.995))
    book = sweep("textbook", (0.8, 0.9, 0.95, 0.975, 0.99, 0.995, 0.998, 0.999, 0.9995, 0.9999))
    same_service = [dict(fill_rate=float(f), cognify_stock=float(np.interp(f, ours["fill_rate"], ours["stock_value"])),
                         textbook_stock=float(s))
                    for f, s in zip(book["fill_rate"], book["stock_value"])
                    if ours["fill_rate"][0] <= f <= ours["fill_rate"][-1]]
    return dict(same_service=same_service, cognify_best_cost=float(ours["total_cost"].min()),
                textbook_best_cost=float(book["total_cost"].min()))


def trial_run(cfg: dict, panel: Panel, tl: dict, weeks: int | None = None) -> dict:
    """Compare designs on the contest weeks, which end the day before the published test begins."""
    b, policy = cfg["backtest"], Policy.default()
    r = gather(panel, tl["first_test"], b["contest_weeks"], [*classic.MAKERS, *contest.LEARNED], tl)
    learned = list(contest.LEARNED)
    trials = {
        "trees only, formula for spread": (["trees"], False),
        "trees only, learned spread": (["trees"], True),
        "all learned models, formula for spread": (learned, False),
        "all learned models, learned spread": (learned, True),
        "learned and classic models, learned spread": ([*learned, "smoothing", "intermittent"], True),
    }
    out, paths = {}, {n: m for n, m in zip(r.names, r.members)}
    for name, (use, spread) in trials.items():
        t0 = time.time()
        d = design(r, cfg, use, spread)
        e = engine_for(r, d, b["contest_weeks"], b["calibration_weeks"])
        paths[name] = d.path
        first = len(r.origins) - len(e.origins)
        losses, covers = {}, {}
        for level in (0.9, 0.95, 0.975):
            done = [o for o in range(len(e.origins) - 1) if e.origins[o] + policy.window <= r.today]
            q = np.stack([e.quantile(o, policy.window, level) for o in done])
            actual = np.stack([r.cum[first + o][:, policy.window - 1] for o in done])
            losses[level], covers[level] = pinball(actual, q, level), float((actual <= q).mean())
        kinds = ("cognify",) if out else ("cognify", "textbook")      # the textbook method is the same in every trial
        cost = {k: v["total_cost"] for k, v in e.compare(policy, kinds).items()}
        out[name] = dict(pinball=losses, coverage=covers, cost=cost, weights=d.weights[-1].round(3).tolist(), seconds=round(time.time() - t0))
        print(name, json.dumps(out[name]), flush=True)
    out["accuracy"] = accuracy(r, paths, b["contest_weeks"], policy.window)
    for n, v in out["accuracy"].items():
        print(f"{n:44s}", " ".join(f"{k}={x:.4f}" for k, x in v.items()), flush=True)
    return out


MODEL_NAMES = [*classic.MAKERS, *contest.LEARNED]


def publish() -> Engine:
    """Score the chosen design on the test weeks and write everything the app reads."""
    cfg, t0 = load_config(), time.time()
    b, policy = cfg["backtest"], Policy.default()
    panel = panel_from_config()
    tl = timeline(panel.n_days, cfg)
    r = gather(panel, tl["today"], b["test_weeks"], MODEL_NAMES, tl)
    print(f"{len(r.kept):,} of {len(panel.ids):,} series were on sale through the whole test period", flush=True)
    d = design(r, cfg, cfg["ensemble"]["models"])
    print(f"combined {len(cfg['ensemble']['models'])} models in {time.time() - t0:.0f}s", flush=True)
    e = engine_for(r, d, b["test_weeks"], b["calibration_weeks"])
    e.reasons = today_reasons(r)

    # Report on what the app will load, not on the higher-precision copy in memory.
    e.save()
    e = Engine.load()
    first = len(r.origins) - len(e.origins)
    results = e.compare(policy)
    grid = [dict(holding=h, stockout=s, **{k: v["total_cost"] for k, v in
                 e.compare(Policy(policy.lead, policy.review, h, s)).items()})
            for h in (0.005, 0.01, 0.02, 0.05) for s in (0.2, 0.4, 0.8)]
    by_cat = {}
    replays = {k: e.replay(policy, k) for k in POLICIES}
    for c in np.unique(e.series["cat_id"].astype(str)):
        m = (e.series["cat_id"].astype(str) == c).to_numpy()
        by_cat[c] = {k: dict(fill_rate=1 - float(x.lost[m].sum() / x.demand[m].sum()),
                             total_cost=float((x.unit_days[m] * e.price[m]).sum() * policy.holding / 7
                                              + (x.lost[m] * e.price[m]).sum() * policy.stockout))
                     for k, x in replays.items()}
    date = lambda t: str(r.panel.dates[t - 1])
    categories = [c.capitalize() for c in np.unique(r.panel.ids["cat_id"].to_numpy(str))]
    e.report = dict(
        policy=dict(lead=policy.lead, review=policy.review, holding=policy.holding, stockout=policy.stockout,
                    level=policy.target_level),
        period=dict(first_day=str(r.panel.dates[tl["first_test"]]), last_day=date(r.today), days=e.test_days,
                    warmup_days=b["warmup_days"], settings_fixed=date(tl["first_test"])),
        portfolio=dict(series=len(e.series), series_total=len(panel.ids), items=int(e.series["item_id"].nunique()),
                       stores=int(e.series["store_id"].nunique())),
        model=model_facts(r, d, cfg, categories, date),
        accuracy=accuracy(r, {"cognify": d.path, **dict(zip(r.names, r.members))}, b["test_weeks"], policy.window),
        spread=spread_check(r, d, e, first, cfg, policy.window),
        calibration=calibration_report(e, r.cum[first:], policy),
        policies=results, by_category=by_cat, cost_grid=grid,
        frontier=e.frontier(policy).to_dict("records"), fair=fair_comparison(e, policy))
    e.save()
    size = sum(f.stat().st_size for f in ARTIFACTS.iterdir()) / 1e6
    print(f"wrote {ARTIFACTS} ({size:.1f} MB) in {time.time() - t0:.0f}s")
    return e


def model_facts(r: Rolling, d: Design, cfg: dict, categories: list[str], date) -> dict:
    import xgboost as xgb

    trees = xgb.Booster(model_file=contest.RUNS / "trees_latest.ubj")
    share = lambda gain: sorted(((k, v / sum(gain.values())) for k, v in gain.items()), key=lambda kv: -kv[1])
    used = cfg["ensemble"]["models"]
    return dict(
        models=used, refits=[date(t) for t in r.refits], weights={c: d.weights[:, i].round(4).tolist() for i, c in enumerate(categories)},
        trained=len(r.refits) * sum({"trees": 1, "specialists": len(categories)}.get(n, 1) for n in used) + len(r.refits) - 1,
        rows=cfg["trees"]["rows"], origins=cfg["trees"]["origins"], trees=cfg["trees"]["trees"], inputs=trees.num_features(),
        importance=share(trees.get_score(importance_type="total_gain")),
        spread_importance=share(d.spread_model.get_score(importance_type="total_gain")))


def spread_check(r: Rolling, d: Design, e: Engine, first: int, cfg: dict, days: int) -> dict:
    """What learning the spread adds over version 1's formula, everything else being equal."""
    b = cfg["backtest"]
    plain = Design(d.path, formula_scale(r.stats, d.path, r.cum, r.origins, int(e.origins[0])), d.weights)
    rival = engine_for(r, plain, b["test_weeks"], b["calibration_weeks"])
    done = [o for o in range(len(e.origins) - 1) if e.origins[o] + days <= r.today]
    actual = np.stack([r.cum[first + o][:, days - 1] for o in done])
    loss = lambda x, level: pinball(actual, np.stack([x.quantile(o, days, level) for o in done]), level)
    cost = {k: x.compare(Policy.default(), ("cognify",))["cognify"]["total_cost"] for k, x in (("learned", e), ("formula", rival))}
    return {"cost": cost, **{str(level): dict(learned=loss(e, level), formula=loss(rival, level)) for level in CHECK_LEVELS}}


def today_reasons(r: Rolling) -> np.ndarray:
    """(N, reasons) what moves today's tree forecast away from each product's recent average."""
    import xgboost as xgb

    from .explain import reasons

    trees, stats = xgb.Booster(model_file=contest.RUNS / "trees_latest.ubj"), r.stats[-1]
    rows = np.arange(len(r.kept))
    return np.concatenate([reasons(trees, r.panel, stats, part, (4, 7, 10)) for part in np.array_split(rows, 12)])
