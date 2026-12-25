"""Train every model on the same schedule and keep what each one forecast.

A model refitted on day T forecasts the four weekly origins T, T+7, T+14 and T+21, and has
seen no sale after T. Each result is saved on its own, so a stopped run picks up where it left off.

    python -m cognify.contest trees      # needs xgboost
    python -m cognify.contest networks   # needs torch, uses the GPU if there is one

The two run as separate programs because xgboost and torch bring their own copies of the same
threading library, and loading both in one process crashes on a Mac. Run them side by side.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .config import ROOT, load_config
from .features import origin_stats
from .pipeline import panel_from_config, timeline

RUNS = ROOT / "data" / "cache" / "runs"
TREES = ("trees", "specialists")
NETWORKS = ("mixer", "recurrent")
LEARNED = TREES + NETWORKS


def origins_of(refit: int, tl: dict) -> list[int]:
    """The weekly origins a refit serves. The last refit also forecasts from today."""
    following = [t for t in tl["refits"] if t > refit]
    return [t for t in tl["origins"] if t >= refit and (not following or t < following[0])]


def _file(name: str, refit: int) -> Path:
    return RUNS / f"{name}_{refit}.npz"


def save(name: str, refit: int, origins: list[int], paths: np.ndarray) -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    partial = _file(name, refit).with_suffix(".tmp.npz")
    np.savez(partial, origins=np.array(origins), paths=paths.astype(np.float16))
    partial.rename(_file(name, refit))


def load(name: str, refit: int) -> tuple[np.ndarray, np.ndarray]:
    with np.load(_file(name, refit)) as z:
        return z["origins"], z["paths"].astype(np.float32)


def claim(family: str, cfg: dict, fresh: bool = False) -> None:
    """Refuse to add to saved forecasts that were made with different settings."""
    names, record = (TREES if family == "trees" else NETWORKS), RUNS / f"{family}.json"
    used = dict(settings=cfg[family], schedule=cfg["backtest"], seed=cfg["seed"])
    if fresh:
        for name in names:
            for old in RUNS.glob(f"{name}_*"):
                old.unlink()
    elif record.exists() and json.loads(record.read_text()) != used:
        raise SystemExit(f"config/engine.yaml has changed since these {family} were trained. "
                         f"Start over with: python -m cognify.contest {family} --fresh")
    RUNS.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(used, indent=1))


def run_trees(threads: int = 8, fresh: bool = False) -> None:
    from .model import predict_path, train

    cfg = load_config()
    claim("trees", cfg, fresh)
    settings, panel = cfg["trees"], panel_from_config()
    settings = dict(settings, params=dict(settings["params"], nthread=threads))
    tl, category = timeline(panel.n_days, cfg), panel.codes("cat_id")
    for refit in tl["refits"]:
        origins, stats = origins_of(refit, tl), None
        for name in TREES:
            if _file(name, refit).exists():
                continue
            t0 = time.time()
            stats = stats or [origin_stats(panel, t) for t in origins]
            paths = np.zeros((len(origins), len(panel.ids), 28), np.float32)
            crews = [None] if name == "trees" else [category == c for c in np.unique(category)]
            for crew in crews:
                part = settings if crew is None else dict(settings, rows=int(settings["rows"] * crew.mean() * settings["specialist_share"]))
                booster = train(panel, refit, part, cfg["seed"], crew)
                for k, s in enumerate(stats):
                    paths[k] += predict_path(booster, panel, s, members=crew)
                if name == "trees" and refit == tl["refits"][-1]:
                    booster.save_model(RUNS / "trees_latest.ubj")
            save(name, refit, origins, paths)
            print(f"{name} refitted on day {refit} in {time.time() - t0:.0f}s", flush=True)


def run_networks(kinds=NETWORKS, fresh: bool = False) -> None:
    import torch

    from . import deep

    cfg = load_config()
    claim("networks", cfg, fresh)
    settings, panel = cfg["networks"], panel_from_config()
    tl, device = timeline(panel.n_days, cfg), deep.pick_device()
    series = deep.Series(panel, device)
    for kind in kinds:
        net = None
        for refit in tl["refits"]:
            weights = RUNS / f"{kind}_{refit}.pt"
            if weights.exists() and _file(kind, refit).exists():
                net = deep.Forecaster(kind, series.sizes).to(device)
                net.load_state_dict(torch.load(weights, map_location=device))
                continue
            t0 = time.time()
            first = net is None
            net = deep.fit(panel, series, kind, refit, settings["first_steps"] if first else settings["refit_steps"], cfg["seed"],
                           start=net, batch=settings["batch"][kind], rate=settings["first_rate"] if first else settings["refit_rate"],
                           half_life_days=settings["half_life_days"] if first else settings["refit_half_life_days"])
            origins = origins_of(refit, tl)
            paths = np.stack([deep.predict_path(net, series, t, origin_stats(panel, t).active) for t in origins])
            RUNS.mkdir(parents=True, exist_ok=True)
            torch.save(net.state_dict(), weights)
            save(kind, refit, origins, paths)
            print(f"{kind} refitted on day {refit} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("family", choices=["trees", "networks"])
    parser.add_argument("--only", choices=NETWORKS, help="train a single network")
    parser.add_argument("--fresh", action="store_true", help="discard saved forecasts of this family and start over")
    args = parser.parse_args()
    if args.family == "trees":
        run_trees(fresh=args.fresh)
    else:
        run_networks((args.only,) if args.only else NETWORKS, args.fresh)
