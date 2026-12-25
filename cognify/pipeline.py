"""Command line entry point.

    python -m cognify.pipeline download   # fetch the public M5 data (50 MB)
    python -m cognify.pipeline tune       # optional: search for tree settings
    python -m cognify.pipeline forecast   # train every model on the rolling schedule; can be stopped and resumed
    python -m cognify.pipeline choose     # optional: compare designs on the weeks before the test
    python -m cognify.pipeline publish    # combine, calibrate, replay the test weeks, write artifacts/
    python -m cognify.pipeline all        # forecast, then publish
"""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import urllib.request

from .config import ROOT, load_config
from .data import Panel, load_panel

URL = "https://github.com/Nixtla/m5-forecasts/raw/main/datasets/m5.zip"
SHA256 = "cc704ba15d6802f8262e6ec7d4c6041e4ad6366a94365e8c84f721e450eed774"


def download() -> None:
    target = ROOT / load_config()["data"]["zip"]
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(".part")
        urllib.request.urlretrieve(URL, partial)
        digest = hashlib.sha256(partial.read_bytes()).hexdigest()
        if digest != SHA256:
            partial.unlink()
            raise RuntimeError(f"unexpected checksum {digest} for {URL}")
        partial.rename(target)
    print(f"ready: {target}")


def panel_from_config() -> Panel:
    d = load_config()["data"]
    return load_panel(ROOT / d["zip"], ROOT / d["cache"])


def timeline(n_days: int, cfg: dict) -> dict:
    """Weekly origins, and the days models are refitted. Periods run in order:

    ..contest_start           tree settings are searched on weeks that finish here
    first_refit..             rolling forecasts begin; the first ones only teach the weights and the spread model
    first_contest..first_test ordering decisions replayed to choose between designs
    first_test..n_days        scored once, for the published results
    """
    b, horizon = cfg["backtest"], cfg["forecast"]["horizon"]
    warm = horizon + 7 * (b["calibration_weeks"] - 1)          # finished windows needed before a first decision
    first_test = n_days - 7 * b["test_weeks"]
    first_contest = first_test - 7 * b["contest_weeks"]
    contest_start = first_contest - warm
    first_refit = contest_start - 7 * b["teaching_weeks"]
    return dict(contest_start=contest_start, first_refit=first_refit, first_contest=first_contest, first_test=first_test,
                today=n_days, refits=list(range(first_refit, n_days, 7 * b["refit_weeks"])),
                origins=list(range(first_refit, n_days + 1, 7)),
                contest_origins=list(range(first_contest, first_test, 7)),
                test_origins=list(range(first_test, n_days, 7)))


def run(*command: str) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-m", *command], cwd=ROOT)


def forecast() -> None:
    """Train everything. Trees use the processor and networks the GPU, so the two run side by side."""
    jobs = [run("cognify.contest", "trees"), run("cognify.contest", "networks")]
    if any([job.wait() for job in jobs]):
        raise SystemExit("training stopped early; run the same command again to continue where it left off")


STAGES = ("download", "tune", "forecast", "choose", "publish", "all")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=STAGES)
    stage = parser.parse_args().stage
    if stage == "download":
        download()
    if stage == "tune":
        from .tune import tune
        tune()
    if stage in ("forecast", "all"):
        forecast()
    if stage == "choose":
        from .publish import trial_run
        cfg, panel = load_config(), panel_from_config()
        trial_run(cfg, panel, timeline(panel.n_days, cfg))
    if stage in ("publish", "all"):
        from .publish import publish
        publish()


if __name__ == "__main__":
    main()
