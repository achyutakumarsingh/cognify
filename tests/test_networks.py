"""Neural network checks. They run in their own process: torch and xgboost crash when loaded together on a Mac."""
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import pytest

CODE = r"""
import dataclasses, sys
import numpy as np, torch
sys.path.insert(0, "tests")
import conftest
from cognify import deep
panel = conftest.panel.__wrapped__() if hasattr(conftest.panel, "__wrapped__") else conftest.panel.__pytest_wrapped__.obj()
torch.set_num_threads(2)
cpu, origin = torch.device("cpu"), 700
scrambled = panel.sales.copy()
scrambled[:, origin:] = np.random.default_rng(1).integers(0, 500, scrambled[:, origin:].shape)
other = dataclasses.replace(panel, sales=scrambled)
a, b = deep.Series(panel, cpu), deep.Series(other, cpu)
rows = torch.arange(len(panel.ids)); at = torch.full_like(rows, origin)

# 1. nothing the networks read changes when every later sale does
for (k, x), y in zip(a.batch(rows, at).items(), b.batch(rows, at).values()):
    assert torch.equal(x, y), k
# ... and they do read the last known day
nudged = panel.sales.copy(); nudged[:, origin - 1] += 50
assert not torch.equal(a.batch(rows, at)["days"], deep.Series(dataclasses.replace(panel, sales=nudged), cpu).batch(rows, at)["days"])

for kind in ("mixer", "recurrent"):
    # 2. training up to a day gives the same network whatever sold afterwards
    one, two = (deep.fit(p, s, kind, origin, steps=6, batch=64) for p, s in ((panel, a), (other, b)))
    f, g = (deep.predict_path(n, a, origin, np.ones(len(rows), bool)) for n in (one, two))
    assert np.array_equal(f, g), kind
    # 3. forecasts are usable
    assert f.shape == (len(rows), 28) and np.isfinite(f).all() and (f > 0).all()
print("networks ok")
"""


@pytest.mark.skipif(find_spec("torch") is None, reason="torch is only needed for retraining")
def test_networks_never_see_the_future():
    run = subprocess.run([sys.executable, "-c", CODE], cwd=Path(__file__).parent.parent, capture_output=True, text=True, timeout=300)
    assert run.returncode == 0 and "networks ok" in run.stdout, run.stderr[-2000:]
