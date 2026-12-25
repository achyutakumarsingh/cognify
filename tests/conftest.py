import numpy as np
import pandas as pd
import pytest

from cognify.data import Panel


@pytest.fixture(scope="session")
def panel():
    """Small synthetic M5-shaped panel so tests need no download."""
    rng = np.random.default_rng(0)
    n, t = 240, 760
    depts = ["FOODS_1", "FOODS_2", "HOBBIES_1", "HOUSEHOLD_1"]
    stores = ["CA_1", "TX_1", "WI_1"]
    ids = pd.DataFrame({"dept_id": [depts[i % 4] for i in range(n)], "store_id": [stores[i % 3] for i in range(n)]})
    ids["item_id"] = [f"{d}_{i:03d}" for i, d in enumerate(ids.dept_id)]
    ids["cat_id"] = ids.dept_id.str.split("_").str[0]
    ids["state_id"] = ids.store_id.str[:2]
    base = np.exp(rng.normal(0.2, 1.1, n))[:, None]
    weekly = 1 + 0.4 * np.sin(2 * np.pi * np.arange(t) / 7)
    sales = rng.negative_binomial(2, 2 / (2 + base * weekly)).astype(np.int16)
    days = t + 28
    return Panel(ids[["item_id", "dept_id", "cat_id", "store_id", "state_id"]], sales,
                 np.repeat(rng.uniform(1, 9, n)[:, None], days, 1).astype(np.float32),
                 np.datetime64("2014-01-01") + np.arange(days),
                 (rng.random((days, 4)) < 0.02).astype(np.int8), (rng.random((n, days)) < 0.3).astype(np.int8),
                 np.where(rng.random(days) < 0.05, rng.integers(1, 6, days), 0).astype(np.int16))
