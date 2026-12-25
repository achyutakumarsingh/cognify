"""Load M5 into dense arrays: one row per product-store series, one column per day."""
from __future__ import annotations

import zipfile
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

ID_COLS = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]
EVENT_TYPES = ["Sporting", "Cultural", "National", "Religious"]


@dataclass
class Panel:
    ids: pd.DataFrame       # N rows, ID_COLS
    sales: np.ndarray       # (N, T) units sold
    price: np.ndarray       # (N, T + 28) unit price, NaN before the item was listed
    dates: np.ndarray       # (T + 28,) datetime64[D]
    events: np.ndarray      # (T + 28, 4) flags in EVENT_TYPES order
    snap: np.ndarray        # (N, T + 28) SNAP food-benefit day in the series' state
    holiday: np.ndarray     # (T + 28,) which named event falls on the day, 0 for none

    @property
    def n_days(self) -> int:
        return self.sales.shape[1]

    def subset(self, rows: np.ndarray) -> "Panel":
        return Panel(self.ids.iloc[rows].reset_index(drop=True), self.sales[rows],
                     self.price[rows], self.dates, self.events, self.snap[rows], self.holiday)

    def codes(self, *columns: str) -> np.ndarray:
        """Integer code of each series' group, for one ID column or several combined."""
        known = self.__dict__.setdefault("_codes", {})
        if columns not in known:
            key = self.ids[columns[0]].astype(str)
            for c in columns[1:]:
                key = key + "|" + self.ids[c].astype(str)
            known[columns] = np.unique(key.to_numpy(str), return_inverse=True)[1]
        return known[columns]

    @cached_property
    def shelf(self) -> np.ndarray:
        """Code of each series' department within its store."""
        return self.codes("dept_id", "store_id")

    @cached_property
    def item(self) -> np.ndarray:
        return self.codes("item_id")

    @cached_property
    def shelf_sales(self) -> np.ndarray:
        """(shelves, T) daily units. Column d uses day d only, so slicing by origin stays leak-free."""
        out = np.zeros((self.shelf.max() + 1, self.n_days), np.float32)
        for g in range(len(out)):
            out[g] = self.sales[self.shelf == g].sum(0, dtype=np.float32)
        return out

    @cached_property
    def first_listed(self) -> np.ndarray:
        """First day each series had a price. Known at any origin after that day."""
        listed = np.isfinite(self.price)
        return np.where(listed.any(1), listed.argmax(1), self.price.shape[1])


def _read(archive: zipfile.ZipFile, name: str) -> pd.DataFrame:
    import pyarrow.csv as pacsv

    with archive.open(name) as handle:
        return pacsv.read_csv(handle).to_pandas()


def build_panel(zip_path: Path) -> Panel:
    with zipfile.ZipFile(zip_path) as archive:
        sales = _read(archive, "sales_train_evaluation.csv")
        calendar = _read(archive, "calendar.csv")
        prices = _read(archive, "sell_prices.csv")

    day_cols = [c for c in sales.columns if c.startswith("d_")]
    ids = sales[ID_COLS].copy()
    units = sales[day_cols].to_numpy(np.int16)
    n_all = len(calendar)

    # Prices are weekly per item and store; spread them onto days.
    weeks, week_of_day = np.unique(calendar["wm_yr_wk"].to_numpy(), return_inverse=True)
    series = pd.Index(ids["store_id"].astype(str) + "|" + ids["item_id"].astype(str))
    row = series.get_indexer(prices["store_id"].astype(str) + "|" + prices["item_id"].astype(str))
    col = np.searchsorted(weeks, prices["wm_yr_wk"].to_numpy())
    weekly = np.full((len(ids), len(weeks)), np.nan, np.float32)
    keep = row >= 0
    weekly[row[keep], col[keep]] = prices["sell_price"].to_numpy(np.float32)[keep]

    slots = [calendar[c].fillna("").astype(str).to_numpy() for c in ("event_type_1", "event_type_2")]
    events = np.stack([(slots[0] == e) | (slots[1] == e) for e in EVENT_TYPES], axis=1).astype(np.int8)
    # Days without an event come through as a missing value or the text "NA", depending on the reader.
    names = calendar["event_name_1"].astype(object).where(calendar["event_type_1"].isin(EVENT_TYPES), "").astype(str)
    holiday = np.unique(np.concatenate([[""], names]), return_inverse=True)[1][1:].astype(np.int16)
    snap_by_state = {s: calendar[f"snap_{s}"].to_numpy(np.int8) for s in ("CA", "TX", "WI")}
    snap = np.stack([snap_by_state[s] for s in ids["state_id"].astype(str)])

    return Panel(ids, units, weekly[:, week_of_day][:, :n_all],
                 pd.to_datetime(calendar["date"]).to_numpy("datetime64[D]"), events, snap, holiday)


def load_panel(zip_path: Path, cache: Path) -> Panel:
    if cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            if "holiday" in z.files:                      # caches from before this field are rebuilt
                ids = pd.DataFrame({c: z[f"id_{c}"] for c in ID_COLS})
                return Panel(ids, z["sales"], z["price"], z["dates"], z["events"], z["snap"], z["holiday"])
    if not zip_path.exists():
        raise FileNotFoundError(
            f"{zip_path} is missing. Download it with: python -m cognify.pipeline download")
    panel = build_panel(zip_path)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, sales=panel.sales, price=panel.price, dates=panel.dates, events=panel.events,
             snap=panel.snap, holiday=panel.holiday, **{f"id_{c}": panel.ids[c].to_numpy(str) for c in ID_COLS})
    return panel
