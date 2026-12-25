"""Two neural networks that read raw sales histories, trained across every series at once.

``mixer``     dense layers over the last 16 weeks of days and the last 52 weeks (in the spirit of TiDE).
``recurrent`` a GRU that walks through the last 52 weeks one week at a time.

Both forecast all 28 days in one pass. They see no hand-made averages, so they make
different mistakes from the trees, which is what makes combining them worthwhile.

Leak-free by construction: ``Series.batch`` reads sales at days ``< origin`` only, and training
targets never reach past ``train_end``. ``tests/test_no_leakage.py`` checks both.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from .data import Panel

DAYS, WEEKS, HORIZON, YEAR = 112, 52, 28, 364
FIRST_ORIGIN = YEAR + 28


def pick_device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")


class Series:
    """The panel as tensors, able to cut out any (series, origin) example quickly."""

    def __init__(self, panel: Panel, device: torch.device):
        put = lambda a, kind=torch.float32: torch.as_tensor(np.ascontiguousarray(a), dtype=kind, device=device)
        self.device, self.n_days = device, panel.n_days
        self.sales = put(panel.sales)
        price = panel.price.copy()                       # carry the last known price over gaps
        known = np.isfinite(price)
        at = np.maximum.accumulate(np.where(known, np.arange(price.shape[1]), 0), axis=1)
        price = np.take_along_axis(price, at, 1)
        first = np.take_along_axis(price, known.argmax(1)[:, None], 1)
        self.price = put(np.log(np.maximum(np.where(np.isfinite(price), price, np.nan_to_num(first, nan=1.0)), 0.01)))
        self.listed = put(panel.first_listed, torch.long)
        self.snap = put(panel.snap)
        self.shelf, self.item = put(panel.shelf, torch.long), put(panel.item, torch.long)
        self.dept, self.store = put(panel.codes("dept_id"), torch.long), put(panel.codes("store_id"), torch.long)
        self.shelf_sales = put(panel.shelf_sales)
        order = np.argsort(panel.item, kind="stable")
        self.item_sales = put(np.add.reduceat(panel.sales[order], np.unique(panel.item[order], return_index=True)[1], axis=0, dtype=np.float32))
        self.holiday = put(panel.holiday, torch.long)
        days = panel.dates.astype("datetime64[D]")
        year = (days - days.astype("datetime64[Y]")).astype(int) / 365.25 * 2 * math.pi
        month = (days - days.astype("datetime64[M]")).astype(int) / 30.5 * 2 * math.pi
        weekday = np.eye(7)[(days.astype(np.int64) + 3) % 7]
        self.calendar = put(np.column_stack([weekday, np.sin(year), np.cos(year), np.sin(2 * year), np.cos(2 * year),
                                             np.sin(month), np.cos(month), panel.events]))
        self.sizes = dict(items=int(panel.item.max()) + 1, depts=int(self.dept.max()) + 1, stores=int(self.store.max()) + 1,
                          holidays=int(panel.holiday.max()) + 1, calendar=self.calendar.shape[1])

    @staticmethod
    def _cut(table: torch.Tensor, rows: torch.Tensor, start: torch.Tensor, length: int) -> torch.Tensor:
        return table[rows[:, None], start[:, None] + torch.arange(length, device=table.device)]

    def batch(self, rows: torch.Tensor, origin: torch.Tensor) -> dict[str, torch.Tensor]:
        """Inputs for forecasting days origin+1..origin+28. Index ``origin`` is the first unseen day."""
        past = self._cut(self.sales, rows, origin - YEAR, YEAR)
        recent = past[:, -DAYS:]
        base = 0.5 * recent[:, -28:].mean(1) + 0.3 * recent[:, -56:].mean(1) + 0.2 * recent.mean(1) + 0.03
        b = base[:, None]
        weeks = past.view(len(rows), WEEKS, 7)
        shelf_year = self._cut(self.shelf_sales, self.shelf[rows], origin - YEAR - 28, YEAR + 28)
        shelf_now = shelf_year[:, -28:].mean(1, keepdim=True) + 1
        # Same dates last year; the last three are cut short so nothing reaches past the origin.
        last_year = shelf_year[:, 28:28 + HORIZON] / (shelf_year[:, :28].mean(1, keepdim=True) + 1)
        item = self._cut(self.item_sales, self.item[rows], origin - DAYS, DAYS).view(len(rows), 16, 7).mean(2)
        price_now = self.price[rows, origin - 1][:, None]
        day = origin[:, None] + torch.arange(HORIZON, device=self.device)
        after = (day + 1).clamp(max=len(self.holiday) - 1)
        same_weekday = recent[:, -56:].reshape(len(rows), 8, 7).mean(1) / b
        past_price = self.price[rows[:, None], origin[:, None] - 1 - 7 * torch.arange(WEEKS - 1, -1, -1, device=self.device)]
        week_days = origin[:, None] - YEAR + torch.arange(YEAR, device=self.device)
        week_info = torch.stack([
            past_price - price_now,
            self.snap[rows[:, None], week_days].view(len(rows), WEEKS, 7).mean(2),
            (self.holiday[week_days] > 0).float().view(len(rows), WEEKS, 7).mean(2),
            (shelf_year[:, 28:].view(len(rows), WEEKS, 7).mean(2) / shelf_now).log().clamp(-2, 2)], dim=2)
        return dict(
            base=base,
            days=torch.log1p(recent / b),
            weeks=torch.log1p(weeks / b[:, None]),
            week_info=week_info,
            shelf=(shelf_year[:, -56:] / shelf_now - 1).clamp(-2, 3),
            item=torch.log1p(item / (item[:, -4:].mean(1, keepdim=True) + 0.03)),
            scale=torch.stack([base.log(), (item[:, -4:].mean(1) + 0.03).log() - base.log(), price_now[:, 0],
                               ((origin - self.listed[rows]).clamp(0, 1500) / 365.0),
                               (recent > 0).float().mean(1), (recent[:, -28:] > 0).float().mean(1)], dim=1),
            future=torch.cat([
                self.calendar[day], self.snap[rows[:, None], day][..., None],
                (self.price[rows[:, None], day] - price_now)[..., None].clamp(-1.5, 1.5),
                torch.log1p(same_weekday).repeat(1, 4)[..., None], last_year[..., None].clamp(0, 5),
                (torch.arange(HORIZON, device=self.device) / HORIZON).expand(len(rows), -1)[..., None]], dim=2),
            holiday=self.holiday[day], tomorrow=self.holiday[after],
            item_id=self.item[rows], dept=self.dept[rows], store=self.store[rows])

    def targets(self, rows: torch.Tensor, origin: torch.Tensor, train_end: int):
        """Actual sales for the 28 days, and which of them training is allowed to see."""
        day = origin[:, None] + torch.arange(HORIZON, device=self.device)
        allowed = day < train_end
        return self.sales[rows[:, None], day.clamp(max=self.n_days - 1)] * allowed, allowed.float()


class Block(nn.Module):
    def __init__(self, width: int, drop: float):
        super().__init__()
        self.body = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * width, width))

    def forward(self, x):
        return x + self.body(x)


class Forecaster(nn.Module):
    """A history encoder (dense or recurrent) and a shared decoder that adds what is known about each day ahead."""

    def __init__(self, kind: str, sizes: dict, width: int = 320, drop: float = 0.15, per_day: int = 24, forget_item: float = 0.3):
        super().__init__()
        self.kind, self.per_day, self.forget_item = kind, per_day, forget_item
        self.item, self.dept, self.store = nn.Embedding(sizes["items"], 16), nn.Embedding(sizes["depts"], 4), nn.Embedding(sizes["stores"], 6)
        self.holiday = nn.Embedding(sizes["holidays"], 6)
        for e in (self.item, self.dept, self.store, self.holiday):
            nn.init.normal_(e.weight, std=0.05)
        known = sizes["calendar"] + 5 + 12                 # calendar, five numbers and two holiday codes a day
        self.known = nn.Sequential(nn.Linear(known, 48), nn.GELU(), nn.Linear(48, per_day))
        fixed = 16 + 4 + 6 + 6 + 16 + HORIZON * per_day
        if kind == "mixer":
            history = DAYS + WEEKS * 5 + 56
        elif kind == "recurrent":
            history = 96 + 56 + 28
            self.week_in = nn.Sequential(nn.Linear(7 + 4, 64), nn.GELU())
            self.walk = nn.GRU(64, 96, batch_first=True)
        else:
            raise ValueError(kind)
        self.encode = nn.Sequential(nn.Linear(history + fixed, width), *[Block(width, drop) for _ in range(3)], nn.LayerNorm(width))
        self.unfold = nn.Linear(width, HORIZON * per_day)
        self.decode = nn.Sequential(nn.Linear(2 * per_day, 64), nn.GELU(), nn.Linear(64, 1))
        self.level = nn.Linear(width, 1)
        nn.init.zeros_(self.decode[-1].weight); nn.init.zeros_(self.decode[-1].bias)
        nn.init.zeros_(self.level.weight); nn.init.zeros_(self.level.bias)

    def forward(self, b: dict[str, torch.Tensor]) -> torch.Tensor:
        """Expected units on each of the next 28 days."""
        n = len(b["base"])
        item = self.item(b["item_id"])
        if self.training:                                  # hide the product's name now and then, so the
            item = item * (torch.rand(n, 1, device=item.device) > self.forget_item)   # net reads its history instead
        ahead = self.known(torch.cat([b["future"], self.holiday(b["holiday"]), self.holiday(b["tomorrow"])], 2))
        if self.kind == "mixer":
            history = [b["days"], b["weeks"].mean(2), b["week_info"].flatten(1), b["shelf"]]
        else:
            seen = self.walk(self.week_in(torch.cat([b["weeks"], b["week_info"]], 2)))[0]
            history = [seen[:, -1], b["shelf"], b["days"][:, -28:]]
        z = self.encode(torch.cat(history + [b["item"], b["scale"], item, self.dept(b["dept"]),
                                             self.store(b["store"]), ahead.flatten(1)], 1))
        daily = self.decode(torch.cat([self.unfold(z).view(n, HORIZON, self.per_day), ahead], 2))[..., 0]
        return b["base"][:, None] * torch.exp((daily + self.level(z)).clamp(-3, 3))


def tweedie(actual: torch.Tensor, forecast: torch.Tensor, power: float) -> torch.Tensor:
    f = forecast + 1e-4
    return f ** (2 - power) / (2 - power) - actual * f ** (1 - power) / (1 - power)


def fit(panel: Panel, series: Series, kind: str, train_end: int, steps: int, seed: int = 0, start: Forecaster | None = None,
        batch: int = 2048, rate: float = 2e-3, half_life_days: float = 500, power: float = 1.5, log=None) -> Forecaster:
    """Train on random (series, day) examples whose targets are on or before ``train_end``.

    Pass ``start`` to continue from an earlier fit: that is how the four-weekly refits stay quick.
    """
    torch.manual_seed(seed + train_end)
    rng = np.random.default_rng(seed + train_end)
    device = series.device
    net = Forecaster(kind, series.sizes).to(device)
    if start is not None:
        net.load_state_dict(start.state_dict())
    average = {k: v.detach().clone() for k, v in net.state_dict().items()}
    decay = [p for p in net.parameters() if p.ndim > 1]
    rest = [p for p in net.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=0.02), dict(params=rest, weight_decay=0.0)], lr=rate)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, rate, total_steps=steps, pct_start=0.15 if start is None else 0.05,
                                               div_factor=20 if start is None else 4, final_div_factor=50)
    origins = np.arange(FIRST_ORIGIN, train_end - 6)            # any day of the week, at least 7 days of targets
    chance = 0.5 ** ((train_end - origins) / half_life_days)
    chance /= chance.sum()
    listed = panel.first_listed
    net.train()
    for step in range(steps):
        t = rng.choice(origins, batch, p=chance)
        i = rng.integers(0, len(listed), batch)
        ok = listed[i] < t - 28
        i, t = i[ok], t[ok]
        rows, origin = torch.as_tensor(i, device=device), torch.as_tensor(t, device=device)
        b = series.batch(rows, origin)
        actual, allowed = series.targets(rows, origin, train_end)
        live = (b["days"].amax(1) > 0).float()[:, None]
        f = net(b)
        w = allowed * live
        daily = (tweedie(actual, f, power) * w).sum() / w.sum()
        whole = w[:, 9]                                          # the 10-day total an order has to cover
        window = (tweedie(actual[:, :10].sum(1), f[:, :10].sum(1), power) * whole).sum() / whole.sum()
        loss = daily + 0.1 * window
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); plan.step()
        keep = min(0.995, (step + 1) / (step + 10))
        with torch.no_grad():
            for k, v in net.state_dict().items():
                average[k].lerp_(v, 1 - keep)
        if log and (step + 1) % 250 == 0:
            log(step + 1, float(loss.detach()))
    net.load_state_dict(average)                                 # averaged weights forecast better than the last ones
    return net.eval()


@torch.no_grad()
def predict_path(net: Forecaster, series: Series, origin: int, active: np.ndarray, batch: int = 8192) -> np.ndarray:
    out = np.zeros((len(active), HORIZON), np.float32)
    rows = np.flatnonzero(active)
    for k in range(0, len(rows), batch):
        i = torch.as_tensor(rows[k:k + batch], device=series.device)
        out[rows[k:k + batch]] = net(series.batch(i, torch.full_like(i, origin))).float().cpu().numpy()
    return out
