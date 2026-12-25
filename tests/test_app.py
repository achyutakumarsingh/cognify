"""Opens every page on the published artifacts and uses its controls."""
import json

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from cognify.config import ARTIFACTS
from cognify.engine import Engine, Policy
from cognify.explain import REASONS
from cognify.insights import demo_cases, product_reasons
from dashboard.data_loader import orders, report

pytestmark = pytest.mark.skipif(not (ARTIFACTS / "engine.npz").exists(), reason="run the pipeline first")


def page(module):
    at = AppTest.from_string(f"from dashboard{module} import render\nrender()", default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def html(at):
    """What the page says, including our own markup around the 3D scenes."""
    return " ".join([str(e.proto.body) for e in at.main if e.type == "html"] + [m["html"] for m in stages(at).values()])


def stages(at):
    """The 3D scenes on the page, by the key each was given."""
    return {e.proto.id.split("-", 2)[2]: json.loads(e.proto.json) for e in at.main if e.type == "bidi_component" and e.proto.component_name == "stage"}


def level(at, key):
    return stages(at)[key]["scenes"]["only"]["items"][0]["level"]


def press(at, label):
    next(b for b in at.button if b.label == label).click().run()
    assert not at.exception, at.exception


def test_landing():
    at = page(".landing")
    assert "know when they don’t know" in html(at) and "cheaper to keep the shelves full" in html(at)


def test_the_shelves_show_real_stock():
    at, o = page(".landing"), orders(Policy.default(), None)
    scenes = {k: v["scenes"] for k, v in stages(at).items()}
    drawn = {i["shape"]: i["level"] for row in scenes["shelf3d"]["only"]["rows"] for i in row}
    have, need = (o.on_hand + o.on_order).clip(upper=o.target_stock).groupby(o.dept_id).sum(), o.target_stock.groupby(o.dept_id).sum()
    assert drawn == pytest.approx((have / need).to_dict(), abs=1e-3)
    wall = scenes["close_wall"]["only"]["items"]
    assert len(wall) == 100 and abs(sum(empty for _, empty in wall) - 100 * (o.risk == "High").mean()) <= 4
    r = report()["policies"]
    textbook, ours = (i["level"] for i in scenes["results"]["missed"]["items"])
    assert textbook == 1 and ours == pytest.approx(r["cognify"]["stockout_cost"] / r["textbook"]["stockout_cost"], abs=1e-3)


def test_every_scene_can_be_read_aloud_and_drawn_flat():
    for module in (".landing", ".pages.p1_executive_overview", ".pages.p2_risk_operations", ".pages.p3_scenario_simulator"):
        scenes = [s for m in stages(page(module)).values() for s in m["scenes"].values()]
        assert scenes and all(s["label"] and "<img" in s["flat"] for s in scenes)


def test_landing_demo_uses_the_stock_the_engine_would_order():
    e, p = Engine.load(), Policy.default()
    demo = demo_cases(e, p, n=6)
    first = {d: o for o, d in enumerate(pd.date_range(end=e.last_date, periods=len(e.origins), freq="7D") + pd.Timedelta(days=1))}
    for case in demo["cases"]:
        o, i = first[pd.Timestamp(case["date"])], case["series"]
        assert case["stock"][45] == e.target_stock(o, Policy(p.lead, p.review, level=0.95))[i]
        assert len(case["dots"]) == 100 and case["dots"] == sorted(case["dots"])
        assert abs(sum(v <= case["stock"][40] for v in case["dots"]) - 90) <= 8


def test_a_shared_target_spends_a_budget_better_on_real_sales():
    """Checked on what customers bought, not on the model's own estimate of it."""
    e, p = Engine.load(), Policy.default()
    first, lost = e.sales.shape[1] - e.test_days, np.zeros(3)
    for o in range(11):
        sold = e.sales[:, first + 7 * o:first + 7 * o + p.window].sum(1)
        target = e.target_stock(o, p)
        have = np.floor(target * np.random.default_rng(o).uniform(0, 1, len(target)))     # shelves in every state
        need = np.maximum(target - have, 0)
        budget = float((need * e.price).sum()) / 2
        _, shared, _ = e.fit_budget(o, p, have, need, budget)
        rank = np.argsort(-e.expected_short(o, p.window, have.astype(np.float32)) * e.price)
        biggest = np.zeros_like(need)
        fits = rank[np.cumsum((need * e.price)[rank]) <= budget]
        biggest[fits] = need[fits]                                                        # biggest risks in full
        assert (shared * e.price).sum() <= budget
        lost += [(np.maximum(sold - have - u, 0) * e.price).sum() for u in (shared, np.floor(need / 2), biggest)]
    assert lost[0] < 0.75 * lost[1] and lost[0] < 0.5 * lost[2]


def test_promises_are_measured_on_whole_units_for_both_methods():
    """The textbook method must be credited with the stock it would really hold."""
    e, p = Engine.load(), Policy.default()
    first = e.sales.shape[1] - e.test_days
    held = {k: [] for k in ("cognify", "textbook")}
    for o in range(11):
        sold = e.sales[:, first + 7 * o:first + 7 * o + p.window].sum(1)
        for k in held:
            held[k].append((sold <= e.target_stock(o, Policy(p.lead, p.review, level=0.9), k)).mean())
    row = next(r for r in e.report["calibration"]["levels"] if r["level"] == 0.9)
    assert np.mean(held["cognify"]) == pytest.approx(row["cognify"], abs=1e-6)
    assert np.mean(held["textbook"]) == pytest.approx(row["textbook"], abs=1e-6)


def test_overview():
    page(".pages.p1_executive_overview")


def test_evidence():
    at = page(".pages.p4_technical_engine")
    assert len(at.tabs) == 4
    assert "None" not in html(at) and "nan" not in html(at)


def test_combined_forecast_beats_every_single_model():
    """The reason for training several. Fails if a change makes combining pointless."""
    acc = Engine.load().report["accuracy"]
    ours = acc.pop("cognify")
    assert ours["window_deviance"] < min(v["window_deviance"] for v in acc.values())
    assert ours["window_wape"] < acc["moving_average"]["window_wape"]


def test_one_product_shows_what_moves_the_forecast():
    at = page(".pages.p2_risk_operations")
    assert "What moves this forecast" in html(at)
    names, effects = product_reasons(Engine.load(), 0, least=0)
    assert len(names) == len(REASONS) and np.isfinite(effects).all()


def test_simulator_replays_for_every_control():
    at = page(".pages.p3_scenario_simulator")
    before = html(at)
    at.slider(key="s_lead").set_value(14).run()
    assert not at.exception and html(at) != before
    at.slider(key="s_shift").set_value(-30).run()
    at.toggle(key="s_manual").set_value(True).run()
    at.slider(key="s_level").set_value(99.5).run()
    assert not at.exception


def test_orders_filters_and_empty_state():
    at = page(".pages.p2_risk_operations")
    at.selectbox(key="f_store").set_value("CA_1").run()
    at.button_group(key="f_risk").set_value("High").run()
    assert not at.exception
    at.text_input(key="f_find").set_value("NOT_A_PRODUCT").run()
    assert not at.exception and "No orders match" in html(at)


def test_approving_a_pin_fills_its_container_and_undo_empties_it():
    at = page(".pages.p2_risk_operations")
    key = next(b.key for b in at.button if b.label == "Approve").removeprefix("yes_")
    before = level(at, f"stage_{key}")
    press(at, "Approve")
    assert len(at.session_state["approved"]) == 1 and "1 approved" in html(at)
    assert before < level(at, f"stage_{key}") == 1
    press(at, "Undo")
    assert not at.session_state["approved"] and level(at, f"stage_{key}") == before


def test_orders_can_be_a_board_or_a_list():
    at = page(".pages.p2_risk_operations")
    pins = lambda: [k for k in stages(at) if k.startswith("stage_")]
    assert len(pins()) == 12
    press(at, "Show 12 more")
    assert len(pins()) == 24
    at.button_group(key="f_view").set_value("List").run()
    assert not at.exception and not pins() and len(at.dataframe) + sum(e.type == "arrow_data_frame" for e in at.main) >= 1


def test_approving_all_builds_the_order_file():
    at = page(".pages.p2_risk_operations")
    at.selectbox(key="f_store").set_value("WI_3").run()
    at.button_group(key="f_cat").set_value("HOBBIES").run()
    next(b for b in at.button if b.label.startswith("Approve all")).click().run()
    assert not at.exception
    log = at.session_state["approved"]
    assert log and all(store == "WI_3" and item.startswith("HOBBIES") and units > 0 for (item, store), units in log.items())


def test_approving_all_keeps_quantities_the_user_set_by_hand():
    at = page(".pages.p2_risk_operations")
    at.selectbox(key="f_store").set_value("WI_3").run()
    at.button_group(key="f_cat").set_value("HOBBIES").run()
    approve_all = lambda: next(b for b in at.button if b.label.startswith("Approve all")).click().run()
    approve_all()
    key, recommended = next(iter(at.session_state["approved"].items()))
    at.session_state["approved"] = {key: recommended + 7}
    at.session_state["by_hand"] = {key}                            # the user had changed this one
    approve_all()
    assert not at.exception and at.session_state["approved"][key] == recommended + 7
    assert len(at.session_state["approved"]) > 1


def test_a_budget_shrinks_the_orders():
    at = page(".pages.p2_risk_operations")
    at.toggle(key="limit").set_value(True).run()
    at.number_input(key="budget").set_value(200_000).run()
    assert not at.exception and "Sales at risk fall from" in html(at)
    next(b for b in at.button if b.label.startswith("Approve all")).click().run()
    price = Engine.load().series.set_index(["item_id", "store_id"]).price
    spent = sum(units * price[key] for key, units in at.session_state["approved"].items())
    assert 190_000 < spent <= 200_000
    at.number_input(key="budget").set_value(0).run()
    assert not at.exception and "No orders match" in html(at)


def test_published_report_matches_what_the_app_computes():
    e = Engine.load()
    live = e.compare(Policy.default(), ("cognify", "textbook"))
    for k, v in live.items():
        assert v["total_cost"] == pytest.approx(e.report["policies"][k]["total_cost"], rel=1e-6)


def test_calibration_stays_honest():
    """Fails if a future change breaks the central claim of the project."""
    for row in Engine.load().report["calibration"]["levels"]:
        assert row["cognify"] == pytest.approx(row["level"], abs=0.02)


def approved_value(at):
    price = Engine.load().series.set_index(["item_id", "store_id"]).price
    return sum(units * price[key] for key, units in at.session_state["approved"].items())


def approve_all(at):
    next(b for b in at.button if b.label.startswith("Approve all")).click().run()


def test_a_budget_set_after_approving_replaces_the_full_quantities():
    at = page(".pages.p2_risk_operations")
    approve_all(at)
    assert approved_value(at) > 2 * 200_000                    # far more than the budget set below
    at.toggle(key="limit").set_value(True).run()
    at.number_input(key="budget").set_value(200_000).run()
    assert "over today's budget" in html(at)                  # says so until it is put right
    next(b for b in at.button if b.label == "Clear approved").click().run()
    approve_all(at)
    assert approved_value(at) <= 200_000 and "over today's budget" not in html(at)


def test_approving_again_under_a_budget_keeps_only_quantities_set_by_hand():
    at = page(".pages.p2_risk_operations")
    approve_all(at)
    first = next(iter(at.session_state["approved"]))
    at.session_state["approved"][first] = 7
    at.session_state["by_hand"] = {first}
    at.toggle(key="limit").set_value(True).run()
    at.number_input(key="budget").set_value(200_000).run()
    approve_all(at)
    assert at.session_state["approved"][first] == 7
    assert approved_value(at) < 210_000
