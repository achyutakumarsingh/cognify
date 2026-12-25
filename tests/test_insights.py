import pandas as pd
import pytest

from cognify.engine import Policy
from cognify.insights import explain_order, parse_stock

KNOWN = pd.DataFrame({"item_id": ["FOODS_1_001", "FOODS_1_002"], "store_id": ["CA_1", "CA_1"]})


def test_stock_file_is_cleaned_and_explained():
    raw = b"Item_ID, store_id,on_hand\nfoods_1_001,CA_1,5\nFOODS_1_001,CA_1,7\nFOODS_1_002,CA_1,-3\nX,CA_1,2\nFOODS_1_002,CA_1,abc\n"
    df, notes = parse_stock(raw, KNOWN)
    assert df.to_dict("records") == [{"item_id": "FOODS_1_001", "store_id": "CA_1", "on_hand": 7, "on_order": 0}]
    assert len(notes) == 3


@pytest.mark.parametrize("raw", [b"", b"a,b\n1,2\n", b"\xff\xfe\x00\x01"])
def test_bad_stock_files_give_a_readable_error(raw):
    with pytest.raises(ValueError, match="column|could not be read"):
        parse_stock(raw, KNOWN)


def test_all_rows_unknown_gives_an_empty_table():
    df, notes = parse_stock(b"item_id,store_id,on_hand\nZ,Z,1\n", KNOWN)
    assert df.empty and "not in this portfolio" in notes[0]


def test_explanation_matches_the_numbers():
    row = pd.Series(dict(expected_demand=23.4, target_stock=41.0, on_hand=9.0, on_order=1.0, days_of_cover=4,
                         order_units=31.0, trend=0.3))
    text = " ".join(explain_order(row, Policy(3, 7)))
    assert "10 days" in text and "23.4 units" in text and "41 units" in text and "30% above" in text
    assert "1 unit already" in text


@pytest.mark.parametrize("raw, units", [
    (b"item_id;store_id;on_hand\nFOODS_1_001;CA_1;5\n", 5),                              # Excel in much of Europe
    (b"item_id\tstore_id\ton_hand\nFOODS_1_001\tCA_1\t5\n", 5),
    (b'item_id,store_id,on_hand\nFOODS_1_001,CA_1,"1,200"\n', 1200),
    ("\ufeffitem_id,store_id,on_hand\nFOODS_1_001,CA_1,5\n".encode(), 5),
    ("item_id\tstore_id\ton_hand\nFOODS_1_001\tCA_1\t5\n".encode("utf-16"), 5),         # Excel "Unicode text"
])
def test_spreadsheet_exports_are_understood(raw, units):
    df, notes = parse_stock(raw, KNOWN)
    assert df.on_hand.tolist() == [units] and not notes


def test_a_file_with_only_headings_is_empty_not_an_error():
    df, notes = parse_stock(b"item_id,store_id,on_hand\n", KNOWN)
    assert df.empty and not notes


def test_explanation_under_a_budget_does_not_blame_slow_sales():
    row = pd.Series(dict(expected_demand=23.4, target_stock=15.0, on_hand=9.0, on_order=1.0, days_of_cover=4,
                         order_units=5.0, trend=0.0))
    tight = Policy(3, 7, level=0.2)
    assert "slow" not in " ".join(explain_order(row, tight)) and "budget" in " ".join(explain_order(row, tight))
    assert "budget runs out" in explain_order(row.where(row.index != "order_units", 0.0), tight)[-1]
