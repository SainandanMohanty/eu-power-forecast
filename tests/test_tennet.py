import pandas as pd

from imbalance.tennet import load_settlement_prices

HEADER = "Timeinterval Start Loc,Isp,Price Shortage,Price Surplus\n"


def load(tmp_path, rows):
    (tmp_path / "prices.csv").write_text(HEADER + rows)
    return load_settlement_prices(tmp_path)


def test_repeated_autumn_hour_is_put_in_order(tmp_path):
    # TenneT interleaves the two 02:00 hours; only Isp tells them apart.
    prices = load(
        tmp_path,
        "2025-10-26T02:00,9,10,1\n"
        "2025-10-26T02:00,13,30,3\n"
        "2025-10-26T02:15,10,20,2\n",
    )

    assert list(prices.index) == [
        pd.Timestamp("2025-10-26 00:00", tz="UTC"),
        pd.Timestamp("2025-10-26 00:15", tz="UTC"),
        pd.Timestamp("2025-10-26 01:00", tz="UTC"),
    ]
    assert list(prices["shortage_price"]) == [10, 20, 30]
    assert list(prices["surplus_price"]) == [1, 2, 3]


def test_skipped_spring_hour_leaves_no_gap(tmp_path):
    prices = load(tmp_path, "2026-03-29T01:45,8,10,1\n2026-03-29T03:00,9,20,2\n")

    assert list(prices.index) == [
        pd.Timestamp("2026-03-29 00:45", tz="UTC"),
        pd.Timestamp("2026-03-29 01:00", tz="UTC"),
    ]


def test_keeps_only_the_study_period(tmp_path):
    prices = load(
        tmp_path,
        "2025-09-30T23:45,96,10,1\n"
        "2025-10-01T00:00,1,20,2\n"
        "2026-09-30T23:45,96,30,3\n"
        "2026-10-01T00:00,1,40,4\n",
    )

    assert list(prices["shortage_price"]) == [20, 30]
