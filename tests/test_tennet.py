import pandas as pd

from imbalance.tennet import load_balance_delta, load_published_balance, load_settlement_prices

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


DELTA_HEADER = (
    "Timeinterval Start Loc,Isp,Power In Activated Afrr,Power Out Activated Afrr,"
    "Power In Igcc,Power Out Igcc,Power In Mfrrda,Power Out Mfrrda,"
    "Highest Upward Regulation Price,Lowest Downward Regulation Price\n"
)


def test_balance_delta_is_the_average_net_power_in_each_period(tmp_path):
    # Some one-minute files use semicolons.
    one_minute = DELTA_HEADER + (
        "2025-10-01T00:00,1,100,0,20,0,3,0,,\n"
        "2025-10-01T00:01,2,0,50,0,10,0,1,,\n"
    )
    (tmp_path / "balance_delta_october.csv").write_text(one_minute.replace(",", ";"))

    delta = load_balance_delta(tmp_path)["balance_delta"]

    # The two minutes are +123 and -61.
    assert delta.to_dict() == {pd.Timestamp("2025-09-30 22:00", tz="UTC"): 31}


def test_balance_delta_prefers_high_resolution_files(tmp_path):
    (tmp_path / "balance_delta_april.csv").write_text(
        DELTA_HEADER + "2026-04-01T00:00,1,10,0,0,0,0,0,,\n2026-04-01T00:15,16,20,0,0,0,0,0,,\n"
    )
    # The 76th 12-second reading of the day starts at 00:15.
    (tmp_path / "balance_delta_high_res_april.csv").write_text(
        DELTA_HEADER + "2026-04-01T00:15:00,76,99,0,0,0,0,0,,\n"
    )

    assert load_balance_delta(tmp_path)["balance_delta"].tolist() == [10, 99]


def test_published_balance_groups_readings_by_when_they_became_public(tmp_path):
    # Public three minutes after they start: at 00:14, 00:15 and 00:16.
    (tmp_path / "balance_delta_october.csv").write_text(
        DELTA_HEADER
        + "2025-10-01T00:11,12,10,0,0,0,0,0,150,\n"
        + "2025-10-01T00:12,13,20,0,0,0,0,0,170,\n"
        + "2025-10-01T00:13,14,0,40,0,0,0,0,,30\n"
    )
    first, second = load_published_balance(tmp_path).to_dict("records")

    assert first["published_delta"] == 10
    assert second == {
        "published_delta": -10,
        "published_up_price": 170,
        "published_down_price": 30,
        "published_up_share": 0.5,
        "published_down_share": 0.5,
    }
