import pandas as pd

from imbalance.join import study_timeline
from imbalance.quality import check_prices, check_sources


def test_finds_gaps_duplicates_and_blanks():
    source = pd.DataFrame({"value": 1.0}, index=study_timeline())
    source = source.drop(pd.Timestamp("2025-10-26 00:00", tz="UTC"))  # clock-change day
    source = source.drop(pd.Timestamp("2026-02-01 00:00", tz="UTC"))
    source.iloc[5] = None
    source = pd.concat([source, source.iloc[[10]]])

    assert check_sources({"example": source}).loc["example"].to_dict() == {
        "missing": 2,
        "missing_on_clock_change_days": 1,
        "duplicates": 1,
        "outside_period": 0,
        "blank_values": 1,
    }


def test_counts_each_price_problem():
    good = {"day_ahead_price": 100, "shortage_price": 120, "surplus_price": 80}
    data = pd.DataFrame(
        [
            good,
            good | {"day_ahead_price": 9000},
            good | {"shortage_price": 20000},
            good | {"shortage_price": 50},
            good | {"shortage_price": 70},
        ]
    )

    assert check_prices(data).to_dict() == {
        "day_ahead_out_of_range": 1,
        "imbalance_out_of_range": 1,
        "shortage_below_surplus": 2,
    }
