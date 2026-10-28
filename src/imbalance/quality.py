"""Check the data for gaps, duplicates and unlikely prices.

Run with: python -m imbalance.quality
"""

import pandas as pd

from imbalance import config
from imbalance.join import join_sources, load_sources, study_timeline

# Wide limits in EUR/MWh, meant to catch data errors rather than extreme markets.
DAY_AHEAD_RANGE = (-500, 4000)
IMBALANCE_RANGE = (-10_000, 10_000)


def on_clock_change_day(times):
    """Return True for times on days that do not have 24 hours."""
    day = times.tz_convert(config.LOCAL_TZ).normalize()
    return (day + pd.DateOffset(days=1)) - day != pd.Timedelta(hours=24)


def check_sources(sources):
    """Count time and blank-value problems in each source."""
    timeline = study_timeline()
    results = {}
    for name, source in sources.items():
        missing = timeline.difference(source.index)
        results[name] = {
            "missing": len(missing),
            "missing_on_clock_change_days": on_clock_change_day(missing).sum(),
            "duplicates": source.index.duplicated().sum(),
            "outside_period": (~source.index.isin(timeline)).sum(),
            "blank_values": source.isna().sum().sum(),
        }
    return pd.DataFrame(results).T


def check_prices(data):
    """Count periods with unlikely prices. Blank values count as out of range."""
    day_ahead = data["day_ahead_price"].between(*DAY_AHEAD_RANGE)
    shortage = data["shortage_price"].between(*IMBALANCE_RANGE)
    surplus = data["surplus_price"].between(*IMBALANCE_RANGE)
    return pd.Series(
        {
            "day_ahead_out_of_range": (~day_ahead).sum(),
            "imbalance_out_of_range": (~(shortage & surplus)).sum(),
            "shortage_below_surplus": (data["shortage_price"] < data["surplus_price"]).sum(),
        }
    )


if __name__ == "__main__":
    sources = load_sources()
    data = join_sources(sources)
    print(check_sources(sources).to_string(), end="\n\n")
    print(check_prices(data).to_string(), end="\n\n")
    print(data.describe().T[["count", "min", "mean", "max"]].round(1).to_string())
