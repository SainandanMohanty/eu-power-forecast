import json

import pandas as pd
import pytest

from imbalance.join import join_sources, read_energy_charts

MIDNIGHT = pd.Timestamp("2025-10-01 00:00", tz="UTC")


@pytest.mark.parametrize(
    "name, field", [("day_ahead_price", "price"), ("load_forecast", "forecast_values")]
)
def test_reads_values_by_utc_time(tmp_path, name, field):
    reply = {"unix_seconds": [int(MIDNIGHT.timestamp())], field: [12.5]}
    (tmp_path / f"{name}_saved.json").write_text(json.dumps(reply))

    assert read_energy_charts(tmp_path, name)[name].to_dict() == {MIDNIGHT: 12.5}


def test_join_keeps_every_period_and_leaves_gaps_blank():
    source = pd.DataFrame({"load_forecast": [100.0]}, index=[MIDNIGHT])
    data = join_sources({"load_forecast": source})

    assert len(data) == 365 * 24 * 4
    assert data["load_forecast"].count() == 1
    assert data.loc[MIDNIGHT, "load_forecast"] == 100


def test_join_refuses_duplicate_periods():
    source = pd.DataFrame({"load_forecast": [1, 2]}, index=[MIDNIGHT, MIDNIGHT])
    with pytest.raises(ValueError):
        join_sources({"load_forecast": source})
