from datetime import datetime, timezone

from imbalance import config


def test_study_period_covers_one_year_from_dutch_midnight():
    # Both dates are in summer time, so Dutch midnight is 22:00 UTC the day before.
    assert config.PERIOD_START == datetime(2025, 9, 30, 22, tzinfo=timezone.utc)
    assert config.PERIOD_END == datetime(2026, 9, 30, 22, tzinfo=timezone.utc)
