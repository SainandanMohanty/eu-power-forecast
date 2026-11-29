"""Fixed settings for the study."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

LOCAL_TZ = ZoneInfo("Europe/Amsterdam")

# The study covers 1 October 2025 to 30 September 2026. The end is exclusive.
PERIOD_START = datetime(2025, 10, 1, tzinfo=LOCAL_TZ)
PERIOD_END = datetime(2026, 10, 1, tzinfo=LOCAL_TZ)

# The first months are only used for training. Testing starts here.
TEST_START = datetime(2026, 1, 1, tzinfo=LOCAL_TZ)

# Each forecast is made this long before its 15-minute period starts.
DECISION_LEAD = timedelta(hours=1)

# When each source becomes public. The README explains where these come from.
# Published once a day: (days after the delivery day, hour in Dutch time).
PUBLISHED_DAILY = {
    "load_forecast": (-1, 10),
    "day_ahead_price": (-1, 13),
    "wind_solar_forecast": (-1, 18),
    # Due some time after 10:00 the next day, with no stated deadline, so allow the whole day.
    "settlement_price": (2, 0),
}

# Published continuously: delay after the 15-minute period ends.
PUBLISHED_AFTER_PERIOD = {
    "balance_delta": timedelta(minutes=2),
    "actual_power": timedelta(hours=1),
    # Balance readings grouped by when they became public, so there is no further delay.
    "published_balance": timedelta(0),
}
