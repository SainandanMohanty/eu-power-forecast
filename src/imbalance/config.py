"""Fixed settings for the study."""

from datetime import datetime
from zoneinfo import ZoneInfo

LOCAL_TZ = ZoneInfo("Europe/Amsterdam")

# The study covers 1 October 2025 to 30 September 2026. The end is exclusive.
PERIOD_START = datetime(2025, 10, 1, tzinfo=LOCAL_TZ)
PERIOD_END = datetime(2026, 10, 1, tzinfo=LOCAL_TZ)
