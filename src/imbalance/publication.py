"""Work out when each value became public."""

import pandas as pd

from imbalance import config

PERIOD_LENGTH = pd.Timedelta(minutes=15)


def public_from(source, starts):
    """Return the UTC time each value became public, given the UTC start of its period."""
    if source in config.PUBLISHED_AFTER_PERIOD:
        return starts + PERIOD_LENGTH + config.PUBLISHED_AFTER_PERIOD[source]

    # Drop the time zone while adding days, so deadlines keep their clock time
    # when the clocks change.
    days, hour = config.PUBLISHED_DAILY[source]
    day = starts.tz_convert(config.LOCAL_TZ).tz_localize(None).normalize()
    public = day + pd.Timedelta(days=days, hours=hour)
    return public.tz_localize(config.LOCAL_TZ).tz_convert("UTC")


def earlier_value(values, source, lag):
    """Return each period's value from `lag` earlier, blank if not public at decision time."""
    starts = values.index
    was_public = public_from(source, starts - lag) <= starts - config.DECISION_LEAD
    return values.shift(freq=lag).reindex(starts).where(was_public)
