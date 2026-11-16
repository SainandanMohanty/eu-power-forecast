import numpy as np
import pandas as pd
import pytest

from imbalance import config
from imbalance.join import study_timeline
from imbalance.models import MODELS
from imbalance.validation import improvement, log_loss, walk_forward


def test_walk_forward_trains_only_on_published_results():
    index = study_timeline()
    data = pd.DataFrame({"target": 0}, index=index)
    seen = []

    def record(past, future):
        seen.append((past.index[-1], future.index[0], len(future)))
        return pd.Series(0.5, index=future.index)

    forecasts = walk_forward(data, {"record": record})

    # January to September 2026, each month forecast once.
    assert len(seen) == 9
    assert forecasts.index.equals(index[index >= config.TEST_START])
    # At 23:00 on 31 December, results up to the end of 29 December are public.
    last_result, first_forecast, _ = seen[0]
    assert first_forecast == pd.Timestamp("2026-01-01", tz=config.LOCAL_TZ)
    assert last_result == pd.Timestamp("2025-12-29 23:45", tz=config.LOCAL_TZ)


@pytest.mark.parametrize("name", MODELS)
def test_models_learn_a_clear_pattern_and_accept_blanks(name):
    random = np.random.default_rng(0)
    data = pd.DataFrame(
        {"signal": random.normal(size=4000), "hour": random.integers(0, 24, 4000), "weekday": 0}
    )
    data["target"] = (data["signal"] > 0).astype(int)
    data.loc[::50, "signal"] = None
    past, future = data[:3000], data[3000:].drop(columns="target")

    forecast = MODELS[name](past, future)

    assert forecast.between(0, 1).all()
    assert forecast[future["signal"] > 1].min() > 0.9
    assert forecast[future["signal"] < -1].max() < 0.1


def test_log_loss_of_each_period():
    target = pd.Series([1, 0])
    forecast = pd.Series([0.5, 0.2])
    assert log_loss(target, forecast).tolist() == pytest.approx([-np.log(0.5), -np.log(0.8)])


def test_improvement_is_wider_when_errors_come_in_long_runs():
    index = study_timeline()[: 96 * 100]
    baseline = pd.Series(1.0, index=index)
    # The same share of good periods, spread evenly or in 5-day runs.
    spread = baseline - (np.arange(len(index)) % 2)
    runs = baseline - (np.arange(len(index)) // (96 * 5)) % 2

    average, low, high = improvement(spread, baseline)
    assert (average, low, high) == pytest.approx((0.5, 0.5, 0.5))

    average, low, high = improvement(runs, baseline)
    assert average == pytest.approx(0.5)
    assert 0.2 < low < 0.4 and 0.6 < high < 0.8
