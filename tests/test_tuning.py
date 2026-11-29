import numpy as np
import pandas as pd
import pytest

from imbalance.join import study_timeline
from imbalance.models import lightgbm, xgboost
from imbalance.tuning import OPTIONS, tuned


def test_tuned_model_picks_the_setting_that_did_best_on_recent_past():
    index = study_timeline()[: 96 * 90]
    past = pd.DataFrame({"target": 1}, index=index)
    future = pd.DataFrame(index=study_timeline()[96 * 92 : 96 * 93])
    calls = []

    def model(past, future, guess):
        calls.append((past.index[-1], future.index[0], guess))
        return pd.Series(guess, index=future.index)

    forecast = tuned(model, [{"guess": 0.2}, {"guess": 0.9}, {"guess": 0.5}])(past, future)

    assert (forecast == 0.9).all()
    # Settings are compared on the last 30 days, with a gap for unpublished results.
    trained_until, tested_from, _ = calls[0]
    assert tested_from == index[-1] - pd.Timedelta(days=30)
    assert trained_until < tested_from - pd.Timedelta(days=1)
    # The chosen setting is then trained on all of the past.
    assert calls[-1] == (index[-1], future.index[0], 0.9)


@pytest.mark.parametrize("model", OPTIONS)
def test_every_setting_learns_a_clear_pattern(model):
    random = np.random.default_rng(0)
    data = pd.DataFrame(
        {"signal": random.normal(size=4000), "hour": random.integers(0, 24, 4000), "weekday": 0}
    )
    data["target"] = (data["signal"] > 0).astype(int)
    data.loc[::50, "signal"] = None
    past, future = data[:3000], data[3000:].drop(columns="target")

    for settings in OPTIONS[model]:
        forecast = model(past, future, **settings)
        assert forecast[future["signal"] > 1].mean() > 0.6
        assert forecast[future["signal"] < -1].mean() < 0.4


def test_all_boosting_packages_are_included():
    assert {lightgbm, xgboost} <= set(OPTIONS)
