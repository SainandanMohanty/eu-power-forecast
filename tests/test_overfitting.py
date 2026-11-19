import numpy as np
import pandas as pd
import pytest

from imbalance.join import study_timeline
from imbalance.overfitting import make_rule, rule_applies, rule_forecast, shuffle_days


def test_shuffle_days_moves_whole_days():
    target = pd.Series(np.repeat(range(365), 96), index=study_timeline())
    shuffled = shuffle_days(target, np.random.default_rng(0))
    days = shuffled.to_numpy().reshape(365, 96)

    assert shuffled.index.equals(target.index)
    assert (days == days[:, :1]).all()
    assert sorted(days[:, 0]) == list(range(365))
    assert not shuffled.equals(target)


def test_shuffle_days_can_also_remove_the_daily_pattern():
    hour = pd.Series(np.tile(range(96), 365), index=study_timeline())
    kept = shuffle_days(hour, np.random.default_rng(0)).to_numpy().reshape(365, 96)
    moved = shuffle_days(hour, np.random.default_rng(0), keep_hours=False)
    moved = moved.to_numpy().reshape(365, 96)

    assert (kept[:, 0] == 0).all()
    assert len(set(moved[:, 0])) > 50
    # Neighbouring periods still follow each other.
    assert (((moved[:, 1:] - moved[:, :-1]) % 96) == 1).all()


def test_rule_needs_both_conditions():
    data = pd.DataFrame({"wind": [1, 5, 5, None], "load": [1, 1, 9, 1]})
    rule = [("wind", "above", 3), ("load", "below", 4)]
    assert rule_applies(rule, data).tolist() == [False, True, False, False]


def test_rule_forecast_uses_past_rates():
    rule = [("wind", "above", 3), ("load", "below", 4)]
    past = pd.DataFrame(
        {"wind": [5, 5, 1, 1, 1, 1], "load": 1, "target": [1, 1, 1, 0, 0, 0]}
    )
    future = pd.DataFrame({"wind": [1, 5], "load": 1})
    assert rule_forecast(rule, past, future).tolist() == [0.25, 1]


@pytest.mark.parametrize("seed", range(20))
def test_random_rules_are_neither_too_rare_nor_too_common(seed):
    random = np.random.default_rng(seed)
    past = pd.DataFrame(random.normal(size=(1000, 4)), columns=list("abcd")).assign(target=0)
    rule = make_rule(past, random)

    assert len({feature for feature, _, _ in rule} - {"target"}) == 2
    assert 0.05 <= rule_applies(rule, past).mean() <= 0.95
