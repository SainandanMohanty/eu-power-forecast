"""Choose model settings using only past data."""

import pandas as pd

from imbalance import config
from imbalance.models import (
    gradient_boosting,
    lightgbm,
    logistic_regression,
    neural_network,
    random_forest,
    xgboost,
)
from imbalance.publication import public_from
from imbalance.validation import log_loss

HELD_OUT = pd.Timedelta(days=30)

# Three settings per model, from cautious to flexible.
OPTIONS = {
    logistic_regression: [{"C": 0.01}, {"C": 0.1}, {"C": 1.0}],
    gradient_boosting: [{"max_leaf_nodes": 4}, {"max_leaf_nodes": 8}, {"max_leaf_nodes": 16}],
    xgboost: [{"max_depth": 2}, {"max_depth": 3}, {"max_depth": 4}],
    lightgbm: [{"num_leaves": 4}, {"num_leaves": 8}, {"num_leaves": 16}],
    random_forest: [
        {"min_samples_leaf": 500},
        {"min_samples_leaf": 200},
        {"min_samples_leaf": 50},
    ],
    neural_network: [{"alpha": 10.0}, {"alpha": 1.0}, {"alpha": 0.1}],
}


def tuned(model, options):
    """Return a forecaster that first picks the setting that did best on the last 30 days."""

    def forecast(past, future):
        recent = past[past.index >= past.index[-1] - HELD_OUT]
        public = public_from("settlement_price", past.index)
        before = past[public <= recent.index[0] - config.DECISION_LEAD]

        def recent_loss(settings):
            guess = model(before, recent.drop(columns="target"), **settings)
            return log_loss(recent["target"], guess).mean()

        return model(past, future, **min(options, key=recent_loss))

    return forecast
