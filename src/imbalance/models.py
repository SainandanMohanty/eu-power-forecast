"""The models. Default settings were fixed before looking at any test results."""

import warnings

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


def fit_and_forecast(model, past, future):
    """Train on the past and return the forecast probability that the target is 1."""
    inputs = past.columns.drop("target")
    model.fit(past[inputs], past["target"])
    return pd.Series(model.predict_proba(future[inputs])[:, 1], index=future.index)


def scale_and_encode():
    """Fill blanks, put numbers on one scale, and treat hours and weekdays as categories."""
    return make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["hour", "weekday"]),
        remainder=make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
    )


def logistic_regression(past, future, C=1.0):
    model = make_pipeline(scale_and_encode(), LogisticRegression(C=C, max_iter=1000))
    return fit_and_forecast(model, past, future)


def gradient_boosting(past, future, max_leaf_nodes=8):
    # Small trees and slow learning, because the signal is weak and easy to overfit.
    model = HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=200,
        max_leaf_nodes=max_leaf_nodes,
        min_samples_leaf=200,
        early_stopping=False,
        random_state=0,
    )
    return fit_and_forecast(model, past, future)


def lightgbm(past, future, num_leaves=8):
    model = LGBMClassifier(
        learning_rate=0.03,
        n_estimators=200,
        num_leaves=num_leaves,
        min_child_samples=200,
        random_state=0,
        verbose=-1,
    )
    return fit_and_forecast(model, past, future)


def xgboost(past, future, max_depth=3):
    model = XGBClassifier(
        learning_rate=0.03,
        n_estimators=200,
        max_depth=max_depth,
        min_child_weight=50,
        random_state=0,
    )
    return fit_and_forecast(model, past, future)


def random_forest(past, future, min_samples_leaf=200):
    forest = RandomForestClassifier(
        n_estimators=200, min_samples_leaf=min_samples_leaf, n_jobs=-1, random_state=0
    )
    return fit_and_forecast(make_pipeline(SimpleImputer(strategy="median"), forest), past, future)


def neural_network(past, future, alpha=1.0):
    network = MLPClassifier(
        hidden_layer_sizes=(16,), alpha=alpha, batch_size=500, max_iter=30, random_state=0
    )
    with warnings.catch_warnings():
        # Training stops after 30 rounds on purpose, to limit overfitting.
        warnings.simplefilter("ignore", ConvergenceWarning)
        return fit_and_forecast(make_pipeline(scale_and_encode(), network), past, future)


# The main result uses these two.
MODELS = {
    "Logistic regression": logistic_regression,
    "Gradient boosting": gradient_boosting,
}
