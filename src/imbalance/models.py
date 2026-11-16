"""The two models. Their settings were fixed before looking at any test results."""

import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def fit_and_forecast(model, past, future):
    """Train on the past and return the forecast probability that the target is 1."""
    inputs = past.columns.drop("target")
    model.fit(past[inputs], past["target"])
    return pd.Series(model.predict_proba(future[inputs])[:, 1], index=future.index)


def logistic_regression(past, future):
    # Hours and weekdays are categories: 23:00 is not "more" than 01:00.
    prepare = make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore"), ["hour", "weekday"]),
        remainder=make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
    )
    model = make_pipeline(prepare, LogisticRegression(max_iter=1000))
    return fit_and_forecast(model, past, future)


def gradient_boosting(past, future):
    # Small trees and slow learning, because the signal is weak and easy to overfit.
    model = HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=200,
        max_leaf_nodes=8,
        min_samples_leaf=200,
        early_stopping=False,
        random_state=0,
    )
    return fit_and_forecast(model, past, future)


MODELS = {
    "Logistic regression": logistic_regression,
    "Gradient boosting": gradient_boosting,
}
