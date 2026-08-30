"""The two regressors used to predict the livability score."""

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from . import config


def build_linear_model():
    return LinearRegression()


def build_random_forest(n_estimators=config.RANDOM_FOREST_ESTIMATORS):
    return RandomForestRegressor(n_estimators=n_estimators)
