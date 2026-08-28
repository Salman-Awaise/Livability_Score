"""Regression metrics for comparing the linear and random forest models."""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_scores(y_true, y_pred):
    return {
        "r2": r2_score(y_true, y_pred),
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
    }


def format_scores(name, scores):
    return (f"{name:<24} "
            f"R2={scores['r2']:.4f}  "
            f"MAE={scores['mae']:.4f}  "
            f"RMSE={scores['rmse']:.4f}")
