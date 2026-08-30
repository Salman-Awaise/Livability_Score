"""Trains the livability score models, saves the random forest and writes predictions.

Run with: python -m livability.train
"""

import pickle

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config
from .data import clean_property_type, load_test_data, load_train_data, split_features_target
from .evaluate import format_scores, regression_scores
from .models import build_linear_model, build_random_forest
from .preprocessing import FeaturePreprocessor


def evaluate_models(X, y):
    X_fit, X_holdout, y_fit, y_holdout = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE)

    for name, model in [("Linear Regression", build_linear_model()),
                        ("Random Forest (250)", build_random_forest())]:
        model.fit(X_fit, y_fit)
        scores = regression_scores(y_holdout, model.predict(X_holdout))
        print(format_scores(name, scores))


def train():
    train_data = clean_property_type(load_train_data())
    X_train_raw, y_train = split_features_target(train_data)

    preprocessor = FeaturePreprocessor()
    X_train = preprocessor.fit_transform(X_train_raw)

    evaluate_models(X_train, y_train)

    model = build_random_forest()
    model.fit(X_train, y_train)
    print(f"Training R2: {model.score(X_train, y_train) * 100:.2f}")

    save_model(model)
    save_preprocessor(preprocessor)
    write_test_predictions(model, preprocessor)
    return model, preprocessor


def write_test_predictions(model, preprocessor, path=config.PREDICTIONS_CSV):
    test_data = clean_property_type(load_test_data())
    X_test = preprocessor.transform(test_data[config.FEATURES])
    predictions = model.predict(X_test)

    result = pd.DataFrame({
        "Property_Type": test_data["Property_Type"],
        config.ID_COLUMN: test_data[config.ID_COLUMN],
        config.TARGET: predictions,
    })
    result.to_csv(path, index=False)
    return result


def save_model(model, path=config.MODEL_PATH):
    with open(path, "wb") as pickle_out:
        pickle.dump(model, pickle_out)


def save_preprocessor(preprocessor, path=config.ENCODERS_PATH):
    with open(path, "wb") as pickle_out:
        pickle.dump(preprocessor, pickle_out)


if __name__ == "__main__":
    train()
