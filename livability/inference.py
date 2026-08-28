"""Loading the saved model and predicting a single property's livability score."""

import pickle

from . import config


def load_model(path=config.MODEL_PATH):
    with open(path, "rb") as pickle_in:
        return pickle.load(pickle_in)


def load_preprocessor(path=config.ENCODERS_PATH):
    with open(path, "rb") as pickle_in:
        return pickle.load(pickle_in)


def predict_livability_score(model, feature_values):
    prediction = model.predict([list(feature_values)])
    return prediction
