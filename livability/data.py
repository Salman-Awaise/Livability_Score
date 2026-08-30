"""Loading the training and testing CSV files."""

import pandas as pd

from . import config


def load_train_data(path=config.TRAIN_CSV):
    return pd.read_csv(path)


def load_test_data(path=config.TEST_CSV):
    return pd.read_csv(path)


def split_features_target(train_data):
    y_train = train_data.iloc[:, -1]
    X_train = train_data[config.FEATURES]
    return X_train, y_train


def clean_property_type(data):
    data = data.copy()
    data["Property_Type"] = data["Property_Type"].replace(
        config.CORRUPTED_PROPERTY_TYPE, config.CORRUPTED_PROPERTY_TYPE_LABEL)
    return data
