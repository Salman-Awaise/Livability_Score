"""Missing value imputation and label encoding for the 13 model features."""

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder

from . import config


class FeaturePreprocessor:
    """Imputes missing values and label-encodes the categorical features.

    Fitted on the training features, then reused to transform the test features
    so both splits share one encoding.
    """

    def __init__(self):
        self.numeric_imputers = {}
        self.most_frequent_imputers = {}
        self.categorical_imputers = {}
        self.label_encoders = {}

    def fit(self, X):
        X = X.copy()

        for column in config.NUMERIC_IMPUTE_FEATURES:
            imputer = SimpleImputer(strategy="mean")
            imputer.fit(X[[column]])
            self.numeric_imputers[column] = imputer

        for column in config.MOST_FREQUENT_IMPUTE_FEATURES:
            imputer = SimpleImputer(strategy="most_frequent")
            imputer.fit(X[[column]])
            self.most_frequent_imputers[column] = imputer

        for column in config.CATEGORICAL_FEATURES:
            imputer = SimpleImputer(strategy="most_frequent")
            imputer.fit(X[[column]])
            self.categorical_imputers[column] = imputer

            imputed = imputer.transform(X[[column]]).ravel()
            encoder = LabelEncoder()
            encoder.fit(imputed)
            self.label_encoders[column] = encoder

        return self

    def transform(self, X):
        X = X.copy()

        for column, imputer in self.numeric_imputers.items():
            X[column] = imputer.transform(X[[column]])

        for column, imputer in self.most_frequent_imputers.items():
            X[column] = imputer.transform(X[[column]])

        for column in config.CATEGORICAL_FEATURES:
            imputed = self.categorical_imputers[column].transform(X[[column]]).ravel()
            X[column] = self.label_encoders[column].transform(imputed)

        return X[config.FEATURES]

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def encoding_legend(self):
        """Maps each categorical feature to its {label: integer code} mapping."""
        return {
            column: dict(zip(encoder.classes_, range(len(encoder.classes_))))
            for column, encoder in self.label_encoders.items()
        }
