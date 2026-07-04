"""Feature engineering: scaling, splitting, and imputation."""

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def split_features_target(df, target_col="Placement"):
    """Split dataframe into features (X) and target (y)."""
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y


def scale_features(X):
    """Standardize features using StandardScaler. Returns scaled array and fitted scaler."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler


def split_train_test(X, y, test_size=0.2, random_state=42):
    """Split data into train and test sets."""
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def impute_missing(X_train, X_test, strategy="mean"):
    """Impute missing values using the given strategy. Returns imputed arrays and fitted imputer."""
    imputer = SimpleImputer(strategy=strategy)
    X_train_imputed = imputer.fit_transform(X_train)
    X_test_imputed = imputer.transform(X_test)
    return X_train_imputed, X_test_imputed, imputer


def prepare_features(df, target_col="Placement", test_size=0.2, random_state=42):
    """Full feature preparation pipeline: split, scale, train/test split, impute."""
    X, y = split_features_target(df, target_col)
    X_scaled, scaler = scale_features(X)
    X_train, X_test, y_train, y_test = split_train_test(
        X_scaled, y, test_size=test_size, random_state=random_state
    )
    X_train, X_test, imputer = impute_missing(X_train, X_test)
    return X_train, X_test, y_train, y_test, scaler, imputer
