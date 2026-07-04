"""Data loading, preprocessing, and splitting utilities."""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from src.config import (
    DATA_PATH,
    ID_COLUMN,
    TARGET_COLUMN,
    CATEGORICAL_COLUMNS,
    TEST_SIZE,
    RANDOM_STATE,
    IMPUTER_STRATEGY,
)


def load_data(path=None):
    """Load the placement dataset from CSV."""
    path = path or DATA_PATH
    return pd.read_csv(path)


def preprocess(df):
    """Clean and encode the raw dataframe.

    Steps:
      1. Drop the ID column.
      2. Map categorical columns to numeric values.

    Returns the processed dataframe.
    """
    df = df.drop(columns=[ID_COLUMN], errors="ignore")
    for col, mapping in CATEGORICAL_COLUMNS.items():
        if col in df.columns:
            df[col] = df[col].map(mapping)
    return df


def split_and_scale(df, target_col=None, test_size=None, random_state=None):
    """Split data into train/test sets and apply StandardScaler + imputation.

    Returns:
        X_train, X_test, y_train, y_test, scaler, imputer, feature_names
    """
    target_col = target_col or TARGET_COLUMN
    test_size = test_size if test_size is not None else TEST_SIZE
    random_state = random_state if random_state is not None else RANDOM_STATE

    X = df.drop(columns=[target_col])
    y = df[target_col]
    feature_names = list(X.columns)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=test_size, random_state=random_state
    )

    imputer = SimpleImputer(strategy=IMPUTER_STRATEGY)
    X_train = imputer.fit_transform(X_train)
    X_test = imputer.transform(X_test)

    return X_train, X_test, y_train, y_test, scaler, imputer, feature_names
