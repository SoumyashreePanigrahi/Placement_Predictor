"""Model training, evaluation, and persistence utilities."""

import os

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from src.config import MODEL_DIR


def train_model(model, X_train, y_train):
    """Fit a sklearn model and return it."""
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """Compute predictions and return a dict with metrics.

    Returns:
        dict with keys: predictions, accuracy, report, confusion_matrix
    """
    predictions = model.predict(X_test)
    return {
        "predictions": predictions,
        "accuracy": accuracy_score(y_test, predictions),
        "report": classification_report(y_test, predictions),
        "confusion_matrix": confusion_matrix(y_test, predictions),
    }


def train_and_evaluate(model, X_train, y_train, X_test, y_test):
    """Train a model then evaluate it — combines the two most common steps.

    Returns:
        (trained_model, metrics_dict)
    """
    trained = train_model(model, X_train, y_train)
    metrics = evaluate_model(trained, X_test, y_test)
    return trained, metrics


def save_model(model, filename, directory=None):
    """Persist a model (or any object) to disk with joblib."""
    directory = directory or MODEL_DIR
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, filename)
    joblib.dump(model, path)
    return path


def load_model(filename, directory=None):
    """Load a previously saved model from disk."""
    directory = directory or MODEL_DIR
    path = os.path.join(directory, filename)
    return joblib.load(path)


def feature_importance_series(model, feature_names):
    """Return feature importances as a sorted pandas Series (for tree models)."""
    return pd.Series(
        model.feature_importances_, index=feature_names
    ).sort_values(ascending=False)
