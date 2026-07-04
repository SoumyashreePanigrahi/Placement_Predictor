"""Unit tests for model module."""

import os
import tempfile

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src.model import (
    evaluate_model,
    get_feature_importance,
    load_model,
    save_model,
    train_logistic_regression,
    train_random_forest,
)


@pytest.fixture
def training_data():
    """Generate simple linearly-separable training data."""
    np.random.seed(42)
    X_pos = np.random.randn(50, 4) + 2
    X_neg = np.random.randn(50, 4) - 2
    X_train = np.vstack([X_pos, X_neg])
    y_train = np.array(["Yes"] * 50 + ["No"] * 50)
    return X_train, y_train


@pytest.fixture
def test_data():
    """Generate simple test data."""
    np.random.seed(123)
    X_pos = np.random.randn(20, 4) + 2
    X_neg = np.random.randn(20, 4) - 2
    X_test = np.vstack([X_pos, X_neg])
    y_test = np.array(["Yes"] * 20 + ["No"] * 20)
    return X_test, y_test


class TestTrainLogisticRegression:
    def test_returns_lr_model(self, training_data):
        X_train, y_train = training_data
        model = train_logistic_regression(X_train, y_train)
        assert isinstance(model, LogisticRegression)

    def test_model_is_fitted(self, training_data):
        X_train, y_train = training_data
        model = train_logistic_regression(X_train, y_train)
        assert hasattr(model, "coef_")
        assert hasattr(model, "classes_")

    def test_can_predict(self, training_data):
        X_train, y_train = training_data
        model = train_logistic_regression(X_train, y_train)
        predictions = model.predict(X_train[:5])
        assert len(predictions) == 5

    def test_custom_max_iter(self, training_data):
        X_train, y_train = training_data
        model = train_logistic_regression(X_train, y_train, max_iter=500)
        assert model.max_iter == 500


class TestTrainRandomForest:
    def test_returns_rf_model(self, training_data):
        X_train, y_train = training_data
        model = train_random_forest(X_train, y_train)
        assert isinstance(model, RandomForestClassifier)

    def test_model_is_fitted(self, training_data):
        X_train, y_train = training_data
        model = train_random_forest(X_train, y_train)
        assert hasattr(model, "estimators_")
        assert len(model.estimators_) > 0

    def test_deterministic_with_random_state(self, training_data):
        X_train, y_train = training_data
        model1 = train_random_forest(X_train, y_train, random_state=42)
        model2 = train_random_forest(X_train, y_train, random_state=42)
        preds1 = model1.predict(X_train)
        preds2 = model2.predict(X_train)
        np.testing.assert_array_equal(preds1, preds2)

    def test_has_feature_importances(self, training_data):
        X_train, y_train = training_data
        model = train_random_forest(X_train, y_train)
        assert hasattr(model, "feature_importances_")
        assert len(model.feature_importances_) == 4


class TestEvaluateModel:
    def test_returns_accuracy_report_predictions(self, training_data, test_data):
        X_train, y_train = training_data
        X_test, y_test = test_data
        model = train_logistic_regression(X_train, y_train)
        accuracy, report, y_pred = evaluate_model(model, X_test, y_test)
        assert 0 <= accuracy <= 1
        assert isinstance(report, dict)
        assert len(y_pred) == len(y_test)

    def test_accuracy_above_chance(self, training_data, test_data):
        X_train, y_train = training_data
        X_test, y_test = test_data
        model = train_random_forest(X_train, y_train)
        accuracy, _, _ = evaluate_model(model, X_test, y_test)
        assert accuracy > 0.5

    def test_report_contains_classes(self, training_data, test_data):
        X_train, y_train = training_data
        X_test, y_test = test_data
        model = train_logistic_regression(X_train, y_train)
        _, report, _ = evaluate_model(model, X_test, y_test)
        assert "Yes" in report
        assert "No" in report
        assert "accuracy" in report

    def test_predictions_match_classes(self, training_data, test_data):
        X_train, y_train = training_data
        X_test, y_test = test_data
        model = train_random_forest(X_train, y_train)
        _, _, y_pred = evaluate_model(model, X_test, y_test)
        assert set(y_pred).issubset({"Yes", "No"})


class TestGetFeatureImportance:
    def test_returns_dict(self, training_data):
        X_train, y_train = training_data
        model = train_random_forest(X_train, y_train)
        feature_names = ["feat_0", "feat_1", "feat_2", "feat_3"]
        importances = get_feature_importance(model, feature_names)
        assert isinstance(importances, dict)
        assert len(importances) == 4

    def test_sorted_descending(self, training_data):
        X_train, y_train = training_data
        model = train_random_forest(X_train, y_train)
        feature_names = ["feat_0", "feat_1", "feat_2", "feat_3"]
        importances = get_feature_importance(model, feature_names)
        values = list(importances.values())
        assert values == sorted(values, reverse=True)

    def test_importances_sum_to_one(self, training_data):
        X_train, y_train = training_data
        model = train_random_forest(X_train, y_train)
        feature_names = ["feat_0", "feat_1", "feat_2", "feat_3"]
        importances = get_feature_importance(model, feature_names)
        assert sum(importances.values()) == pytest.approx(1.0)


class TestSaveLoadModel:
    def test_save_and_load_roundtrip(self, training_data):
        X_train, y_train = training_data
        model = train_logistic_regression(X_train, y_train)
        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            filepath = f.name
        try:
            save_model(model, filepath)
            loaded = load_model(filepath)
            assert isinstance(loaded, LogisticRegression)
            np.testing.assert_array_equal(
                model.predict(X_train), loaded.predict(X_train)
            )
        finally:
            os.unlink(filepath)

    def test_save_creates_file(self, training_data):
        X_train, y_train = training_data
        model = train_random_forest(X_train, y_train)
        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            filepath = f.name
        try:
            save_model(model, filepath)
            assert os.path.exists(filepath)
            assert os.path.getsize(filepath) > 0
        finally:
            os.unlink(filepath)

    def test_load_nonexistent_raises(self):
        with pytest.raises(FileNotFoundError):
            load_model("nonexistent_model.pkl")
