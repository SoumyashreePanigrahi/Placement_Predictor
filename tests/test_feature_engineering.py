"""Unit tests for feature_engineering module."""

import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from src.feature_engineering import (
    impute_missing,
    prepare_features,
    scale_features,
    split_features_target,
    split_train_test,
)


@pytest.fixture
def preprocessed_df():
    """A preprocessed DataFrame (no College_ID, encoded internship)."""
    np.random.seed(42)
    n = 100
    return pd.DataFrame(
        {
            "IQ": np.random.randint(80, 140, n),
            "Prev_Sem_Result": np.random.uniform(4.0, 10.0, n),
            "CGPA": np.random.uniform(4.0, 10.0, n),
            "Academic_Performance": np.random.randint(1, 10, n),
            "Internship_Experience": np.random.choice([0, 1], n),
            "Extra_Curricular_Score": np.random.randint(1, 10, n),
            "Communication_Skills": np.random.randint(1, 10, n),
            "Projects_Completed": np.random.randint(0, 6, n),
            "Placement": np.random.choice(["Yes", "No"], n),
        }
    )


@pytest.fixture
def small_df():
    """A minimal DataFrame for quick tests."""
    return pd.DataFrame(
        {
            "IQ": [100, 110, 120, 130, 140],
            "CGPA": [6.0, 7.0, 8.0, 9.0, 10.0],
            "Internship_Experience": [0, 1, 1, 0, 1],
            "Placement": ["No", "No", "Yes", "Yes", "Yes"],
        }
    )


class TestSplitFeaturesTarget:
    def test_splits_correctly(self, small_df):
        X, y = split_features_target(small_df, target_col="Placement")
        assert "Placement" not in X.columns
        assert len(y) == len(small_df)

    def test_features_have_correct_columns(self, small_df):
        X, y = split_features_target(small_df, target_col="Placement")
        assert list(X.columns) == ["IQ", "CGPA", "Internship_Experience"]

    def test_target_values(self, small_df):
        X, y = split_features_target(small_df, target_col="Placement")
        assert list(y) == ["No", "No", "Yes", "Yes", "Yes"]

    def test_raises_on_missing_target(self, small_df):
        with pytest.raises(KeyError):
            split_features_target(small_df, target_col="NonExistent")


class TestScaleFeatures:
    def test_returns_scaled_array_and_scaler(self, small_df):
        X = small_df.drop(columns=["Placement"])
        X_scaled, scaler = scale_features(X)
        assert isinstance(X_scaled, np.ndarray)
        assert isinstance(scaler, StandardScaler)

    def test_scaled_has_zero_mean(self, small_df):
        X = small_df.drop(columns=["Placement"])
        X_scaled, _ = scale_features(X)
        means = X_scaled.mean(axis=0)
        np.testing.assert_array_almost_equal(means, 0, decimal=10)

    def test_scaled_has_unit_variance(self, small_df):
        X = small_df.drop(columns=["Placement"])
        X_scaled, _ = scale_features(X)
        stds = X_scaled.std(axis=0, ddof=0)
        np.testing.assert_array_almost_equal(stds, 1, decimal=10)

    def test_shape_preserved(self, small_df):
        X = small_df.drop(columns=["Placement"])
        X_scaled, _ = scale_features(X)
        assert X_scaled.shape == X.shape


class TestSplitTrainTest:
    def test_default_split_ratio(self, preprocessed_df):
        X, y = split_features_target(preprocessed_df)
        X_train, X_test, y_train, y_test = split_train_test(X.values, y)
        assert len(X_train) == 80
        assert len(X_test) == 20

    def test_custom_split_ratio(self, preprocessed_df):
        X, y = split_features_target(preprocessed_df)
        X_train, X_test, y_train, y_test = split_train_test(
            X.values, y, test_size=0.3
        )
        assert len(X_train) == 70
        assert len(X_test) == 30

    def test_deterministic_with_random_state(self, preprocessed_df):
        X, y = split_features_target(preprocessed_df)
        X_train1, _, _, _ = split_train_test(X.values, y, random_state=42)
        X_train2, _, _, _ = split_train_test(X.values, y, random_state=42)
        np.testing.assert_array_equal(X_train1, X_train2)

    def test_different_random_states_differ(self, preprocessed_df):
        X, y = split_features_target(preprocessed_df)
        X_train1, _, _, _ = split_train_test(X.values, y, random_state=42)
        X_train2, _, _, _ = split_train_test(X.values, y, random_state=99)
        assert not np.array_equal(X_train1, X_train2)


class TestImputeMissing:
    def test_imputes_nan_values(self):
        X_train = np.array([[1, 2], [np.nan, 4], [5, 6]])
        X_test = np.array([[np.nan, 8], [9, np.nan]])
        X_train_imp, X_test_imp, imputer = impute_missing(X_train, X_test)
        assert not np.isnan(X_train_imp).any()
        assert not np.isnan(X_test_imp).any()

    def test_imputer_uses_mean_strategy(self):
        X_train = np.array([[1.0, 2.0], [3.0, 4.0], [np.nan, 6.0]])
        X_test = np.array([[np.nan, np.nan]])
        X_train_imp, X_test_imp, imputer = impute_missing(X_train, X_test)
        # Mean of col 0 in train: (1+3)/2 = 2.0
        assert X_test_imp[0, 0] == pytest.approx(2.0)
        # Mean of col 1 in train: (2+4+6)/3 = 4.0
        assert X_test_imp[0, 1] == pytest.approx(4.0)

    def test_returns_imputer_instance(self):
        X_train = np.array([[1, 2], [3, 4]])
        X_test = np.array([[5, 6]])
        _, _, imputer = impute_missing(X_train, X_test)
        assert isinstance(imputer, SimpleImputer)

    def test_no_change_when_no_nans(self):
        X_train = np.array([[1.0, 2.0], [3.0, 4.0]])
        X_test = np.array([[5.0, 6.0]])
        X_train_imp, X_test_imp, _ = impute_missing(X_train, X_test)
        np.testing.assert_array_equal(X_train_imp, X_train)
        np.testing.assert_array_equal(X_test_imp, X_test)


class TestPrepareFeatures:
    def test_returns_correct_tuple_length(self, preprocessed_df):
        result = prepare_features(preprocessed_df)
        assert len(result) == 6

    def test_train_test_shapes(self, preprocessed_df):
        X_train, X_test, y_train, y_test, scaler, imputer = prepare_features(
            preprocessed_df
        )
        assert X_train.shape[0] == 80
        assert X_test.shape[0] == 20
        assert len(y_train) == 80
        assert len(y_test) == 20

    def test_no_nans_in_output(self, preprocessed_df):
        X_train, X_test, _, _, _, _ = prepare_features(preprocessed_df)
        assert not np.isnan(X_train).any()
        assert not np.isnan(X_test).any()

    def test_scaler_is_fitted(self, preprocessed_df):
        _, _, _, _, scaler, _ = prepare_features(preprocessed_df)
        assert hasattr(scaler, "mean_")
        assert hasattr(scaler, "scale_")
