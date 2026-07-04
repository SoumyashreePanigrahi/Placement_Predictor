"""Unit tests for data_preprocessing module."""

import os

import pandas as pd
import pytest

from src.data_preprocessing import (
    drop_id_column,
    encode_internship_experience,
    load_data,
    preprocess,
)

DATA_DIR = os.path.join(os.path.dirname(__file__), "..")
CSV_PATH = os.path.join(DATA_DIR, "college_student_placement_dataset.csv")


@pytest.fixture
def sample_df():
    """Create a small sample DataFrame for testing."""
    return pd.DataFrame(
        {
            "College_ID": ["CLG001", "CLG002", "CLG003"],
            "IQ": [100, 110, 120],
            "Prev_Sem_Result": [6.5, 7.0, 8.0],
            "CGPA": [6.0, 7.5, 8.5],
            "Academic_Performance": [7, 8, 9],
            "Internship_Experience": ["Yes", "No", "Yes"],
            "Extra_Curricular_Score": [5, 6, 7],
            "Communication_Skills": [6, 7, 8],
            "Projects_Completed": [2, 3, 4],
            "Placement": ["No", "Yes", "Yes"],
        }
    )


@pytest.fixture
def df_without_id():
    """DataFrame without College_ID column."""
    return pd.DataFrame(
        {
            "IQ": [100, 110],
            "Internship_Experience": ["Yes", "No"],
            "Placement": ["No", "Yes"],
        }
    )


class TestLoadData:
    def test_load_data_returns_dataframe(self):
        df = load_data(CSV_PATH)
        assert isinstance(df, pd.DataFrame)

    def test_load_data_has_expected_columns(self):
        df = load_data(CSV_PATH)
        expected_cols = [
            "College_ID",
            "IQ",
            "Prev_Sem_Result",
            "CGPA",
            "Academic_Performance",
            "Internship_Experience",
            "Extra_Curricular_Score",
            "Communication_Skills",
            "Projects_Completed",
            "Placement",
        ]
        assert list(df.columns) == expected_cols

    def test_load_data_not_empty(self):
        df = load_data(CSV_PATH)
        assert len(df) > 0

    def test_load_data_invalid_path_raises(self):
        with pytest.raises(FileNotFoundError):
            load_data("nonexistent.csv")


class TestDropIdColumn:
    def test_drops_college_id(self, sample_df):
        result = drop_id_column(sample_df)
        assert "College_ID" not in result.columns

    def test_preserves_other_columns(self, sample_df):
        result = drop_id_column(sample_df)
        assert "IQ" in result.columns
        assert "CGPA" in result.columns

    def test_no_error_when_column_missing(self, df_without_id):
        result = drop_id_column(df_without_id)
        assert len(result.columns) == len(df_without_id.columns)

    def test_does_not_modify_original(self, sample_df):
        original_cols = list(sample_df.columns)
        drop_id_column(sample_df)
        assert list(sample_df.columns) == original_cols


class TestEncodeInternshipExperience:
    def test_yes_maps_to_1(self, sample_df):
        result = encode_internship_experience(sample_df)
        yes_rows = sample_df["Internship_Experience"] == "Yes"
        assert all(result.loc[yes_rows, "Internship_Experience"] == 1)

    def test_no_maps_to_0(self, sample_df):
        result = encode_internship_experience(sample_df)
        no_rows = sample_df["Internship_Experience"] == "No"
        assert all(result.loc[no_rows, "Internship_Experience"] == 0)

    def test_does_not_modify_original(self, sample_df):
        original_vals = sample_df["Internship_Experience"].tolist()
        encode_internship_experience(sample_df)
        assert sample_df["Internship_Experience"].tolist() == original_vals

    def test_result_is_numeric(self, sample_df):
        result = encode_internship_experience(sample_df)
        assert result["Internship_Experience"].dtype in ["int64", "float64"]


class TestPreprocess:
    def test_preprocess_drops_id_and_encodes(self, sample_df):
        result = preprocess(sample_df)
        assert "College_ID" not in result.columns
        assert result["Internship_Experience"].dtype in ["int64", "float64"]

    def test_preprocess_preserves_row_count(self, sample_df):
        result = preprocess(sample_df)
        assert len(result) == len(sample_df)

    def test_preprocess_does_not_modify_original(self, sample_df):
        original_shape = sample_df.shape
        preprocess(sample_df)
        assert sample_df.shape == original_shape
