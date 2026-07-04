"""Data loading and preprocessing utilities for the Placement Predictor."""

import pandas as pd


def load_data(filepath):
    """Load the placement dataset from a CSV file."""
    df = pd.read_csv(filepath)
    return df


def drop_id_column(df):
    """Drop the College_ID column if it exists."""
    return df.drop(columns=["College_ID"], errors="ignore")


def encode_internship_experience(df):
    """Encode 'Internship_Experience' column: Yes -> 1, No -> 0."""
    df = df.copy()
    df["Internship_Experience"] = df["Internship_Experience"].map({"Yes": 1, "No": 0})
    return df


def preprocess(df):
    """Run full preprocessing pipeline: drop ID, encode categoricals."""
    df = drop_id_column(df)
    df = encode_internship_experience(df)
    return df
