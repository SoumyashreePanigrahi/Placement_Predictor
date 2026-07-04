"""Shared configuration constants for the Placement Predictor project."""

import os

# Paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(PROJECT_ROOT, "college_student_placement_dataset.csv")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")

# Column names
ID_COLUMN = "College_ID"
TARGET_COLUMN = "Placement"
CATEGORICAL_COLUMNS = {"Internship_Experience": {"Yes": 1, "No": 0}}

# Model parameters
TEST_SIZE = 0.2
RANDOM_STATE = 42
LOGISTIC_REGRESSION_MAX_ITER = 1000
IMPUTER_STRATEGY = "mean"
