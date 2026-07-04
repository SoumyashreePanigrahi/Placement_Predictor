"""Unit tests for predict module."""

import pytest

from src.predict import compute_placement_score, predict_placement


class TestPredictPlacement:
    def test_high_chance(self):
        # score = 9*0.5 + 3*2 + 4*1.5 = 4.5 + 6 + 6 = 16.5 > 8
        result = predict_placement(9, 3, 4)
        assert result == "High Chance of Placement"

    def test_medium_chance(self):
        # score = 7*0.5 + 1*2 + 1*1.5 = 3.5 + 2 + 1.5 = 7 > 5 but <= 8
        result = predict_placement(7, 1, 1)
        assert result == "Medium Chance of Placement"

    def test_low_chance(self):
        # score = 2*0.5 + 0*2 + 1*1.5 = 1 + 0 + 1.5 = 2.5 <= 5
        result = predict_placement(2, 0, 1)
        assert result == "Low Chance of Placement"

    def test_boundary_high(self):
        # score exactly > 8: cgpa=10, internships=1, projects=1
        # score = 10*0.5 + 1*2 + 1*1.5 = 5 + 2 + 1.5 = 8.5 > 8
        result = predict_placement(10, 1, 1)
        assert result == "High Chance of Placement"

    def test_boundary_exactly_8(self):
        # score = 8*0.5 + 1*2 + 2*1.5 = 4 + 2 + 3 = 9 > 8 -> High
        # Let's find exact 8: cgpa=6, internships=1, projects=2
        # score = 6*0.5 + 1*2 + 2*1.5 = 3 + 2 + 3 = 8 -> NOT > 8 -> Medium
        result = predict_placement(6, 1, 2)
        assert result == "Medium Chance of Placement"

    def test_boundary_exactly_5(self):
        # score = 4*0.5 + 1*2 + 1*1.5 = 2 + 2 + 1.5 = 5.5 > 5 -> Medium
        result = predict_placement(4, 1, 1)
        assert result == "Medium Chance of Placement"

        # score = 2*0.5 + 1*2 + 1*1.5 = 1 + 2 + 1.5 = 4.5 <= 5 -> Low
        result = predict_placement(2, 1, 1)
        assert result == "Low Chance of Placement"

    def test_zero_inputs(self):
        # score = 0*0.5 + 0*2 + 0*1.5 = 0 <= 5
        result = predict_placement(0, 0, 0)
        assert result == "Low Chance of Placement"

    def test_max_cgpa_no_experience(self):
        # score = 10*0.5 + 0*2 + 0*1.5 = 5 <= 5 -> NOT > 5 -> Low
        result = predict_placement(10, 0, 0)
        assert result == "Low Chance of Placement"

    def test_returns_string(self):
        result = predict_placement(7, 2, 3)
        assert isinstance(result, str)

    def test_float_inputs(self):
        result = predict_placement(7.5, 1.5, 2.5)
        assert isinstance(result, str)
        # score = 7.5*0.5 + 1.5*2 + 2.5*1.5 = 3.75 + 3 + 3.75 = 10.5 > 8
        assert result == "High Chance of Placement"


class TestComputePlacementScore:
    def test_basic_calculation(self):
        score = compute_placement_score(8, 2, 3)
        # 8*0.5 + 2*2 + 3*1.5 = 4 + 4 + 4.5 = 12.5
        assert score == pytest.approx(12.5)

    def test_zero_inputs(self):
        score = compute_placement_score(0, 0, 0)
        assert score == 0

    def test_cgpa_weight(self):
        score = compute_placement_score(10, 0, 0)
        assert score == pytest.approx(5.0)

    def test_internship_weight(self):
        score = compute_placement_score(0, 3, 0)
        assert score == pytest.approx(6.0)

    def test_project_weight(self):
        score = compute_placement_score(0, 0, 4)
        assert score == pytest.approx(6.0)

    def test_all_weights_combined(self):
        # Verify the formula: cgpa*0.5 + internships*2 + projects*1.5
        cgpa, internships, projects = 6.0, 2, 3
        expected = 6.0 * 0.5 + 2 * 2 + 3 * 1.5
        score = compute_placement_score(cgpa, internships, projects)
        assert score == pytest.approx(expected)

    def test_negative_inputs(self):
        # Edge case: negative values should still compute
        score = compute_placement_score(-1, -1, -1)
        expected = -1 * 0.5 + (-1) * 2 + (-1) * 1.5
        assert score == pytest.approx(expected)
