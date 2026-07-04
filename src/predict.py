"""Prediction logic for the Placement Predictor Gradio app."""


def predict_placement(cgpa, internships, projects):
    """Predict placement chances based on CGPA, internships, and projects.

    Args:
        cgpa: CGPA score (0-10)
        internships: Number of internships completed
        projects: Number of projects completed

    Returns:
        A string indicating the placement prediction category.
    """
    score = cgpa * 0.5 + internships * 2 + projects * 1.5

    if score > 8:
        return "High Chance of Placement"
    elif score > 5:
        return "Medium Chance of Placement"
    else:
        return "Low Chance of Placement"


def compute_placement_score(cgpa, internships, projects):
    """Compute the raw placement score.

    Args:
        cgpa: CGPA score (0-10)
        internships: Number of internships completed
        projects: Number of projects completed

    Returns:
        Numeric placement score.
    """
    return cgpa * 0.5 + internships * 2 + projects * 1.5
