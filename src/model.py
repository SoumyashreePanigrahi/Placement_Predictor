"""Model training and evaluation for the Placement Predictor."""

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


def train_logistic_regression(X_train, y_train, max_iter=1000):
    """Train a Logistic Regression classifier."""
    lr = LogisticRegression(max_iter=max_iter)
    lr.fit(X_train, y_train)
    return lr


def train_random_forest(X_train, y_train, random_state=42):
    """Train a Random Forest classifier."""
    rf = RandomForestClassifier(random_state=random_state)
    rf.fit(X_train, y_train)
    return rf


def evaluate_model(model, X_test, y_test):
    """Evaluate a model and return accuracy and classification report."""
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    return accuracy, report, y_pred


def get_feature_importance(model, feature_names):
    """Get feature importances from a tree-based model as a sorted dict."""
    importances = model.feature_importances_
    importance_dict = dict(zip(feature_names, importances))
    return dict(sorted(importance_dict.items(), key=lambda x: x[1], reverse=True))


def save_model(model, filepath):
    """Save a model to disk using joblib."""
    joblib.dump(model, filepath)


def load_model(filepath):
    """Load a model from disk using joblib."""
    return joblib.load(filepath)
