"""Regression tests for APS cross-validation coverage."""

from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from mapie.classification import CrossConformalClassifier
from mapie.metrics.classification import classification_coverage_score


def test_aps_crossval_without_last_label_has_empirical_coverage() -> None:
    """Check empirical coverage for deterministic APS cross-validation sets."""
    X, y = make_classification(
        n_samples=600,
        n_features=10,
        n_informative=5,
        n_classes=4,
        random_state=42,
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    mapie_classifier = CrossConformalClassifier(
        estimator=LogisticRegression(max_iter=500),
        confidence_level=0.9,
        conformity_score="aps",
        cv=5,
        random_state=42,
    )
    mapie_classifier.fit_conformalize(X_train, y_train)
    _, prediction_sets = mapie_classifier.predict_set(
        X_test,
        conformity_score_params={"include_last_label": False},
        agg_scores="crossval",
    )

    coverage = classification_coverage_score(y_test, prediction_sets)[0]
    assert coverage >= 0.85
