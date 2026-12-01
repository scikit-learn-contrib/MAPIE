"""Regression tests for APS ``include_last_label=False`` coverage (#1021).

The ``include_last_label=False`` prediction rule is deterministic: it keeps
the labels whose cumulated probability is below the conformal quantile.
That quantile must therefore be computed from the *non-randomized*
calibration scores. ``APSConformityScore.get_conformity_scores`` used to
randomize the calibration scores unconditionally, so the quantile used by
the deterministic rule was too high and the realized coverage fell well
below the target confidence level (e.g. ~0.68 realized for a 0.8 target).
"""

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from mapie.classification import SplitConformalClassifier


def _make_problem(n_train=5000, n_cal=1000, n_test=5000, seed=42):
    """Four well-separated Gaussian classes with a fitted classifier."""
    centers = np.array([[0.0, 0.0], [1.5, 0.0], [0.0, 1.5], [1.5, 1.5]])
    rng = np.random.default_rng(seed)
    n_per = n_train // 4 + n_cal // 4 + n_test // 4
    Xs, ys = [], []
    for k, c in enumerate(centers):
        Xs.append(rng.normal(loc=c, scale=1.0, size=(n_per, 2)))
        ys.append(np.full(n_per, k))
    X_all = np.vstack(Xs)
    y_all = np.concatenate(ys)
    idx = rng.permutation(len(X_all))
    X_all, y_all = X_all[idx], y_all[idx]
    X_train, y_train = X_all[:n_train], y_all[:n_train]
    X_cal, y_cal = X_all[n_train : n_train + n_cal], y_all[n_train : n_train + n_cal]
    X_test, y_test = X_all[n_train + n_cal :], y_all[n_train + n_cal :]
    clf = LogisticRegression(max_iter=1000).fit(X_train, y_train)
    return clf, X_cal, y_cal, X_test, y_test


@pytest.mark.parametrize("confidence_level", [0.8, 0.9, 0.95])
def test_aps_include_last_label_false_coverage(confidence_level):
    """``include_last_label=False`` must reach (approximately) the nominal
    coverage instead of collapsing several points below it."""
    clf, X_cal, y_cal, X_test, y_test = _make_problem()
    mcc = SplitConformalClassifier(
        estimator=clf,
        confidence_level=confidence_level,
        conformity_score="aps",
        prefit=True,
        random_state=42,
    ).conformalize(X_cal, y_cal)

    _, ps = mcc.predict_set(
        X_test, conformity_score_params={"include_last_label": False}
    )
    ps = np.asarray(ps)
    if ps.ndim == 3:
        ps = ps[:, :, 0]
    coverage = ps[np.arange(len(y_test)), y_test].mean()

    # The deterministic rule applied to a finite calibration set is
    # approximately conservative; allow a small finite-sample slack but
    # far above the ~15-point deficit observed before the fix.
    assert coverage >= confidence_level - 0.05


def test_aps_other_modes_unaffected():
    """``include_last_label=True`` and ``"randomized"`` must keep behaving
    as before (conservative / approximately nominal respectively)."""
    clf, X_cal, y_cal, X_test, y_test = _make_problem(
        n_train=2000, n_cal=1000, n_test=3000
    )
    mcc = SplitConformalClassifier(
        estimator=clf,
        confidence_level=0.9,
        conformity_score="aps",
        prefit=True,
        random_state=42,
    ).conformalize(X_cal, y_cal)

    for include_last_label, lo in [(True, 0.9), ("randomized", 0.85)]:
        _, ps = mcc.predict_set(
            X_test,
            conformity_score_params={"include_last_label": include_last_label},
        )
        ps = np.asarray(ps)
        if ps.ndim == 3:
            ps = ps[:, :, 0]
        coverage = ps[np.arange(len(y_test)), y_test].mean()
        assert coverage >= lo
