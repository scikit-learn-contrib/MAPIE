import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from mapie.conformity_scores import (
    AbsoluteConformityScore,
    GammaConformityScore,
    ResidualNormalisedScore,
)
from mapie.regression import (
    CovariateShiftSplitConformalRegressor,
    SplitConformalRegressor,
)

SHIFT = 1.0


def _make_data(n, loc, rng):
    X = rng.normal(loc=loc, size=(n, 1))
    y = 10 + X[:, 0] + rng.normal(scale=np.abs(X[:, 0]) + 0.1)
    return X, y


def _oracle_likelihood_ratio(X):
    return np.exp(SHIFT * X[:, 0])


def _unit_likelihood_ratio(X):
    return np.ones(len(X))


def _coverage(y, intervals):
    return np.mean((y >= intervals[:, 0, 0]) & (y <= intervals[:, 1, 0]))


@pytest.mark.parametrize(
    "make_score",
    [
        AbsoluteConformityScore,
        GammaConformityScore,
        lambda: ResidualNormalisedScore(random_state=0),
    ],
)
def test_unit_likelihood_ratio_matches_split_conformal(make_score):
    rng = np.random.default_rng(0)
    X_train, y_train = _make_data(200, 0, rng)
    X_conf, y_conf = _make_data(200, 0, rng)
    X_test, _ = _make_data(50, 0, rng)
    estimator = LinearRegression().fit(X_train, y_train)
    kwargs = dict(estimator=estimator, confidence_level=[0.8, 0.9])

    expected = (
        SplitConformalRegressor(conformity_score=make_score(), **kwargs)
        .conformalize(X_conf, y_conf)
        .predict_interval(X_test)
    )
    result = (
        CovariateShiftSplitConformalRegressor(
            _unit_likelihood_ratio, conformity_score=make_score(), **kwargs
        )
        .conformalize(X_conf, y_conf)
        .predict_interval(X_test)
    )

    np.testing.assert_array_equal(result[0], expected[0])
    np.testing.assert_array_equal(result[1], expected[1])


@pytest.mark.parametrize(
    "make_score",
    [AbsoluteConformityScore, lambda: ResidualNormalisedScore(random_state=0)],
)
def test_intervals_match_brute_force_weighted_quantile(make_score):
    rng = np.random.default_rng(0)
    X_conf, y_conf = _make_data(40, 0, rng)
    X_test = np.linspace(-2, 4, 20)[:, np.newaxis]
    confidence_levels = [0.8, 0.9]

    regressor = CovariateShiftSplitConformalRegressor(
        _oracle_likelihood_ratio,
        estimator=LinearRegression().fit(X_conf, y_conf),
        confidence_level=confidence_levels,
        conformity_score=make_score(),
    ).conformalize(X_conf, y_conf)
    y_pred, intervals = regressor.predict_interval(X_test, allow_infinite_bounds=True)

    # ResidualNormalisedScore leaves NaN scores on the samples it fits on.
    is_calibration = ~np.isnan(regressor.conformity_scores)
    support = np.append(regressor.conformity_scores[is_calibration], np.inf)
    for i, x in enumerate(X_test):
        weights = _oracle_likelihood_ratio(np.vstack([X_conf[is_calibration], x]))
        probabilities = weights / weights.sum()
        for j, confidence_level in enumerate(confidence_levels):
            quantile = min(
                z
                for z in support
                if probabilities[support <= z].sum() >= confidence_level
            )
            expected = regressor._conformity_score.get_estimation_distribution(
                y_pred[[i], np.newaxis], np.array([[-quantile, quantile]]), X=[x]
            )
            np.testing.assert_array_equal(intervals[i, :, j], expected[0])
    assert np.isinf(intervals).any()


@pytest.mark.parametrize("n_conformalize", [19, 99])
@pytest.mark.parametrize("ratio", [0.1, 3.7, 1e308])
def test_constant_likelihood_ratio_matches_split_conformal(n_conformalize, ratio):
    # (n_conformalize + 1) * confidence_level is an integer here, so a rank one
    # off at ties would show.
    rng = np.random.default_rng(0)
    X_conf, y_conf = _make_data(n_conformalize, 0, rng)
    X_test, _ = _make_data(20, 0, rng)
    kwargs = dict(
        estimator=LinearRegression().fit(X_conf, y_conf), confidence_level=[0.8, 0.9]
    )

    expected = (
        SplitConformalRegressor(**kwargs)
        .conformalize(X_conf, y_conf)
        .predict_interval(X_test)
    )
    result = (
        CovariateShiftSplitConformalRegressor(
            lambda X: np.full(len(X), ratio), **kwargs
        )
        .conformalize(X_conf, y_conf)
        .predict_interval(X_test)
    )

    np.testing.assert_array_equal(result[1], expected[1])


def test_likelihood_ratio_restores_coverage_under_shift():
    rng = np.random.default_rng(0)
    X_train, y_train = _make_data(500, 0, rng)
    X_conf, y_conf = _make_data(1000, 0, rng)
    X_test, y_test = _make_data(2000, SHIFT, rng)
    estimator = LinearRegression().fit(X_train, y_train)
    classifier = LogisticRegression().fit(
        np.vstack([X_train, X_test]), np.r_[np.zeros(500), np.ones(2000)]
    )

    def estimated_likelihood_ratio(X):
        proba = classifier.predict_proba(X)
        return proba[:, 1] / proba[:, 0]

    _, intervals = (
        SplitConformalRegressor(estimator)
        .conformalize(X_conf, y_conf)
        .predict_interval(X_test)
    )
    unweighted_coverage = _coverage(y_test, intervals)

    for likelihood_ratio in [_oracle_likelihood_ratio, estimated_likelihood_ratio]:
        _, intervals = (
            CovariateShiftSplitConformalRegressor(likelihood_ratio, estimator)
            .conformalize(X_conf, y_conf)
            .predict_interval(X_test, allow_infinite_bounds=True)
        )
        assert unweighted_coverage < 0.85 < _coverage(y_test, intervals)


def _conformalized_regressor(likelihood_ratio):
    rng = np.random.default_rng(0)
    X_conf, y_conf = _make_data(30, 0, rng)
    return CovariateShiftSplitConformalRegressor(
        likelihood_ratio, estimator=LinearRegression().fit(X_conf, y_conf)
    ).conformalize(X_conf, y_conf)


def test_infinite_bounds_raise_unless_allowed():
    regressor = _conformalized_regressor(_oracle_likelihood_ratio)
    with pytest.raises(ValueError, match="allow_infinite_bounds"):
        regressor.predict_interval(np.array([[10.0]]))


def test_minimize_interval_width_not_supported():
    regressor = _conformalized_regressor(_oracle_likelihood_ratio)
    with pytest.raises(NotImplementedError, match="minimize_interval_width"):
        regressor.predict_interval(np.array([[0.0]]), minimize_interval_width=True)


@pytest.mark.parametrize(
    "likelihood_ratio",
    [
        lambda X: -np.ones(len(X)),
        lambda X: np.full(len(X), np.nan),
        lambda X: np.full(len(X), np.inf),
        lambda X: np.ones(len(X) + 1),
        lambda X: np.ones((len(X), 1)),
        lambda X: np.zeros(len(X)),
    ],
)
def test_invalid_likelihood_ratio_raises(likelihood_ratio):
    with pytest.raises(ValueError, match="likelihood_ratio"):
        _conformalized_regressor(likelihood_ratio)


def test_likelihood_ratio_must_be_callable():
    with pytest.raises(TypeError, match="likelihood_ratio"):
        CovariateShiftSplitConformalRegressor(LinearRegression())


def test_regressor_still_usable_after_invalid_likelihood_ratio():
    rng = np.random.default_rng(0)
    X_conf, y_conf = _make_data(30, 0, rng)
    regressor = CovariateShiftSplitConformalRegressor(
        lambda X: X[:, 0], estimator=LinearRegression().fit(X_conf, y_conf)
    )
    with pytest.raises(ValueError, match="likelihood_ratio"):
        regressor.conformalize(X_conf, y_conf)

    regressor.conformalize(np.abs(X_conf), y_conf).predict_interval(
        np.abs(X_conf), allow_infinite_bounds=True
    )


def test_method_order_errors_are_kept():
    rng = np.random.default_rng(0)
    X_conf, y_conf = _make_data(30, 0, rng)
    regressor = CovariateShiftSplitConformalRegressor(
        _oracle_likelihood_ratio, prefit=False
    )
    with pytest.raises(ValueError, match="Incorrect method order"):
        regressor.conformalize(X_conf, y_conf)

    regressor = _conformalized_regressor(_oracle_likelihood_ratio)
    with pytest.raises(ValueError, match="already called"):
        regressor.conformalize(X_conf, y_conf)


class _OffsetRegressor(LinearRegression):
    def predict(self, X, offset=0.0):
        return super().predict(X) + offset


def test_predict_params_are_used_for_points_and_intervals():
    rng = np.random.default_rng(0)
    X_conf, y_conf = _make_data(30, 0, rng)
    X_test = np.linspace(-1, 0.5, 5)[:, np.newaxis]
    estimator = _OffsetRegressor().fit(X_conf, y_conf)

    y_pred, intervals = (
        CovariateShiftSplitConformalRegressor(
            _oracle_likelihood_ratio, estimator=estimator
        )
        .conformalize(X_conf, y_conf + 100, predict_params={"offset": 100})
        .predict_interval(X_test)
    )

    np.testing.assert_allclose(y_pred, estimator.predict(X_test, offset=100))
    assert np.all((intervals[:, 0, 0] < y_pred) & (y_pred < intervals[:, 1, 0]))
