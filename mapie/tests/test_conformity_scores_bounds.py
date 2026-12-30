from typing import Any
import numpy as np
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures

from numpy.typing import ArrayLike, NDArray
from mapie.conformity_scores import (
    AbsoluteConformityScore,
    BaseRegressionScore,
    GammaConformityScore,
    ResidualNormalisedScore,
    StdConformityScore,
)
from mapie.regression.regression import _MapieRegressor
from mapie.conformity_scores.utils import check_regression_conformity_score


X_toy = np.array([0, 1, 2, 3, 4, 5]).reshape(-1, 1)
y_toy = np.array([5, 7, 9, 11, 13, 15])
y_pred_list = np.array([4, 7, 10, 12, 13, 12])
conf_scores_list = np.array([1, 0, -1, -1, 0, 3])
conf_scores_gamma_list = np.array([1 / 4, 0, -1 / 10, -1 / 12, 0, 3 / 12])
conf_scores_residual_norm_list = np.array([0.2, 0.0, 0.11111111, 0.09090909, 0.0, 0.2])
random_state = 42

wrong_cs_list = [object(), "AbsoluteConformityScore", 1]


class DummyConformityScore(BaseRegressionScore):
    def __init__(self) -> None:
        super().__init__(sym=True, consistency_check=True)

    def get_signed_conformity_scores(
        self, y: ArrayLike, y_pred: ArrayLike, **kwargs
    ) -> NDArray:
        return np.subtract(y, y_pred)

    def get_estimation_distribution(
        self, y_pred: ArrayLike, conformity_scores: ArrayLike, **kwargs
    ) -> NDArray:
        """
        A positive constant is added to the sum between predictions and
        conformity scores to make the estimated distribution inconsistent
        with the conformity score.
        """
        return np.add(y_pred, conformity_scores) + 1


@pytest.mark.parametrize("sym", [False, True])
def test_error_mother_class_initialization(sym: bool) -> None:
    with pytest.raises(TypeError):
        BaseRegressionScore(sym)  # type: ignore


@pytest.mark.parametrize("score", wrong_cs_list)
def test_check_wrong_regression_score(score: Any) -> None:
    """
    Test that the function check_regression_conformity_score raises
    a ValueError when using a wrong score.
    """
    with pytest.raises(ValueError, match="Invalid conformity_score argument*"):
        check_regression_conformity_score(conformity_score=score)


@pytest.mark.parametrize("y_pred", [np.array(y_pred_list), y_pred_list])
def test_absolute_conformity_score_get_conformity_scores(
    y_pred: NDArray,
) -> None:
    """Test conformity score computation for AbsoluteConformityScore."""
    abs_conf_score = AbsoluteConformityScore()
    signed_conf_scores = abs_conf_score.get_signed_conformity_scores(
        y_toy, y_pred, X=X_toy
    )
    conf_scores = abs_conf_score.get_conformity_scores(y_toy, y_pred, X=X_toy)
    expected_signed_conf_scores = np.array(conf_scores_list)
    expected_conf_scores = np.abs(expected_signed_conf_scores)
    np.testing.assert_allclose(signed_conf_scores, expected_signed_conf_scores)
    np.testing.assert_allclose(conf_scores, expected_conf_scores)


@pytest.mark.parametrize("y_pred", [np.array(y_pred_list), y_pred_list])
@pytest.mark.parametrize("conf_scores", [np.array(conf_scores_list), conf_scores_list])
def test_absolute_conformity_score_get_estimation_distribution(
    y_pred: NDArray, conf_scores: NDArray
) -> None:
    """Test conformity observed value computation for AbsoluteConformityScore."""  # noqa: E501
    abs_conf_score = AbsoluteConformityScore()
    y_obs = abs_conf_score.get_estimation_distribution(y_pred, conf_scores, X=X_toy)
    np.testing.assert_allclose(y_obs, y_toy)


@pytest.mark.parametrize("y_pred", [np.array(y_pred_list), y_pred_list])
def test_absolute_conformity_score_consistency(y_pred: NDArray) -> None:
    """Test methods consistency for AbsoluteConformityScore."""
    abs_conf_score = AbsoluteConformityScore()
    signed_conf_scores = abs_conf_score.get_signed_conformity_scores(
        y_toy,
        y_pred,
        X=X_toy,
    )
    y_obs = abs_conf_score.get_estimation_distribution(
        y_pred,
        signed_conf_scores,
        X=X_toy,
    )
    np.testing.assert_allclose(y_obs, y_toy)


@pytest.mark.parametrize("y_pred", [np.array(y_pred_list), y_pred_list])
def test_gamma_conformity_score_get_conformity_scores(
    y_pred: NDArray,
) -> None:
    """Test conformity score computation for GammaConformityScore."""
    gamma_conf_score = GammaConformityScore()
    conf_scores = gamma_conf_score.get_conformity_scores(y_toy, y_pred, X=X_toy)
    expected_signed_conf_scores = np.array(conf_scores_gamma_list)
    np.testing.assert_allclose(conf_scores, expected_signed_conf_scores)


@pytest.mark.parametrize("y_pred", [np.array(y_pred_list), y_pred_list])
@pytest.mark.parametrize(
    "conf_scores",
    [
        np.array(conf_scores_gamma_list),
        conf_scores_gamma_list,
    ],
)
def test_gamma_conformity_score_get_estimation_distribution(
    y_pred: NDArray, conf_scores: NDArray
) -> None:
    """Test conformity observed value computation for GammaConformityScore."""  # noqa: E501
    gamma_conf_score = GammaConformityScore()
    y_obs = gamma_conf_score.get_estimation_distribution(y_pred, conf_scores, X=X_toy)
    np.testing.assert_allclose(y_obs, y_toy)


@pytest.mark.parametrize("y_pred", [np.array(y_pred_list), y_pred_list])
def test_gamma_conformity_score_consistency(y_pred: NDArray) -> None:
    """Test methods consistency for GammaConformityScore."""
    gamma_conf_score = GammaConformityScore()
    signed_conf_scores = gamma_conf_score.get_signed_conformity_scores(
        y_toy, y_pred, X=X_toy
    )
    y_obs = gamma_conf_score.get_estimation_distribution(
        y_pred,
        signed_conf_scores,
        X=X_toy,
    )
    np.testing.assert_allclose(y_obs, y_toy)


@pytest.mark.parametrize("y_pred", [np.array(y_pred_list), y_pred_list])
@pytest.mark.parametrize(
    "y_toy",
    [
        np.array([0, 7, 9, 11, 13, 15]),
        [0, 7, 9, 11, 13, 15],
        [1, -7, 9, 11, 13, 15],
    ],
)
def test_gamma_conformity_score_check_oberved_value(
    y_pred: NDArray, y_toy: NDArray
) -> None:
    """Test methods consistency for GammaConformityScore."""
    gamma_conf_score = GammaConformityScore()
    with pytest.raises(ValueError):
        gamma_conf_score.get_signed_conformity_scores(y_toy, y_pred, X=[])


@pytest.mark.parametrize(
    "y_pred",
    [
        np.array([0, 7, 10, 12, 13, 12]),
        [0, 7, 10, 12, 13, 12],
        [1, -7, 10, 12, 13, 12],
    ],
)
@pytest.mark.parametrize(
    "X_toy",
    [
        np.array([0, -7, 10, 12, 0, 12]).reshape(-1, 1),
        np.array([0, 7, -10, 12, 1, -12]).reshape(-1, 1),
        np.array([12, -7, 0, 12, 13, 2]).reshape(-1, 1),
    ],
)
@pytest.mark.parametrize(
    "conf_scores",
    [
        np.array(conf_scores_gamma_list),
        conf_scores_gamma_list,
    ],
)
def test_gamma_conformity_score_check_predicted_value(
    y_pred: NDArray, conf_scores: NDArray, X_toy: NDArray
) -> None:
    """Test methods consistency for GammaConformityScore."""
    gamma_conf_score = GammaConformityScore()
    with pytest.raises(
        ValueError, match=r".*At least one of the predicted target is negative.*"
    ):
        gamma_conf_score.get_signed_conformity_scores(y_toy, y_pred, X=X_toy)
    with pytest.raises(
        ValueError, match=r".*At least one of the predicted target is negative.*"
    ):
        gamma_conf_score.get_estimation_distribution(y_pred, conf_scores, X=X_toy)


def test_check_consistency() -> None:
    """
    Test that a dummy BaseRegressionScore class that gives inconsistent scores
    and distributions raises an error.
    """
    dummy_conf_score = DummyConformityScore()
    conformity_scores = dummy_conf_score.get_signed_conformity_scores(
        y_toy, y_pred_list
    )
    with pytest.raises(
        ValueError, match=r".*The two functions get_conformity_scores.*"
    ):
        dummy_conf_score.check_consistency(y_toy, y_pred_list, conformity_scores)


@pytest.mark.parametrize("y_pred", [np.array(y_pred_list), y_pred_list])
def test_residual_normalised_prefit_conformity_score_get_conformity_scores(
    y_pred: NDArray,
) -> None:
    """
    Test conformity score computation for ResidualNormalisedScore
    when prefit is True.
    """
    residual_estimator = LinearRegression().fit(X_toy, y_toy)
    residual_norm_conf_score = ResidualNormalisedScore(
        residual_estimator=residual_estimator, prefit=True, random_state=random_state
    )
    conf_scores = residual_norm_conf_score.get_conformity_scores(y_toy, y_pred, X=X_toy)
    expected_signed_conf_scores = np.array(conf_scores_residual_norm_list)
    np.testing.assert_allclose(conf_scores, expected_signed_conf_scores)


@pytest.mark.parametrize("y_pred", [np.array(y_pred_list), y_pred_list])
def test_residual_normalised_conformity_score_get_conformity_scores(
    y_pred: NDArray,
) -> None:
    """
    Test conformity score computation for ResidualNormalisedScore
    when prefit is False.
    """
    residual_norm_score = ResidualNormalisedScore(random_state=random_state)
    conf_scores = residual_norm_score.get_conformity_scores(y_toy, y_pred, X=X_toy)
    expected_signed_conf_scores = np.array(
        [np.nan, np.nan, 1.0e08, 1.0e08, 0.0e00, 3.0e08]
    )
    np.testing.assert_allclose(conf_scores, expected_signed_conf_scores)


@pytest.mark.filterwarnings("ignore:Estimator does not appear fitted:UserWarning")
def test_residual_normalised_score_prefit_with_notfitted_estim() -> None:
    """Test that a not fitted estimator and prefit=True raises an error."""
    residual_norm_conf_score = ResidualNormalisedScore(
        residual_estimator=LinearRegression(), prefit=True
    )
    with pytest.raises(ValueError):
        residual_norm_conf_score.get_conformity_scores(y_toy, y_pred_list, X=X_toy)


def test_residual_normalised_score_with_default_params() -> None:
    """Test that no error is raised with default parameters."""
    residual_norm_score = ResidualNormalisedScore()
    conf_scores = residual_norm_score.get_conformity_scores(y_toy, y_pred_list, X=X_toy)
    residual_norm_score.get_estimation_distribution(y_toy, conf_scores, X=X_toy)


def test_invalid_estimator() -> None:
    """Test that an estimator without predict method raises an error."""

    class DumbEstimator:
        def __init__(self):
            pass

    residual_norm_conf_score = ResidualNormalisedScore(
        residual_estimator=DumbEstimator()
    )
    with pytest.raises(ValueError):
        residual_norm_conf_score.get_conformity_scores(y_toy, y_pred_list, X=X_toy)


def test_cross_residual_normalised() -> None:
    """
    Test that residual normalised score with cross method raises an error.
    """
    with pytest.raises(ValueError):
        _MapieRegressor(conformity_score=ResidualNormalisedScore()).fit(X_toy, y_toy)


def test_residual_normalised_score_pipe() -> None:
    """
    Test that residual normalised score function raises no error
    with a pipeline estimator.
    """
    pipe = Pipeline(
        [("poly", PolynomialFeatures(degree=2)), ("linear", LinearRegression())]
    )
    mapie_reg = _MapieRegressor(
        conformity_score=ResidualNormalisedScore(
            residual_estimator=pipe, split_size=0.2
        ),
        cv="split",
        random_state=random_state,
    )
    mapie_reg.fit(np.concatenate((X_toy, X_toy)), np.concatenate((y_toy, y_toy)))


def test_residual_normalised_score_pipe_prefit() -> None:
    """
    Test that residual normalised score function raises no error with a
    pipeline estimator prefitted.
    """
    pipe = Pipeline(
        [("poly", PolynomialFeatures(degree=2)), ("linear", LinearRegression())]
    )
    pipe.fit(X_toy, y_toy)
    mapie_reg = _MapieRegressor(
        conformity_score=ResidualNormalisedScore(
            residual_estimator=pipe, split_size=0.2, prefit=True
        ),
        cv="split",
        random_state=random_state,
    )
    mapie_reg.fit(X_toy, y_toy)


def test_residual_normalised_prefit_estimator_with_neg_values() -> None:
    """
    Test that a prefit estimator for the residual estimator of the residual
    normalised score that predicts negative values raises a warning.
    """

    class NegativeRegresssor(LinearRegression):
        def predict(self, X):
            return np.full(X.shape[0], fill_value=-1.0)

    estim = NegativeRegresssor().fit(X_toy, y_toy)
    residual_norm_conf_score = ResidualNormalisedScore(
        residual_estimator=estim, prefit=True
    )
    with pytest.warns(UserWarning):
        residual_norm_conf_score.get_conformity_scores(y_toy, y_pred_list, X=X_toy)


def test_residual_normalised_prefit_get_estimation_distribution() -> None:
    """
    Test that get_estimation_distribution with prefitted estimator in residual
    normalised score raises no error.
    """
    estim = LinearRegression().fit(X_toy, y_toy)
    residual_normalised_conf_score = ResidualNormalisedScore(
        residual_estimator=estim, prefit=True
    )
    conf_scores = residual_normalised_conf_score.get_conformity_scores(
        y_toy, y_pred_list, X=X_toy
    )
    residual_normalised_conf_score.get_estimation_distribution(
        y_pred_list, conf_scores, X=X_toy
    )


def test_residual_normalised_additional_parameters() -> None:
    """
    Test that residual normalised score raises no error with additional
    parameters.
    """
    residual_normalised_conf_score = ResidualNormalisedScore(
        residual_estimator=LinearRegression(), split_size=0.2, random_state=random_state
    )
    # Test for get_conformity_scores
    # 1) Test that no error is raised
    residual_normalised_conf_score.get_conformity_scores(y_toy, y_pred_list, X=X_toy)
    # 2) Test that an error is raised when X is not provided
    with pytest.raises(ValueError, match=r"Additional parameters must be provided*"):
        residual_normalised_conf_score.get_conformity_scores(y_toy, y_pred_list)

    # Test for get_estimation_distribution
    conf_scores = residual_normalised_conf_score.get_conformity_scores(
        y_toy, y_pred_list, X=X_toy
    )
    # 1) Test that no error is raised
    residual_normalised_conf_score.get_estimation_distribution(
        y_pred_list, conf_scores, X=X_toy
    )
    # 2) Test that an error is raised when X is not provided
    with pytest.raises(ValueError, match=r"Additional parameters must be provided*"):
        residual_normalised_conf_score.get_estimation_distribution(
            y_pred_list, conf_scores
        )


@pytest.mark.parametrize(
    "score",
    [AbsoluteConformityScore(), GammaConformityScore(), ResidualNormalisedScore()],
)
@pytest.mark.parametrize("alpha", [[0.5], [0.5, 0.6]])
def test_intervals_shape_with_every_score(
    score: BaseRegressionScore, alpha: NDArray
) -> None:
    estim = LinearRegression().fit(X_toy, y_toy)
    mapie_reg = _MapieRegressor(
        estimator=estim, method="base", cv="prefit", conformity_score=score
    )
    mapie_reg = mapie_reg.fit(X_toy, y_toy)
    y_pred, intervals = mapie_reg.predict(X_toy, alpha=alpha)
    n_samples = X_toy.shape[0]
    assert y_pred.shape[0] == n_samples
    assert intervals.shape == (n_samples, 2, len(alpha))


@pytest.mark.parametrize(
    "alpha_np",
    [np.array([0.1]), np.array([0.1, 0.2, 0.5])],
)
def test_beta_optimize_shape_and_range(alpha_np: NDArray) -> None:
    rng = np.random.default_rng(random_state)
    conformity_scores = rng.standard_normal(50)
    beta_np = AbsoluteConformityScore._beta_optimize(
        alpha_np, conformity_scores, conformity_scores
    )
    n = len(conformity_scores)
    assert beta_np.shape == (len(alpha_np),)
    assert beta_np.dtype == np.float64
    assert not np.isnan(beta_np).any()
    for ind, _alpha in enumerate(alpha_np):
        assert _alpha / (n + 1) <= beta_np[ind] <= _alpha


def test_beta_optimize_handles_float32_alpha() -> None:
    rng = np.random.default_rng(random_state)
    conformity_scores = rng.standard_normal(50)
    alpha_np = np.array([0.1, 0.2], dtype=np.float32)
    beta_np = AbsoluteConformityScore._beta_optimize(
        alpha_np, conformity_scores, conformity_scores
    )
    assert beta_np.shape == (2,)
    assert not np.isnan(beta_np).any()


# ------------------------ StdConformityScore tests ------------------------


class DummyStdEstimator:
    """Minimal estimator implementing predict_with_std for testing."""

    def predict_with_std(self, X, ensemble):
        n = len(X)
        y_pred = np.ones(n)
        y_pred_low = np.ones((n, 1))
        y_pred_up = np.ones((n, 1))
        y_std = np.ones((n, 1)) * 0.5
        return y_pred, y_pred_low, y_pred_up, y_std


def test_std_signed_conformity_scores() -> None:
    score = StdConformityScore()

    y = np.array([3.0, 5.0])
    y_pred = np.array([2.0, 4.0])
    y_std = np.array([1.0, 2.0])

    signed = score.get_signed_conformity_scores(y, y_pred, y_std)

    expected = (y - y_pred) / y_std
    np.testing.assert_allclose(signed, expected)


def test_std_conformity_scores_sym() -> None:
    score = StdConformityScore(sym=True)

    y = np.array([3.0, 5.0])
    y_pred = np.array([2.0, 4.0])
    y_std = np.array([1.0, 2.0])

    scores = score.get_conformity_scores(y, y_pred, y_std=y_std)

    expected = np.abs((y - y_pred) / y_std)
    np.testing.assert_allclose(scores, expected)


def test_std_conformity_scores_requires_std() -> None:
    score = StdConformityScore()

    y = np.array([1.0])
    y_pred = np.array([1.0])

    with pytest.raises(ValueError):
        score.get_conformity_scores(y, y_pred)


def test_std_estimation_distribution() -> None:
    score = StdConformityScore()

    y_pred = np.array([1.0, 2.0])
    conformity = np.array([0.5, -0.5])

    result = score.get_estimation_distribution(y_pred, conformity)

    np.testing.assert_allclose(result, y_pred + conformity)


def test_std_bounds_plus() -> None:
    score = StdConformityScore()

    X = np.arange(5).reshape(-1, 1)
    estimator: Any = DummyStdEstimator()

    conformity_scores = np.ones((5, 11))
    alpha = np.array([0.1])

    y_pred, low, up = score.get_bounds(
        X=X,
        estimator=estimator,
        conformity_scores=conformity_scores,
        alpha_np=alpha,
        ensemble=False,
        method="plus",
    )

    assert y_pred.shape == (5,)
    assert low.shape[0] == 5
    assert up.shape[0] == 5


def test_std_bounds_base() -> None:
    score = StdConformityScore()

    X = np.arange(5).reshape(-1, 1)
    estimator: Any = DummyStdEstimator()

    conformity_scores = np.ones((5, 11))
    alpha = np.array([0.1])

    y_pred, low, up = score.get_bounds(
        X=X,
        estimator=estimator,
        conformity_scores=conformity_scores,
        alpha_np=alpha,
        ensemble=False,
        method="base",
    )

    assert y_pred.shape == (5,)


def test_std_consistency_check() -> None:
    score = StdConformityScore()
    score.consistency_check = True

    y = np.array([2.0])
    y_pred = np.array([1.0])
    y_std = np.array([1.0])

    score.get_conformity_scores(y, y_pred, y_std=y_std)


def test_std_conformity_scores_nonsym() -> None:
    score = StdConformityScore(sym=False)

    y = np.array([3.0, 5.0])
    y_pred = np.array([2.0, 4.0])
    y_std = np.array([1.0, 2.0])

    scores = score.get_conformity_scores(y, y_pred, y_std=y_std)

    expected = (y - y_pred) / y_std
    np.testing.assert_allclose(scores, expected)


def test_std_predict_set() -> None:
    score = StdConformityScore()

    X = np.arange(5).reshape(-1, 1)
    estimator: Any = DummyStdEstimator()
    conformity_scores = np.ones((5, 11))
    alpha = np.array([0.1])

    y_pred, low, up = score.predict_set(
        X=X,
        alpha_np=alpha,
        estimator=estimator,
        conformity_scores=conformity_scores,
        ensemble=False,
        method="base",
    )

    assert y_pred.shape == (5,)
    assert low.shape[0] == 5
    assert up.shape[0] == 5


def test_std_check_consistency_raises() -> None:
    score = StdConformityScore()

    def fake_get_estimation_distribution(y_pred, conformity_scores, **kwargs):
        return np.add(y_pred, conformity_scores) + 1.0

    score.get_estimation_distribution = fake_get_estimation_distribution  # type: ignore[method-assign]

    y = np.array([2.0, 3.0])
    y_pred = np.array([1.0, 2.0])
    conformity_scores = np.array([1.0, 1.0])

    with pytest.raises(ValueError, match="are not consistent"):
        score.check_consistency(y, y_pred, conformity_scores)


class TestStdConformityScoreBaseBounds:
    def test_sym_base_bounds_match_upper_conformal_quantile(self) -> None:
        score = StdConformityScore(sym=True)
        X = np.arange(3).reshape(-1, 1)
        estimator: Any = DummyStdEstimator()
        conformity_scores = np.tile(np.arange(1.0, 11.0), (3, 1))
        alpha = np.array([0.1, 0.2])

        y_pred, low, up = score.get_bounds(
            X=X,
            estimator=estimator,
            conformity_scores=conformity_scores,
            alpha_np=alpha,
            ensemble=False,
            method="base",
        )

        expected_radius = np.array([[5.0, 4.5]] * 3)
        np.testing.assert_allclose(low, y_pred[:, None] - expected_radius)
        np.testing.assert_allclose(up, y_pred[:, None] + expected_radius)

    def test_sym_base_infinite_and_low_confidence_bounds(self) -> None:
        score = StdConformityScore(sym=True)
        X = np.arange(3).reshape(-1, 1)
        estimator: Any = DummyStdEstimator()
        conformity_scores = np.tile(np.arange(1.0, 11.0), (3, 1))
        alpha = np.array([0.0, 0.95])

        y_pred, low, up = score.get_bounds(
            X=X,
            estimator=estimator,
            conformity_scores=conformity_scores,
            alpha_np=alpha,
            ensemble=False,
            method="base",
            allow_infinite_bounds=True,
        )

        assert np.isneginf(low[:, 0]).all()
        assert np.isposinf(up[:, 0]).all()
        np.testing.assert_allclose(low[:, 1], y_pred - 0.5)
        np.testing.assert_allclose(up[:, 1], y_pred + 0.5)

    def test_nonsym_base_bounds(self) -> None:
        score = StdConformityScore(sym=False)
        X = np.arange(3).reshape(-1, 1)
        estimator: Any = DummyStdEstimator()
        conformity_scores = np.tile(np.arange(-4.0, 6.0), (3, 1))
        alpha = np.array([0.2, 0.0])

        y_pred, low, up = score.get_bounds(
            X=X,
            estimator=estimator,
            conformity_scores=conformity_scores,
            alpha_np=alpha,
            ensemble=False,
            method="base",
            allow_infinite_bounds=True,
        )

        np.testing.assert_allclose(low[:, 0], y_pred - 2.0)
        np.testing.assert_allclose(up[:, 0], y_pred + 2.5)
        assert np.isneginf(low[:, 1]).all()
        assert np.isposinf(up[:, 1]).all()
