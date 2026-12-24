from __future__ import annotations

from typing import Callable, Iterable, Optional, Tuple, Union, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import RegressorMixin
from sklearn.linear_model import LinearRegression
from sklearn.utils.validation import _num_samples

from mapie.conformity_scores import BaseRegressionScore
from mapie.regression.regression import SplitConformalRegressor
from mapie.utils import _raise_error_if_previous_method_not_called


class CovariateShiftSplitConformalRegressor(SplitConformalRegressor):
    """
    Computes prediction intervals under covariate shift using the weighted split
    conformal regression technique of Tibshirani et al. (2019):

    1. The `fit` method (optional) fits the base regressor to the training data.
    2. The `conformalize` method estimates the uncertainty of the base regressor by
       computing conformity scores and likelihood ratios on the conformalization
       set.
    3. The `predict_interval` method predicts points and intervals.

    The test features may follow a different distribution than the
    conformalization features, as long as the distribution of the target given
    the features is unchanged. Each conformity score is weighted by the likelihood
    ratio of its features. With the true likelihood ratio, and if the test
    features distribution is absolutely continuous with respect to the
    conformalization one, the intervals keep their marginal coverage guarantee on
    the test distribution. With an estimated likelihood ratio, the coverage is
    only approximate. Test samples that are unlikely under the conformalization
    distribution get wider intervals, possibly infinite ones.

    Parameters
    ----------
    likelihood_ratio : Callable[[ArrayLike], ArrayLike]
        Function returning, for each sample of a features array, the likelihood
        ratio of the test features distribution to the conformalization features
        distribution, up to a multiplicative constant. It must return one finite,
        non-negative value per sample, positive for at least one conformalization
        sample.

        When the ratio is unknown, it can be estimated with a probabilistic
        classifier trained to separate features drawn like the conformalization
        set (label 0) from test features (label 1), as `p(1 | x) / p(0 | x)`. See
        the example below.

    estimator : RegressorMixin, default=LinearRegression()
        The base regressor used to predict points.

    confidence_level : Union[float, List[float]], default=0.9
        The confidence level(s) for the prediction intervals, indicating the
        desired coverage probability of the prediction intervals. If a float is
        provided, it represents a single confidence level. If a list, multiple
        prediction intervals for each specified confidence level are returned.

    conformity_score : Union[str, BaseRegressionScore], default="absolute"
        The method used to compute conformity scores. See
        `SplitConformalRegressor`.

    prefit : bool, default=True
        If True, the base regressor must be fitted, and the `fit`
        method must be skipped.

        If False, the base regressor will be fitted during the `fit` method.

    n_jobs : Optional[int], default=None
        The number of jobs to run in parallel when applicable.

    verbose : int, default=0
        Controls the verbosity level.
        Higher values increase the output details.

    References
    ----------
    [1] Tibshirani, R. J., Barber, R. F., Candès, E. J., & Ramdas, A.
    "Conformal Prediction Under Covariate Shift."
    Advances in Neural Information Processing Systems 32 (NeurIPS 2019).

    Examples
    --------
    >>> import numpy as np
    >>> from mapie.regression import CovariateShiftSplitConformalRegressor
    >>> from sklearn.linear_model import LinearRegression, LogisticRegression

    >>> rng = np.random.default_rng(0)
    >>> X_train, X_conformalize = rng.normal(size=(2, 500, 1))
    >>> X_test = rng.normal(loc=0.5, size=(200, 1))
    >>> y_train, y_conformalize = 2 * X_train[:, 0], 2 * X_conformalize[:, 0]
    >>> y_train += rng.normal(size=500)
    >>> y_conformalize += rng.normal(size=500)

    >>> classifier = LogisticRegression().fit(
    ...     np.vstack([X_train, X_test]), np.r_[np.zeros(500), np.ones(200)]
    ... )
    >>> def likelihood_ratio(X):
    ...     proba = classifier.predict_proba(X)
    ...     return proba[:, 1] / proba[:, 0]

    >>> mapie_regressor = CovariateShiftSplitConformalRegressor(
    ...     likelihood_ratio,
    ...     estimator=LinearRegression(),
    ...     confidence_level=0.9,
    ...     prefit=False,
    ... ).fit(X_train, y_train).conformalize(X_conformalize, y_conformalize)

    >>> predicted_points, predicted_intervals = mapie_regressor.predict_interval(X_test)
    """

    def __init__(
        self,
        likelihood_ratio: Callable[[ArrayLike], ArrayLike],
        estimator: RegressorMixin = LinearRegression(),
        confidence_level: Union[float, Iterable[float]] = 0.9,
        conformity_score: Union[str, BaseRegressionScore] = "absolute",
        prefit: bool = True,
        n_jobs: Optional[int] = None,
        verbose: int = 0,
    ) -> None:
        if not callable(likelihood_ratio):
            raise TypeError("`likelihood_ratio` must be callable.")
        super().__init__(
            estimator=estimator,
            confidence_level=confidence_level,
            conformity_score=conformity_score,
            prefit=prefit,
            n_jobs=n_jobs,
            verbose=verbose,
        )
        self._likelihood_ratio = likelihood_ratio

    def conformalize(
        self,
        X_conformalize: ArrayLike,
        y_conformalize: ArrayLike,
        predict_params: Optional[dict] = None,
    ) -> CovariateShiftSplitConformalRegressor:
        """
        Estimates the uncertainty of the base regressor by computing
        conformity scores and likelihood ratios on the conformalization set.

        Parameters
        ----------
        X_conformalize : ArrayLike
            Features of the conformalization set.

        y_conformalize : ArrayLike
            Targets of the conformalization set.

        predict_params : Optional[dict], default=None
            Parameters to pass to the `predict` method of the base regressor.
            These parameters will also be used in the `predict_interval`
            and `predict` methods of this CovariateShiftSplitConformalRegressor.

        Returns
        -------
        Self
            The conformalized CovariateShiftSplitConformalRegressor instance.
        """
        # Computed first, so that an invalid likelihood ratio leaves the
        # regressor unchanged.
        weights = self._compute_likelihood_ratio(X_conformalize)
        if not weights.any():
            raise ValueError(
                "likelihood_ratio must be positive for at least one "
                "conformalization sample."
            )
        super().conformalize(
            X_conformalize, y_conformalize, predict_params=predict_params
        )
        self._conformalize_weights = weights
        return self

    def predict_interval(
        self,
        X: ArrayLike,
        minimize_interval_width: bool = False,
        allow_infinite_bounds: bool = False,
    ) -> Tuple[NDArray, NDArray]:
        """
        Predicts points (using the base regressor) and intervals.

        If several confidence levels were provided during initialisation, several
        intervals will be predicted for each sample. See the return signature.

        Parameters
        ----------
        X : ArrayLike
            Features

        minimize_interval_width : bool, default=False
            Not supported; provided for API compatibility with
            `SplitConformalRegressor`.

        allow_infinite_bounds : bool, default=False
            If True, allows prediction intervals with infinite bounds, returned
            for test samples whose likelihood ratio is too high for the requested
            confidence level. If False, such samples raise an error.

        Returns
        -------
        Tuple[NDArray, NDArray]
            Two arrays:

            - Prediction points, of shape `(n_samples,)`
            - Prediction intervals, of shape `(n_samples, 2, n_confidence_levels)`
        """
        _raise_error_if_previous_method_not_called(
            "predict_interval",
            "conformalize",
            self._is_conformalized,
        )
        if minimize_interval_width:
            raise NotImplementedError(
                "minimize_interval_width is not supported by "
                "CovariateShiftSplitConformalRegressor."
            )

        # Scores are NaN on the samples a score may keep for its own fitting,
        # such as ResidualNormalisedScore.
        is_calibration = ~np.isnan(self.conformity_scores)
        scores = self.conformity_scores[is_calibration]
        # Dividing by the largest weight keeps the cumulative weights from
        # overflowing, and turns a constant likelihood ratio into exact unit
        # weights.
        scale = self._conformalize_weights.max()
        weights = self._conformalize_weights[is_calibration] / scale
        test_weights = self._compute_likelihood_ratio(X) / scale
        alphas = np.array(self._alphas)

        if self._conformity_score.sym:
            quantile_up = _compute_weighted_quantile(
                scores, weights, test_weights, 1 - alphas
            )
            quantile_low = -quantile_up
        else:
            quantile_low = -_compute_weighted_quantile(
                -scores, weights, test_weights, 1 - alphas / 2
            )
            quantile_up = _compute_weighted_quantile(
                scores, weights, test_weights, 1 - alphas / 2
            )

        if not allow_infinite_bounds and np.isinf(quantile_up).any():
            raise ValueError(
                "The conformalization set holds too little weight to reach the "
                "requested confidence level for some test samples: it is too "
                "small, or the likelihood ratio of these test samples is too "
                "high. Set allow_infinite_bounds=True to return infinite bounds "
                "for these samples."
            )

        y_pred = self.predict(X)
        bound_low = self._conformity_score.get_estimation_distribution(
            y_pred[:, np.newaxis], quantile_low, X=X
        )
        bound_up = self._conformity_score.get_estimation_distribution(
            y_pred[:, np.newaxis], quantile_up, X=X
        )
        return y_pred, np.stack([bound_low, bound_up], axis=1)

    def _compute_likelihood_ratio(self, X: ArrayLike) -> NDArray:
        weights = np.asarray(self._likelihood_ratio(X), dtype=float)
        if weights.shape != (_num_samples(X),) or not np.all(
            np.isfinite(weights) & (weights >= 0)
        ):
            raise ValueError(
                "likelihood_ratio must return one finite, non-negative value "
                "per sample."
            )
        return weights


def _compute_weighted_quantile(
    conformity_scores: NDArray,
    conformalize_weights: NDArray,
    test_weights: NDArray,
    levels: NDArray,
) -> NDArray:
    """
    Compute, for each test sample, the quantiles of the distribution putting the
    normalized weights of the conformalization samples on their conformity scores
    and the normalized weight of the test sample on `+inf` (Tibshirani et al.,
    2019, Corollary 1).

    Parameters
    ----------
    conformity_scores : NDArray of shape (n_conformalize,)
        Conformity scores of the conformalization samples.

    conformalize_weights : NDArray of shape (n_conformalize,)
        Likelihood ratios of the conformalization samples.

    test_weights : NDArray of shape (n_test,)
        Likelihood ratios of the test samples.

    levels : NDArray of shape (n_levels,)
        Quantile levels, between 0 and 1.

    Returns
    -------
    NDArray of shape (n_test, n_levels)
        The quantiles, `+inf` where the conformalization samples do not hold
        enough weight to reach the level.
    """
    order = np.argsort(conformity_scores)
    cumulated_weights = np.cumsum(conformalize_weights[order])
    thresholds = (cumulated_weights[-1] + test_weights)[:, np.newaxis] * levels
    ranks = np.searchsorted(cumulated_weights, thresholds)
    return cast(NDArray, np.append(conformity_scores[order], np.inf)[ranks])
