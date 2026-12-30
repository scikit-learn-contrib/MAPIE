from abc import ABCMeta, abstractmethod
from typing import Tuple, cast

import numpy as np
from numpy.typing import NDArray

from mapie._machine_precision import EPSILON
from mapie.conformity_scores.interface import BaseConformityScore
from mapie.estimator.regressor import _Conformalizer
from mapie.utils import _compute_regression_quantile


class BaseRegressionScore(BaseConformityScore, metaclass=ABCMeta):
    """
    Base conformity score class for regression task.

    This class should not be used directly. Use derived classes instead.

    Parameters
    ----------
    sym: bool
        Whether to consider the conformity score as symmetrical or not.

    consistency_check: bool, optional
        Whether to check the consistency between the methods
        `get_estimation_distribution` and `get_conformity_scores`.
        If `True`, the following equality must be verified::

            y == self.get_estimation_distribution(
                y_pred,
                self.get_conformity_scores(y, y_pred, **kwargs),
                **kwargs)

        By default `True`.

    eps: float, optional
        Threshold to consider when checking the consistency
        between `get_estimation_distribution` and `get_conformity_scores`.
        It should be specified if `consistency_check==True`.

        By default, it is defined by the default precision.
    """

    def __init__(
        self,
        sym: bool,
        consistency_check: bool = True,
        eps: float = float(EPSILON),
    ):
        super().__init__()
        self.sym = sym
        self.consistency_check = consistency_check
        self.eps = eps

    @abstractmethod
    def get_signed_conformity_scores(
        self, y: NDArray, y_pred: NDArray, **kwargs
    ) -> NDArray:
        """
        Placeholder for `get_conformity_scores`.
        Subclasses should implement this method!

        Compute the sample conformity scores given the predicted and
        observed targets.

        Parameters
        ----------
        y: NDArray of shape (n_samples,)
            Observed target values.

        y_pred: NDArray of shape (n_samples,)
            Predicted target values.

        Returns
        -------
        NDArray of shape (n_samples, )
            Signed conformity scores.
        """

    def get_conformity_scores(self, y: NDArray, y_pred: NDArray, **kwargs) -> NDArray:
        """
        Get the conformity score considering the symmetrical property if so.

        Parameters
        ----------
        y: NDArray of shape (n_samples,)
            Observed target values.

        y_pred: NDArray of shape (n_samples,)
            Predicted target values.

        Returns
        -------
        NDArray of shape (n_samples,)
            Conformity scores.
        """
        conformity_scores = self.get_signed_conformity_scores(y, y_pred, **kwargs)

        if self.consistency_check:
            self.check_consistency(y, y_pred, conformity_scores, **kwargs)
        if self.sym:
            conformity_scores = np.abs(conformity_scores)
        return conformity_scores

    def check_consistency(
        self, y: NDArray, y_pred: NDArray, conformity_scores: NDArray, **kwargs
    ) -> None:
        """
        Check consistency between the following methods:
        `get_estimation_distribution` and `get_signed_conformity_scores`

        The following equality should be verified::

            y == self.get_estimation_distribution(
                y_pred,
                self.get_conformity_scores(y, y_pred, **kwargs),
                **kwargs)

        Parameters
        ----------
        y: NDArray of shape (n_samples,)
            Observed target values.

        y_pred: NDArray of shape (n_samples,)
            Predicted target values.

        conformity_scores: NDArray of shape (n_samples,)
            Conformity scores.

        Raises
        ------
        ValueError
            If the two methods are not consistent.
        """
        score_distribution = self.get_estimation_distribution(
            y_pred, conformity_scores, **kwargs
        )
        abs_conformity_scores = np.abs(np.subtract(score_distribution, y))
        max_conf_score: float = np.max(abs_conformity_scores)
        if max_conf_score > self.eps:
            raise ValueError(
                "The two functions get_conformity_scores and "
                "get_estimation_distribution of the BaseRegressionScore class "
                "are not consistent. "
                "The following equation must be verified: "
                "self.get_estimation_distribution(y_pred, "
                "self.get_conformity_scores(y, y_pred)) == y. "
                f"The maximum conformity score is {max_conf_score}. "
                "The eps attribute may need to be increased if you are "
                "sure that the two methods are consistent."
            )

    @abstractmethod
    def get_estimation_distribution(
        self, y_pred: NDArray, conformity_scores: NDArray, **kwargs
    ) -> NDArray:
        """
        Placeholder for `get_estimation_distribution`.
        Subclasses should implement this method!

        Compute samples of the estimation distribution given the predicted
        targets and the conformity scores.

        Parameters
        ----------
        y_pred: NDArray of shape (n_samples,)
            Predicted target values.

        conformity_scores: NDArray of shape (n_samples,)
            Conformity scores.

        Returns
        -------
        NDArray of shape (n_samples,)
            Observed values.
        """

    @staticmethod
    def _beta_optimize(
        alpha_np: NDArray,
        upper_bounds: NDArray,
        lower_bounds: NDArray,
    ) -> NDArray:
        """
        Minimize the width of the PIs, for a given difference of quantiles.

        Parameters
        ----------
        alpha_np: NDArray of shape (n_alpha,)
            The quantiles to compute.

        upper_bounds: NDArray of shape (n_samples,)
            The array of upper values.

        lower_bounds: NDArray of shape (n_samples,)
            The array of lower values.

        Returns
        -------
        NDArray of shape (n_alpha,)
            Array of betas minimizing the differences
            `(1-alpha+beta)-quantile - beta-quantile`.
        """
        n = len(lower_bounds)
        upper_f = upper_bounds.astype(float)
        lower_f = lower_bounds.astype(float)
        beta_np = cast(
            NDArray[np.float64],
            np.full(shape=(len(alpha_np),), fill_value=np.nan, dtype=float),
        )
        for ind_alpha, _alpha in enumerate(alpha_np):
            _alpha = float(_alpha)
            betas = np.linspace(
                1 - (n / (n + 1)),
                _alpha,
                num=100,
                endpoint=True,
            )
            one_alpha_beta = np.nanquantile(
                upper_f,
                1 - _alpha + betas,
                method="higher",
            )
            beta = np.nanquantile(
                lower_f,
                betas,
                method="lower",
            )
            beta_np[ind_alpha] = betas[np.argmin(one_alpha_beta - beta)]

        return beta_np

    def _get_predictions(
        self,
        X: NDArray,
        alpha_np: NDArray,
        estimator: _Conformalizer,
        ensemble: bool,
        **predict_params,
    ) -> Tuple[NDArray, NDArray, NDArray]:
        """
        Predict the point predictions and the bounds to calibrate.

        `_Conformalizer._predict` implementations do not share a single output
        layout: the bounds may hold one column per estimator, as
        `EnsembleRegressor` does for the `"plus"` method, or one column per
        confidence level, as `_QuantileConformalizer` does. This method narrows
        every layout to the one `get_bounds` calibrates.

        Parameters
        ----------
        X: NDArray of shape (n_samples, n_features)
            Observed feature values.

        alpha_np: NDArray of shape (n_alpha,)
            NDArray of floats between `0` and `1`, represents the
            uncertainty of the confidence interval.

        estimator: _Conformalizer
            Estimator that is fitted to predict y from X.

        ensemble: bool
            Boolean determining whether the predictions are ensembled or not.

        **predict_params: dict
            Parameters to pass to the `predict` method of the regressors held by
            the estimator.

        Returns
        -------
        Tuple[NDArray, NDArray, NDArray]
            - The point predictions of shape (n_samples,).
            - The lower bounds to calibrate, of shape (n_samples, n_predictions).
            - The upper bounds to calibrate, of shape (n_samples, n_predictions).
        """
        y_pred, y_pred_low, y_pred_up = cast(
            Tuple[NDArray, NDArray, NDArray],
            estimator._predict(X, ensemble, **predict_params),
        )

        return (
            np.asarray(y_pred),
            self._narrow_bounds_to_alpha(y_pred_low, alpha_np, estimator),
            self._narrow_bounds_to_alpha(y_pred_up, alpha_np, estimator),
        )

    @staticmethod
    def _narrow_bounds_to_alpha(
        bounds: NDArray, alpha_np: NDArray, estimator: _Conformalizer
    ) -> NDArray:
        """
        Narrow predicted bounds to the confidence levels of `alpha_np`.

        Bounds always hold one row per sample and one column per prediction, as
        both `EnsembleRegressor.predict` and `_QuantileConformalizer._predict`
        return them: they are broadcast against quantiles of shape (1, n_alpha)
        for the `"base"` method, which a 1-dimensional array would silently
        transpose.

        Conformalizers fitting one set of quantile estimators per confidence
        level, such as `_QuantileConformalizer`, return one column per level of
        `estimator.alpha`, in that order: only the columns of the requested
        levels are kept. Any other layout, such as the one column per estimator
        of the `"plus"` method, is left untouched.

        Parameters
        ----------
        bounds: NDArray of shape (n_samples, n_predictions)
            Predicted bounds of one side of the intervals.

        alpha_np: NDArray of shape (n_alpha,)
            NDArray of floats between `0` and `1`, represents the
            uncertainty of the confidence interval.

        estimator: _Conformalizer
            Estimator the bounds were predicted with.

        Returns
        -------
        NDArray of shape (n_samples, n_predictions)
            Bounds of the requested confidence levels.
        """
        bounds_np = np.asarray(bounds)

        levels = getattr(estimator, "alpha", None)
        if levels is None:
            return bounds_np

        levels_np = np.ravel(np.asarray(levels, dtype=float))

        # The `"plus"` method of `_QuantileConformalizer` predicts one bound per
        # conformalization sample and per level, hence the level axis comes last.
        if bounds_np.ndim == 3:
            columns = [
                int(np.flatnonzero(np.isclose(levels_np, alpha))[0])
                for alpha in alpha_np
            ]
            return (
                bounds_np[..., columns[0]]
                if len(columns) == 1
                else bounds_np[..., columns]
            )

        if levels_np.size < 2 or bounds_np.shape[1] != levels_np.size:
            return bounds_np

        columns = [
            int(np.flatnonzero(np.isclose(levels_np, alpha))[0]) for alpha in alpha_np
        ]

        return bounds_np[:, columns]

    def get_bounds(
        self,
        X: NDArray,
        alpha_np: NDArray,
        estimator: _Conformalizer,
        conformity_scores: NDArray,
        ensemble: bool = False,
        method: str = "base",
        optimize_beta: bool = False,
        allow_infinite_bounds: bool = False,
        **predict_params,
    ) -> Tuple[NDArray, NDArray, NDArray]:
        """
        Compute bounds of the prediction intervals from the observed values,
        the estimator of type `_Conformalizer` and the conformity scores.

        Parameters
        ----------
        X: NDArray of shape (n_samples, n_features)
            Observed feature values.

        alpha_np: NDArray of shape (n_alpha,)
            NDArray of floats between `0` and `1`, represents the
            uncertainty of the confidence interval.

        estimator: _Conformalizer
            Estimator that is fitted to predict y from X.

        conformity_scores: NDArray of shape (n_samples,)
            Conformity scores.

        ensemble: bool
            Boolean determining whether the predictions are ensembled or not.

            By default `False`.

        method: str
            Method to choose for prediction interval estimates.
            The `"plus"` method implies that the quantile is calculated
            after estimating the bounds, whereas the other methods
            (among the `"naive"`, `"base"` or `"minmax"` methods,
            for example) do the opposite.

            By default `base`.

        optimize_beta: bool
            Whether to optimize the PIs' width or not.

            By default `False`.

        allow_infinite_bounds: bool
            Allow infinite prediction intervals to be produced.

            By default `False`.

        **predict_params: dict
            Parameters to pass to the `predict` method of the regressors held by
            the estimator.

        Returns
        -------
        Tuple[NDArray, NDArray, NDArray]
            - The predictions itself. (y_pred) of shape (n_samples,).
            - The lower bounds of the prediction intervals of shape
              (n_samples, n_alpha).
            - The upper bounds of the prediction intervals of shape
              (n_samples, n_alpha).

        Raises
        ------
        ValueError
            If beta optimisation with symmetrical conformity score function.
        """
        if self.sym and optimize_beta:
            raise ValueError(
                "Interval width minimization cannot be used with a "
                + "symmetrical conformity score function."
            )

        # Scores are one-dimensional when a single distribution calibrates both bounds,
        # and hold one row per side otherwise. Every row follows the same `y - y_pred`
        # orientation, so both cases share the formulas below; only the array each side
        # reads from differs.
        conformity_scores_low = conformity_scores_up = conformity_scores

        if conformity_scores.ndim > 1:
            conformity_scores_low = conformity_scores[0, ...]
            conformity_scores_up = conformity_scores[1, ...]

        y_pred, y_pred_low, y_pred_up = self._get_predictions(
            X, alpha_np, estimator, ensemble, **predict_params
        )
        signed = -1 if self.sym else 1

        if optimize_beta:
            beta_np = self._beta_optimize(
                alpha_np,
                conformity_scores_up,
                conformity_scores_low,
            )
        else:
            beta_np = alpha_np / 2

        if method == "plus":
            alpha_low = alpha_np if self.sym else beta_np
            alpha_up = 1 - alpha_np if self.sym else 1 - alpha_np + beta_np

            distribution_low = self.get_estimation_distribution(
                y_pred_low, signed * conformity_scores_low, X=X
            )
            distribution_up = self.get_estimation_distribution(
                y_pred_up, conformity_scores_up, X=X
            )
            bound_low = _compute_regression_quantile(
                distribution_low,
                alpha_low,
                axis=1,
                reverse=True,
                unbounded=allow_infinite_bounds,
            )
            bound_up = _compute_regression_quantile(
                distribution_up, alpha_up, axis=1, unbounded=allow_infinite_bounds
            )

        else:
            if self.sym:
                alpha_ref = 1 - alpha_np
                quantile_ref = _compute_regression_quantile(
                    conformity_scores[..., np.newaxis],
                    alpha_ref,
                    axis=0,
                    unbounded=allow_infinite_bounds,
                )
                quantile_low, quantile_up = -quantile_ref, quantile_ref

            else:
                # Each side gets its own one-sided coverage, `beta` below and
                # `1 - alpha + beta` above, read from its own conformity scores.
                alpha_low, alpha_up = beta_np, 1 - alpha_np + beta_np

                quantile_low = _compute_regression_quantile(
                    conformity_scores_low[..., np.newaxis],
                    alpha_low,
                    axis=0,
                    reverse=True,
                    unbounded=allow_infinite_bounds,
                )

                quantile_up = _compute_regression_quantile(
                    conformity_scores_up[..., np.newaxis],
                    alpha_up,
                    axis=0,
                    unbounded=allow_infinite_bounds,
                )
            bound_low = self.get_estimation_distribution(y_pred_low, quantile_low, X=X)
            bound_up = self.get_estimation_distribution(y_pred_up, quantile_up, X=X)

        return y_pred, bound_low, bound_up

    def predict_set(self, X: NDArray, alpha_np: NDArray, **kwargs):
        """
        Compute the prediction sets on new samples based on the uncertainty of
        the target confidence set.

        Parameters
        -----------
        X: NDArray of shape (n_samples,)
            The input data or samples for prediction.

        alpha_np: NDArray of shape (n_alpha, )
            Represents the uncertainty of the confidence set to produce.

        **kwargs: dict
            Additional keyword arguments.

        Returns
        --------
        result
            The prediction sets for each sample and each alpha level.
            The output structure depends on the `get_bounds` method.
        """
        return self.get_bounds(X=X, alpha_np=alpha_np, **kwargs)

    def get_effective_calibration_samples(self, scores: NDArray):
        """
        Calculates the effective number of calibration samples.

        Parameters
        ----------
        scores: NDArray
            An array of scores.

        Returns
        -------
        n: int
            The effective number of calibration samples.
        """
        scores = scores[0] if scores.ndim > 1 else scores
        n: int = np.sum(~np.isnan(scores))
        # if is needed for bi-lateral quantile
        if not self.sym:
            n //= 2
        return n
