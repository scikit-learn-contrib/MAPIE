from __future__ import annotations

from typing import Any, Iterable, Optional, Tuple, Union, cast
from warnings import warn

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import RegressorMixin
from sklearn.model_selection import BaseCrossValidator

from mapie.conformity_scores import AbsoluteConformityScore, BaseRegressionScore
from mapie.regression._spci import _ResidualQuantileForest, _spci_bounds
from mapie.regression.regression import _MapieRegressor
from mapie.utils import (
    _check_alpha,
    _transform_confidence_level_to_alpha_list,
    check_is_fitted,
)


class TimeSeriesRegressor(_MapieRegressor):
    """
    Prediction intervals with out-of-fold residuals for time series.
    This class has three valid `method` : `"enbpi"`, `"aci"` or `"spci"`

    The prediction intervals are calibrated on a split of the trained data.
    Both strategies are estimating prediction intervals
    on single-output time series.

    EnbPI allows you to update conformal scores using the `update`
    function. It will replace the oldest one with the newest scores.
    It will keep the same amount of total scores

    Actually, EnbPI only corresponds to `TimeSeriesRegressor` if the
    `cv` argument is of type `BlockBootstrap`.

    The ACI strategy allows you to adapt the conformal inference
    (i.e the quantile). If the real values are not in the coverage,
    the size of the intervals will grow. Conversely, if the real values are in
    the coverage, the size of the intervals will decrease. You can use a gamma
    coefficient to adjust the strength of the correction. If the quantile is
    equal to zero, the method will produce an infinite set size.

    The SPCI strategy replaces the empirical quantiles of the residuals by the
    quantiles of the next residual predicted from the latest `window_size`
    residuals with a quantile regression forest, which accounts for serial
    dependence. The interval is the narrowest one among the candidates
    `[Q(beta), Q(1 - alpha + beta)]` with `beta` in `[0, alpha]`. The residuals
    are the ones kept in `conformity_scores_`: call `update` after each new
    observation to slide them, and `predict` gives the intervals for the next
    step. The forest is refitted only when the residuals have changed, see
    `refit_every`.
    It requires the default conformity score and `cv=BlockBootstrap(...)`.
    The SPCI strategy is configured with the `spci_params` dictionary, whose
    optional keys are `"window_size"` (number of past residuals used as input,
    default 10), `"n_estimators"` (number of trees, default 50),
    `"min_samples_leaf"` (default 20) and `"refit_every"` (the forest is
    refitted every `refit_every` calls to `update`, default 1; a larger value
    is faster but the forest is then fitted on older residuals). The forest is
    fitted with `n_jobs` jobs.

    References
    ----------
    Chen Xu, and Yao Xie.
    "Conformal prediction for dynamic time-series."
    https://arxiv.org/abs/2010.09107

    Chen Xu, and Yao Xie.
    "Sequential predictive conformal inference for time series."
    https://arxiv.org/abs/2212.03463

    Isaac Gibbs, Emmanuel Candes
    "Adaptive conformal inference under distribution shift"
    https://proceedings.neurips.cc/paper/2021/file/\
0d441de75945e5acbc865406fc9a2559-Paper.pdf

    Margaux Zaffran et al.
    "Adaptive Conformal Predictions for Time Series"
    https://arxiv.org/pdf/2202.07282.pdf
    """

    cv_need_agg_function_ = _MapieRegressor.cv_need_agg_function_ + ["BlockBootstrap"]
    valid_methods_ = ["enbpi", "aci", "spci"]
    default_sym_ = False

    def __init__(
        self,
        estimator: Optional[RegressorMixin] = None,
        method: str = "enbpi",
        cv: Optional[Union[int, str, BaseCrossValidator]] = None,
        n_jobs: Optional[int] = None,
        agg_function: Optional[str] = "mean",
        verbose: int = 0,
        conformity_score: Optional[BaseRegressionScore] = None,
        random_state: Optional[Union[int, np.random.RandomState]] = None,
        spci_params: Optional[dict] = None,
    ) -> None:
        self.spci_params = spci_params
        super().__init__(
            estimator=estimator,
            method=method,
            cv=cv,
            n_jobs=n_jobs,
            agg_function=agg_function,
            verbose=verbose,
            conformity_score=conformity_score,
            random_state=random_state,
        )

    def _relative_conformity_scores(
        self,
        X: ArrayLike,
        y: ArrayLike,
        ensemble: bool = False,
    ) -> NDArray:
        """
        Compute the conformity scores on a data set.

        Parameters
        ----------
        X : ArrayLike of shape (n_samples, n_features)
            Input data.

        y : ArrayLike of shape (n_samples,)
                Input labels.

        ensemble: bool
            Boolean determining whether the predictions are ensembled or not.
            If `False`, predictions are those of the model trained on the
            whole training set.
            If `True`, predictions from perturbed models are aggregated by
            the aggregation function specified in the `agg_function`
            attribute.
            If `cv` is `"prefit"` or `"split"`, `ensemble` is ignored.

            By default `False`.

        Returns
        -------
            The conformity scores corresponding to the input data set.
        """
        y_pred = super().predict(X, ensemble=ensemble)
        scores = np.array(
            self.conformity_score_function_.get_conformity_scores(y, y_pred, X=X)
        )
        return scores

    def _update_conformity_scores_with_ensemble(
        self,
        X: ArrayLike,
        y: ArrayLike,
        ensemble: bool = False,
    ) -> TimeSeriesRegressor:
        """
        Update the `conformity_scores_` attribute when new data with known
        labels are available.
        Note: Don't use `_update_conformity_scores_with_ensemble` with samples of the training set.

        Parameters
        ----------
        X: ArrayLike of shape (n_samples_test, n_features)
            Input data.

        y: ArrayLike of shape (n_samples_test,)
            Input labels.

        ensemble: bool
            Boolean determining whether the predictions are ensembled or not.
            If `False`, predictions are those of the model trained on the
            whole training set.
            If `True`, predictions from perturbed models are aggregated by
            the aggregation function specified in the `agg_function`
            attribute.
            If `cv` is `"prefit"` or `"split"`, `ensemble` is ignored.

            By default `False`.

        Returns
        -------
        TimeSeriesRegressor
            The model itself.

        Raises
        ------
        ValueError
            If the length of `y` is greater than
            the length of the training set.
        """
        check_is_fitted(self)
        X, y = cast(NDArray, X), cast(NDArray, y)
        m, n = len(X), len(self.conformity_scores_)
        if m > n:
            raise ValueError(
                "The number of observations to update is higher than the"
                "number of training instances."
            )
        new_conformity_scores_ = self._relative_conformity_scores(
            X, y, ensemble=ensemble
        )
        self.conformity_scores_ = np.roll(
            self.conformity_scores_, -len(new_conformity_scores_)
        )
        self.conformity_scores_[-len(new_conformity_scores_) :] = new_conformity_scores_
        return self

    def _get_spci_params(self) -> dict:
        params = {
            "window_size": 10,
            "n_estimators": 50,
            "min_samples_leaf": 20,
            "refit_every": 1,
        }
        params.update(self.spci_params or {})
        unknown = set(params) - {
            "window_size",
            "n_estimators",
            "min_samples_leaf",
            "refit_every",
        }
        if unknown:
            raise ValueError(f"Unknown spci_params keys: {sorted(unknown)}.")
        refit_every = params["refit_every"]
        if not isinstance(refit_every, int) or refit_every < 1:
            raise ValueError("spci_params['refit_every'] must be an integer >= 1.")
        return params

    def fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        groups: Optional[ArrayLike] = None,
        **kwargs: Any,
    ) -> TimeSeriesRegressor:
        if self.method == "spci":
            self._get_spci_params()
        self._spci_cache: Optional[Tuple[NDArray, _ResidualQuantileForest, int]] = None
        super().fit(X, y, groups, **kwargs)
        return self

    def _get_spci_forest(self) -> _ResidualQuantileForest:
        """
        Quantile forest for the current conformity scores (missing scores are
        dropped). It is refitted every `refit_every` changes of the scores; in
        between, only its input window follows the latest scores.
        """
        scores = np.asarray(self.conformity_scores_, dtype=float)
        scores = scores[~np.isnan(scores)]
        cache = getattr(self, "_spci_cache", None)
        if cache is not None and np.array_equal(cache[0], scores):
            return cast(_ResidualQuantileForest, cache[1])
        params = self._get_spci_params()
        refit_every = params.pop("refit_every")
        if cache is not None and cache[2] + 1 < refit_every:
            forest = cast(_ResidualQuantileForest, cache[1]).set_window(scores)
            self._spci_cache = (scores.copy(), forest, cache[2] + 1)
            return forest
        forest = _ResidualQuantileForest(
            random_state=self.random_state, n_jobs=self.n_jobs, **params
        ).fit(scores)
        self._spci_cache = (scores.copy(), forest, 0)
        return forest

    def _predict_spci(
        self,
        X: ArrayLike,
        alpha: NDArray,
        ensemble: bool,
        **predict_params,
    ) -> Tuple[NDArray, NDArray]:
        check_is_fitted(self)
        score = self.conformity_score_function_
        if not isinstance(score, AbsoluteConformityScore) or score.sym:
            raise ValueError(
                "method='spci' requires the default conformity score "
                "(AbsoluteConformityScore with sym=False)."
            )
        y_pred = np.array(
            self.estimator_.predict(
                X, ensemble, return_multi_pred=False, **predict_params
            )
        )
        lower, upper = _spci_bounds(self._get_spci_forest(), alpha)
        bounds = np.stack(
            [y_pred[:, np.newaxis] + lower, y_pred[:, np.newaxis] + upper], axis=1
        )
        return y_pred, bounds

    @staticmethod
    def _check_gamma(gamma: float) -> None:
        """
        Check if gamma is between 0 and 1.

        Parameters
        ----------
        gamma: float

        Raises
        ------
        ValueError
            If gamma is lower than 0 or higher than 1.
        """
        if (gamma < 0) or (gamma > 1):
            raise ValueError("Invalid gamma. Allowed values are between 0 and 1.")

    def _get_alpha(
        self, alpha: Optional[Union[float, Iterable[float]]] = None, reset: bool = False
    ) -> Optional[NDArray]:
        """
        Get and set the current alpha (or confidence_level) value(s) given the
        initial alpha (or confidence_level) value(s) for ACI method.

        This method retrieves the alpha value(s) used for confidence intervals.
        If the alpha value(s) is provided, it returns the current alpha
        value(s) stored in the object. Else, nothing. If the reset flag is set
        to True, it resets the current alpha value(s).

        Parameters
        ----------
        alpha: Optional[NDArray]
            Between `0` and `1`, represents the uncertainty of the
            confidence interval.

            By default `None`.

        reset: bool
            Flag indicating whether to reset the current alpha value(s).

        Returns
        -------
        Optional[Union[float, Iterable[float]]]
            The current alpha value(s) for confidence intervals.
        """
        if "current_alpha" not in self.__dict__ or reset:
            self.current_alpha: dict[float, float] = {}

        if alpha is not None:
            alpha_np = cast(NDArray, _check_alpha(alpha))
            alpha_np = np.round(alpha_np, 2)
            for ix, alpha_checked in enumerate(alpha_np):
                alpha_np[ix] = self.current_alpha.setdefault(
                    alpha_checked, alpha_checked
                )
            alpha = alpha_np
        return alpha

    def adapt_conformal_inference(
        self,
        X: ArrayLike,
        y: ArrayLike,
        gamma: float,
        confidence_level: Optional[Union[float, Iterable[float]]] = None,
        ensemble: bool = False,
        optimize_beta: bool = False,
    ) -> TimeSeriesRegressor:
        """
        Adapt the `alpha_t` attribute when new data with known
        labels are available.

        Parameters
        ----------
        X: ArrayLike of shape (n_samples, n_features)
            Input data.

        y: ArrayLike of shape (n_samples_test,)
            Input labels.

        ensemble: bool
            Boolean determining whether the predictions are ensembled or not.
            If `False`, predictions are those of the model trained on the
            whole training set.
            If `True`, predictions from perturbed models are aggregated by
            the aggregation function specified in the `agg_function`
            attribute.
            If `cv` is `"prefit"` or `"split"`, `ensemble` is ignored.

            By default `False`.

        gamma: float
            Coefficient that decides the correction of the conformal inference.
            If it equals 0, there are no corrections.

        confidence_level: Optional[Union[float, Iterable[float]]]
            Between `0` and `1`, represents the confidence level of the interval.

            By default `None`.

        optimize_beta: bool
            Whether to optimize the PIs' width or not.

            By default `False`.

        Returns
        -------
        TimeSeriesRegressor
            The model itself.

        Raises
        ------
        ValueError
            If the length of `y` is greater than
            the length of the training set.
        """
        if self.method != "aci":
            raise AttributeError(
                "This method can be called only with method='aci', "
                f"not with '{self.method}'."
            )

        check_is_fitted(self)
        self._check_gamma(gamma)
        X, y = cast(NDArray, X), cast(NDArray, y)

        self._get_alpha()
        alpha = self._transform_confidence_level_to_alpha_array(confidence_level)
        if alpha is None:
            alpha = np.array(list(self.current_alpha.keys()))
        alpha_np = cast(NDArray, alpha)

        for x_row, y_row in zip(X, y):
            x = np.expand_dims(x_row, axis=0)
            _, y_pred_bounds = self.predict(
                x,
                ensemble=ensemble,
                confidence_level=1 - alpha_np,
                optimize_beta=optimize_beta,
                allow_infinite_bounds=True,
            )

            for alpha_ix, alpha_0 in enumerate(alpha_np):
                alpha_t = self.current_alpha[alpha_0]

                is_lower_bounded = y_row >= y_pred_bounds[:, 0, alpha_ix]
                is_upper_bounded = y_row <= y_pred_bounds[:, 1, alpha_ix]
                is_not_bounded = not (is_lower_bounded and is_upper_bounded)

                new_alpha_t = alpha_t + gamma * (alpha_0 - is_not_bounded)
                self.current_alpha[alpha_0] = np.clip(new_alpha_t, 0, 1)

        return self

    def update(
        self,
        X: ArrayLike,
        y: ArrayLike,
        ensemble: bool = False,
        confidence_level: Optional[Union[float, Iterable[float]]] = None,
        gamma: float = 0.0,
        optimize_beta: bool = False,
    ) -> TimeSeriesRegressor:
        """
        Update conformity scores

        Parameters
        ----------
        X: ArrayLike of shape (n_samples, n_features)
            Input data.

        y: ArrayLike of shape (n_samples_test,)
            Input labels.

        ensemble: bool
            Boolean determining whether the predictions are ensembled or not.
            If `False`, predictions are those of the model trained on the
            whole training set.
            If `True`, predictions from perturbed models are aggregated by
            the aggregation function specified in the `agg_function`
            attribute.
            If `cv` is `"prefit"` or `"split"`, `ensemble` is ignored.

            By default `False`.

        confidence_level: Optional[Union[float, Iterable[float]]]
            (deprecated)
            Between `0` and `1`, represents the confidence level of the interval.

            By default `None`.

        gamma: float
            (deprecated)
            Coefficient that decides the correction of the conformal inference.
            If it equals 0, there are no corrections.

            By default `0.`.

        optimize_beta: bool
            (deprecated)
            Whether to optimize the PIs' width or not.

            By default `False`.

        Returns
        -------
        TimeSeriesRegressor
            The model itself.

        Raises
        ------
        ValueError
            If the length of `y` is greater than
            the length of the training set.
        """
        warn("""
        This function behavior has been changed to allow updating the scores even when using ACI.
        Currently the parameters confidence_level and optimize_beta have no effect. They are kept
        for API stability and will be removed in a future release.
        If you want to adapt confidence level, use adapt_conformal_inference instead.
        """)
        self._check_method(self.method)
        if self.method not in ["enbpi", "aci", "spci"]:
            raise ValueError(
                f"Invalid method. Allowed values are {self.valid_methods_}."
            )

        return self._update_conformity_scores_with_ensemble(X, y, ensemble=ensemble)

    # Overriding _MapieRegressor .predict method here. Bad practise, but this
    # inheritance is questionable and will probably be reconsidered anyway.
    def predict(  # type: ignore[override]
        self,
        X: ArrayLike,
        ensemble: bool = False,
        confidence_level: Optional[Union[float, Iterable[float]]] = None,
        optimize_beta: bool = False,
        allow_infinite_bounds: bool = False,
        **predict_params,
    ) -> Union[NDArray, Tuple[NDArray, NDArray]]:
        """
        Predict target on new samples with confidence intervals.

        Parameters
        ----------
        X: ArrayLike of shape (n_samples, n_features)
            Test data.

        ensemble: bool
            Boolean determining whether the predictions are ensembled or not.
            If `False`, predictions are those of the model trained on the
            whole training set.
            If `True`, predictions from perturbed models are aggregated by
            the aggregation function specified in the `agg_function`
            attribute.
            If `cv` is `"prefit"` or `"split"`, `ensemble` is ignored.

            By default `False`.

        confidence_level: Optional[Union[float, Iterable[float]]]
            Between `0` and `1`, represents the confidence level of the interval.

            By default `None`.

        optimize_beta: bool
            Whether to optimize the PIs' width or not.

            By default `False`.

        allow_infinite_bounds: bool
            Allow infinite prediction intervals to be produced.

        predict_params : dict
            Additional predict parameters.

        Returns
        -------
        Union[NDArray, Tuple[NDArray, NDArray]]
            - NDArray of shape (n_samples,) if `alpha` is `None`.
            - Tuple[NDArray, NDArray] of shapes (n_samples,) and
              (n_samples, 2, n_alpha) if `alpha` is not `None`.
              - [:, 0, :]: Lower bound of the prediction interval.
              - [:, 1, :]: Upper bound of the prediction interval.
        """
        alpha = self._transform_confidence_level_to_alpha_array(confidence_level)
        if alpha is None:
            super().predict(
                X,
                ensemble=ensemble,
                alpha=alpha,
                optimize_beta=optimize_beta,
                **predict_params,
            )
        if self.method == "spci" and alpha is not None:
            return self._predict_spci(X, alpha, ensemble, **predict_params)
        if self.method == "aci":
            alpha = self._get_alpha(alpha)

        return super().predict(
            X,
            ensemble=ensemble,
            alpha=alpha,
            optimize_beta=optimize_beta,
            allow_infinite_bounds=allow_infinite_bounds,
            **predict_params,
        )

    # The public API changed from alpha to confidence_level.
    # TODO: refactor this class to use confidence_level everywhere
    @staticmethod
    def _transform_confidence_level_to_alpha_array(
        confidence_level: Optional[Union[float, Iterable[float]]] = None,
    ) -> Optional[NDArray]:
        confidence_level = cast(Optional[NDArray], _check_alpha(confidence_level))
        if confidence_level is None:
            alpha = None
        else:
            alpha = np.array(
                _transform_confidence_level_to_alpha_list(confidence_level)
            )
        return alpha

    @property
    def conformity_scores(self) -> NDArray:
        """
        Returns the conformity scores computed by the `fit` method on the
        out-of-resample predictions of the bootstrap ensemble.

        Returns
        -------
        NDArray
            Array of conformity scores, with shape `(n_samples,)`.
        """
        check_is_fitted(self)
        return cast(NDArray, self.conformity_scores_)
