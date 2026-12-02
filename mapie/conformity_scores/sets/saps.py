from typing import Optional, Tuple, Union, cast

import numpy as np
from numpy.typing import NDArray
from sklearn.model_selection import BaseCrossValidator
from sklearn.utils import check_random_state

from mapie._machine_precision import EPSILON
from mapie.conformity_scores.classification import BaseClassificationScore
from mapie.conformity_scores.sets.utils import check_include_last_label
from mapie.utils import _compute_classification_quantile


class SAPSConformityScore(BaseClassificationScore):
    """
    Sorted Adaptive Prediction Sets (SAPS) method-based non-conformity score.

    SAPS retains only the highest predicted probability and replaces all
    lower-ranked probabilities with a constant positive ranking penalty
    ``weight`` [1]. This mitigates the inflation of prediction set sizes
    caused by noisy tail probabilities in Adaptive Prediction Sets (APS),
    while requiring only a single hyperparameter and no extra hold-out split.

    For an observation :math:`x` with maximum predicted probability
    :math:`\\hat{\\pi}_{\\max}(x)` and a candidate label :math:`y` of 1-based
    descending rank :math:`o(x, y) \\in \\{1, \\dots, K\\}`, the randomized
    SAPS score with :math:`u \\sim \\mathrm{Uniform}[0, 1]` is:

    .. math::
        S_{\\text{SAPS}}(x, y, u; \\lambda) =
        \\begin{cases}
            u \\cdot \\hat{\\pi}_{\\max}(x), & o(x, y) = 1, \\\\
            \\hat{\\pi}_{\\max}(x) + (o(x, y) - 2 + u) \\cdot \\lambda,
            & o(x, y) \\ge 2.
        \\end{cases}

    Parameters
    ----------
    weight : float, default=0.2
        Positive ranking weight :math:`\\lambda > 10^{-8}` (strictly greater
        than ``EPSILON``) assigned to every rank beyond the top-1 predicted
        class. Larger values penalize lower-ranked labels more strongly,
        yielding smaller prediction sets.

    randomize : bool, default=True
        Whether to apply uniform randomization during calibration score
        computation as in [1]. In split/prefit conformal prediction under
        exchangeability, ``randomize=True`` with
        ``include_last_label="randomized"`` guarantees coverage
        :math:`\\ge 1 - \\alpha` (and tight coverage in
        :math:`[1 - \\alpha, 1 - \\alpha + 1/(n+1)]` up to numerical tolerance
        ``EPSILON`` when scores are continuous), and with
        ``include_last_label=True`` yields conservative coverage
        :math:`\\ge 1 - \\alpha` without empty sets. Combining
        ``randomize=True`` with ``include_last_label=False`` is rejected
        because it mismatches randomized calibration scores with deterministic
        upper prediction scores; set ``randomize=False`` for deterministic
        ``include_last_label=False``.

    Attributes
    ----------
    weight : float
        Positive ranking weight :math:`\\lambda`.

    randomize : bool
        Whether uniform randomization is applied to calibration scores.

    classes : Optional[ArrayLike]
        Names of the classes.

    random_state : Optional[Union[int, np.random.RandomState]]
        Pseudo random number generator state. When an integer seed is
        provided, independent child streams are spawned for calibration and
        prediction via ``numpy.random.SeedSequence``.

    quantiles_ : ArrayLike of shape (n_alpha,)
        The quantiles estimated from ``get_sets`` method.

    References
    ----------
    [1] Jianguo Huang, Huajun Xi, Linjun Zhang, Huaxiu Yao, Yue Qiu, and
    Hongxin Wei.
    "Conformal Prediction for Deep Classifier via Label Ranking."
    International Conference on Machine Learning (ICML), 2024.

    Examples
    --------
    >>> from sklearn.datasets import make_classification
    >>> from sklearn.linear_model import LogisticRegression
    >>> from mapie.classification import SplitConformalClassifier
    >>> from mapie.conformity_scores import SAPSConformityScore
    >>> from mapie.utils import train_conformalize_test_split
    >>> X, y = make_classification(
    ...     n_samples=300, n_features=6, n_informative=4,
    ...     n_classes=4, n_clusters_per_class=1, random_state=42,
    ... )
    >>> (
    ...     X_train, X_conf, X_test,
    ...     y_train, y_conf, y_test,
    ... ) = train_conformalize_test_split(
    ...     X, y, train_size=0.6, conformalize_size=0.2,
    ...     test_size=0.2, random_state=42,
    ... )
    >>> clf = SplitConformalClassifier(
    ...     estimator=LogisticRegression(),
    ...     confidence_level=0.9,
    ...     conformity_score=SAPSConformityScore(weight=0.2),
    ...     prefit=False,
    ...     random_state=42,
    ... ).fit(X_train, y_train).conformalize(X_conf, y_conf)
    >>> _, y_ps = clf.predict_set(X_test)
    >>> y_ps.shape
    (60, 4, 1)
    """

    def __init__(self, weight: float = 0.2, randomize: bool = True) -> None:
        super().__init__()
        if (
            isinstance(weight, bool)
            or not isinstance(weight, (int, float, np.integer, np.floating))
            or not np.isfinite(weight)
            or weight <= EPSILON
        ):
            raise ValueError(
                "Invalid weight argument. Must be a finite float strictly "
                f"greater than {EPSILON}."
            )
        if not isinstance(randomize, bool):
            raise ValueError("Invalid randomize argument. Must be a boolean.")
        self.weight = float(weight)
        self.randomize = randomize

    def _get_rng(self, stream_index: int) -> np.random.RandomState:
        """
        Return a RandomState for calibration (``stream_index=0``) or
        prediction (``stream_index=1``).

        When ``self.random_state`` is an integer seed, independent child
        streams are spawned so calibration and prediction do not reuse the
        same uniform sequence while remaining deterministic across calls.
        """
        if isinstance(self.random_state, (int, np.integer)):
            child_seed = np.random.SeedSequence(int(self.random_state)).spawn(2)[
                stream_index
            ]
            return np.random.RandomState(np.random.MT19937(child_seed))
        return cast(np.random.RandomState, check_random_state(self.random_state))

    def _compute_saps_bounds(
        self, y_pred_proba: NDArray
    ) -> Tuple[NDArray, NDArray, NDArray]:
        """
        Compute lower score, upper score, and randomization step for each
        sample and class.

        Parameters
        ----------
        y_pred_proba : NDArray of shape (n_samples, n_classes) or
            (n_samples, n_classes, n_estimators)
            Predicted class probabilities.

        Returns
        -------
        Tuple[NDArray, NDArray, NDArray]
            ``(s_lower, s_upper, step)``, each matching ``y_pred_proba.shape``.
        """
        order = np.argsort(-y_pred_proba, axis=1, kind="stable")
        ranks = np.argsort(order, axis=1) + 1
        p_max = np.max(y_pred_proba, axis=1, keepdims=True)
        with np.errstate(over="ignore"):
            s_upper = p_max + (ranks - 1) * self.weight
        if not np.all(np.isfinite(s_upper)):
            raise ValueError(
                "Overflow encountered while computing SAPS scores. "
                "Use a smaller finite value for `weight`."
            )
        step = np.where(ranks == 1, p_max, self.weight)
        s_lower = np.where(ranks == 1, 0.0, p_max + (ranks - 2) * self.weight)
        return (
            cast(NDArray, s_lower),
            cast(NDArray, s_upper),
            cast(NDArray, step),
        )

    def get_conformity_scores(
        self, y: NDArray, y_pred: NDArray, y_enc: Optional[NDArray] = None, **kwargs
    ) -> NDArray:
        """
        Compute SAPS non-conformity scores on the conformalization set.

        Parameters
        ----------
        y : NDArray of shape (n_samples,)
            Observed target values (not used directly; ``y_enc`` is used).

        y_pred : NDArray of shape (n_samples, n_classes)
            Predicted class probabilities.

        y_enc : Optional[NDArray] of shape (n_samples,)
            Target values encoded as integers in ``[0, n_classes - 1]``.

        Returns
        -------
        NDArray of shape (n_samples, 1)
            SAPS conformity scores.
        """
        y_enc = cast(NDArray, y_enc)
        _, s_upper, step = self._compute_saps_bounds(y_pred)
        idx = y_enc.reshape(-1, 1)
        scores = np.take_along_axis(s_upper, idx, axis=1)
        if self.randomize:
            step_true = np.take_along_axis(step, idx, axis=1)
            random_state = self._get_rng(stream_index=0)
            u = random_state.uniform(size=(len(y_pred), 1))
            scores = scores - u * step_true
        return cast(NDArray, scores)

    def get_predictions(
        self,
        X: NDArray,
        alpha_np: NDArray,
        y_pred_proba: NDArray,
        cv: Optional[Union[int, str, BaseCrossValidator]],
        agg_scores: Optional[str] = "mean",
        **kwargs,
    ) -> NDArray:
        """
        Prepare predicted probabilities for prediction set construction.

        Parameters
        ----------
        X : NDArray of shape (n_samples, n_features)
            Observed feature values (not used since probabilities are passed).

        alpha_np : NDArray of shape (n_alpha,)
            Uncertainty levels in ``(0, 1)``.

        y_pred_proba : NDArray
            Predicted probabilities from the estimator.

        cv : Optional[Union[int, str, BaseCrossValidator]]
            Cross-validation strategy used by the estimator.

        agg_scores : Optional[str], default="mean"
            Score aggregation method (``"mean"`` or ``"crossval"``).

        Returns
        -------
        NDArray
            Prepared probabilities array.
        """
        if agg_scores != "crossval":
            y_pred_proba = np.repeat(
                y_pred_proba[:, :, np.newaxis], len(alpha_np), axis=2
            )
        return y_pred_proba

    def get_conformity_score_quantiles(
        self,
        conformity_scores: NDArray,
        alpha_np: NDArray,
        cv: Optional[Union[int, str, BaseCrossValidator]],
        agg_scores: Optional[str] = "mean",
        **kwargs,
    ) -> NDArray:
        """
        Compute conformity score quantiles for each uncertainty level.

        Parameters
        ----------
        conformity_scores : NDArray of shape (n_samples, 1)
            Conformity scores computed on the conformalization set.

        alpha_np : NDArray of shape (n_alpha,)
            Uncertainty levels in ``(0, 1)``.

        cv : Optional[Union[int, str, BaseCrossValidator]]
            Cross-validation strategy used by the estimator.

        agg_scores : Optional[str], default="mean"
            Score aggregation method (``"mean"`` or ``"crossval"``).

        Returns
        -------
        NDArray of shape (n_alpha,)
            Quantiles (or cross-conformal thresholds) for each alpha.
        """
        n = len(conformity_scores)
        if cv == "prefit" or agg_scores == "mean":
            quantiles_ = _compute_classification_quantile(conformity_scores, alpha_np)
        else:
            quantiles_ = (n + 1) * (1 - alpha_np)
        return cast(NDArray, quantiles_)

    def _compute_test_scores(
        self,
        y_pred_proba: NDArray,
        include_last_label: Optional[Union[bool, str]],
    ) -> NDArray:
        """
        Compute per-class SAPS scores at test time according to
        ``include_last_label``.
        """
        s_lower, s_upper, step = self._compute_saps_bounds(y_pred_proba)
        if include_last_label == "randomized":
            random_state = self._get_rng(stream_index=1)
            u_shape: Tuple[int, ...] = (
                (y_pred_proba.shape[0], 1, 1)
                if y_pred_proba.ndim == 3
                else (y_pred_proba.shape[0], 1)
            )
            u = random_state.uniform(size=u_shape)
            return cast(NDArray, s_upper - u * step)
        if include_last_label:
            return s_lower
        return s_upper

    def get_prediction_sets(
        self,
        y_pred_proba: NDArray,
        conformity_scores: NDArray,
        alpha_np: NDArray,
        cv: Optional[Union[int, str, BaseCrossValidator]],
        agg_scores: Optional[str] = "mean",
        include_last_label: Optional[Union[bool, str]] = True,
        **kwargs,
    ) -> NDArray:
        """
        Generate prediction sets from predicted probabilities and conformity
        score quantiles.

        Parameters
        ----------
        y_pred_proba : NDArray of shape (n_samples, n_classes, n_alpha) or
            (n_samples, n_classes, n_train)
            Prepared predicted probabilities from ``get_predictions``.

        conformity_scores : NDArray of shape (n_train, 1)
            Conformity scores computed on the conformalization set.

        alpha_np : NDArray of shape (n_alpha,)
            Uncertainty levels in ``(0, 1)``.

        cv : Optional[Union[int, str, BaseCrossValidator]]
            Cross-validation strategy used by the estimator.

        agg_scores : Optional[str], default="mean"
            Score aggregation method (``"mean"`` or ``"crossval"``).

        include_last_label : Optional[Union[bool, str]], default=True
            Boundary label inclusion strategy:

            - ``True``: includes every label whose lower SAPS score does not
              exceed the quantile (conservative, never produces empty sets,
              guarantees coverage :math:`\\ge 1 - \\alpha` in split/prefit).
            - ``False``: includes only labels whose upper SAPS score does not
              exceed the quantile. Requires ``randomize=False`` so calibration
              and prediction use matching deterministic scores.
            - ``"randomized"``: applies uniform randomization as in [1]. When
              paired with ``randomize=True`` in split/prefit under
              exchangeability, guarantees coverage :math:`\\ge 1 - \\alpha` (and
              tight coverage in :math:`[1 - \\alpha, 1 - \\alpha + 1/(n+1)]` up
              to numerical tolerance ``EPSILON`` when scores are continuous);
              with ``randomize=False``, coverage is conservative
              (:math:`\\ge 1 - \\alpha`).

        Returns
        -------
        NDArray of shape (n_samples, n_classes, n_alpha)
            Boolean prediction sets indicating included classes.
        """
        include_last_label = check_include_last_label(include_last_label)
        if self.randomize and include_last_label is False:
            raise ValueError(
                "randomize=True is incompatible with include_last_label=False "
                "because randomized calibration scores underestimate "
                "deterministic upper prediction scores. Use "
                "include_last_label=True or 'randomized', or set "
                "randomize=False."
            )

        if cv == "prefit" or agg_scores == "mean":
            s_test = self._compute_test_scores(
                y_pred_proba[:, :, 0], include_last_label
            )
            prediction_sets = np.less_equal(
                s_test[:, :, np.newaxis] - self.quantiles_[np.newaxis, np.newaxis, :],
                EPSILON,
            )
        else:
            s_test = self._compute_test_scores(y_pred_proba, include_last_label)
            n_strictly_greater = np.sum(
                np.greater(
                    s_test - conformity_scores.ravel()[np.newaxis, np.newaxis, :],
                    EPSILON,
                ),
                axis=2,
            )
            prediction_sets = (
                n_strictly_greater[:, :, np.newaxis]
                < self.quantiles_[np.newaxis, np.newaxis, :]
            )

        return cast(NDArray, prediction_sets)
