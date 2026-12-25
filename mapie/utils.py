import copy
import logging
import warnings
from collections.abc import Iterable as IterableType
from decimal import Decimal
from math import isclose
from numbers import Integral
from typing import Any, Iterable, List, Optional, Tuple, Union, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import ClassifierMixin, RegressorMixin
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    BaseCrossValidator,
    BaseShuffleSplit,
    KFold,
    LeaveOneOut,
    ShuffleSplit,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.utils import _safe_indexing
from sklearn.utils.multiclass import type_of_target
from sklearn.utils.validation import _check_sample_weight, _num_features, column_or_1d


# This function is the only public utility of MAPIE as of v1 release
def train_conformalize_test_split(
    X: NDArray,
    y: NDArray,
    train_size: Union[float, int],
    conformalize_size: Union[float, int],
    test_size: Union[float, int],
    random_state: Optional[int] = None,
    shuffle: bool = True,
) -> Tuple[NDArray, NDArray, NDArray, NDArray, NDArray, NDArray]:
    """Split arrays or matrices into train, conformalization and test subsets.

    Utility similar to sklearn.model_selection.train_test_split
    for splitting data into 3 sets.

    We advise to give the major part of the data points to the train set
    and at least 200 data points to the conformalization set.

    Parameters
    ----------
    X : indexable with same type and length / shape[0] than "y"
        Allowed inputs are lists, numpy arrays, scipy-sparse
        matrices or pandas dataframes.

    y : indexable with same type and length / shape[0] than "X"
        Allowed inputs are lists, numpy arrays, scipy-sparse
        matrices or pandas dataframes.

    train_size : float or int
        If float, should be between 0.0 and 1.0 and represent the
        proportion of the dataset to include in the train split. If
        int, represents the absolute number of train samples.

    conformalize_size : float or int
        If float, should be between 0.0 and 1.0 and represent the proportion
        of the dataset to include in the conformalize split. If int, represents the
        absolute number of conformalize samples.

    test_size : float or int
        If float, should be between 0.0 and 1.0 and represent the proportion
        of the dataset to include in the test split. If int, represents the
        absolute number of test samples.

    random_state : int, RandomState instance or None, default=None
        Controls the shuffling applied to the data before applying the split.
        Pass an int for reproducible output across multiple function calls.

    shuffle : bool, default=True
        Whether or not to shuffle the data before splitting.

    Returns
    -------
    X_train, X_conformalize, X_test, y_train, y_conformalize, y_test :
        6 array-like splits of inputs.
        output types are the same as the input types.

    Examples
    --------
    >>> import numpy as np
    >>> from sklearn.datasets import make_regression
    >>> from mapie.utils import train_conformalize_test_split
    >>> X, y = np.arange(10).reshape((5, 2)), range(5)
    >>> X
    array([[0, 1],
           [2, 3],
           [4, 5],
           [6, 7],
           [8, 9]])
    >>> list(y)
    [0, 1, 2, 3, 4]
    >>> (
    ...     X_train, X_conformalize, X_test,
    ...     y_train, y_conformalize, y_test
    ... ) = train_conformalize_test_split(
    ...     X, y, train_size=0.6, conformalize_size=0.2, test_size=0.2, random_state=1
    ... )
    >>> X_train
    array([[8, 9],
           [0, 1],
           [6, 7]])
    >>> X_conformalize
    array([[2, 3]])
    >>> X_test
    array([[4, 5]])
    >>> y_train
    [4, 0, 3]
    >>> y_conformalize
    [1]
    >>> y_test
    [2]
    """

    _check_train_conf_test_proportions(train_size, conformalize_size, test_size, len(X))

    X_train, X_conformalize_test, y_train, y_conformalize_test = train_test_split(
        X,
        y,
        train_size=train_size,
        random_state=random_state,
        shuffle=shuffle,
    )

    if isinstance(train_size, float):
        test_size_after_split = test_size / (1 - train_size)
    else:
        test_size_after_split = test_size

    X_conformalize, X_test, y_conformalize, y_test = train_test_split(
        X_conformalize_test,
        y_conformalize_test,
        test_size=test_size_after_split,
        random_state=random_state,
        shuffle=shuffle,
    )

    return X_train, X_conformalize, X_test, y_train, y_conformalize, y_test


# Following functions are all private utilities


def _check_train_conf_test_proportions(
    train_size: Union[float, int],
    conformalize_size: Union[float, int],
    test_size: Union[float, int],
    dataset_size: int,
) -> None:
    count_input_proportions = sum([test_size, train_size, conformalize_size])

    if (
        isinstance(train_size, float)
        and isinstance(conformalize_size, float)
        and isinstance(test_size, float)
    ):
        if not isclose(1, count_input_proportions):
            raise ValueError(
                "When using floats, train_size + conformalize_size"
                " + test_size must be equal to 1."
            )

    elif (
        isinstance(train_size, int)
        and isinstance(conformalize_size, int)
        and isinstance(test_size, int)
    ):
        if count_input_proportions != dataset_size:
            raise ValueError(
                "When using integers, train_size + "
                "conformalize_size + test_size must be equal "
                "to the size of the input data."
            )

    else:
        raise TypeError(
            "train_size, conformalize_size and test_size"
            "should be either all int or all float."
        )


# TODO : remove dependance to scikit-learn function _check_null_weight
def _check_null_weight(
    sample_weight: Optional[ArrayLike], X: ArrayLike, y: ArrayLike
) -> Tuple[Optional[NDArray], ArrayLike, ArrayLike]:
    """
    Check sample weights and remove samples with null sample weights.

    Note: The parameters of this function are named X and y to match the
    _check_sample_weight function from sklearn that is used here. However,
    it can sometimes be called with arrays that are not exactly the training
    data, but for which we want to apply the same transformation in order to
    avoid code duplication.

    Parameters
    ----------
    sample_weight: Optional[ArrayLike] of shape (n_samples,)
        Sample weights.
    X: ArrayLike of shape (n_samples, n_features)
        Training samples.
    y: ArrayLike of shape (n_samples,)
        Training labels.

    Returns
    -------
    sample_weight: Optional[NDArray] of shape (n_samples,)
        Non-null sample weights.

    X: ArrayLike of shape (n_samples, n_features)
        Training samples with non-null weights.

    y: ArrayLike of shape (n_samples,)
        Training labels with non-null weights.

    Examples
    --------
    >>> import numpy as np
    >>> from mapie.utils import _check_null_weight
    >>> X = np.array([[0], [1], [2], [3], [4], [5]])
    >>> y = np.array([5, 7, 9, 11, 13, 15])
    >>> sample_weight = np.array([0, 1, 1, 1, 1, 1])
    >>> sample_weight, X, y = _check_null_weight(sample_weight, X, y)
    >>> print(sample_weight)
    [1. 1. 1. 1. 1.]
    >>> print(X)
    [[1]
     [2]
     [3]
     [4]
     [5]]
    >>> print(y)
    [ 7  9 11 13 15]
    """
    if sample_weight is not None:
        sample_weight = _check_sample_weight(sample_weight, X)
        non_null_weight = sample_weight != 0
        X = _safe_indexing(X, non_null_weight)
        y = _safe_indexing(y, non_null_weight)
        sample_weight = _safe_indexing(sample_weight, non_null_weight)
        sample_weight = cast(NDArray, sample_weight)
    return sample_weight, X, y


# TODO back-end: this will be useless in v1 because we'll not distinguish
# sample_weight from other fit_params
def _fit_estimator(
    estimator: Union[RegressorMixin, ClassifierMixin, Pipeline],
    X: ArrayLike,
    y: ArrayLike,
    sample_weight: Optional[ArrayLike] = None,
    **fit_params,
) -> Union[RegressorMixin, ClassifierMixin, Pipeline]:
    """
    Fit an estimator on training data and optionally pass ``sample_weight``.

    When the estimator is a sklearn ``Pipeline``, the weight is routed to the
    final step using sklearn's ``stepname__sample_weight`` convention.

    Parameters
    ----------
    estimator: Union[RegressorMixin, ClassifierMixin, Pipeline]
        Estimator to train. May be a single estimator or a sklearn
        ``Pipeline``.

    X: ArrayLike of shape (n_samples, n_features)
        Input data.

    y: ArrayLike of shape (n_samples,)
        Input labels.

    sample_weight : Optional[ArrayLike] of shape (n_samples,)
        Sample weights. If None, then samples are equally weighted.
        By default None.

    **fit_params : dict
            Additional fit parameters.

    Returns
    -------
    Union[RegressorMixin, ClassifierMixin, Pipeline]
        Fitted estimator.

    Examples
    --------
    >>> import numpy as np
    >>> from sklearn.linear_model import LinearRegression
    >>> from mapie.utils import check_sklearn_user_model_is_fitted
    >>> X = np.array([[0], [1], [2], [3], [4], [5]])
    >>> y = np.array([5, 7, 9, 11, 13, 15])
    >>> estimator = LinearRegression()
    >>> estimator = _fit_estimator(estimator, X, y)
    >>> check_sklearn_user_model_is_fitted(estimator)
    True
    """
    if sample_weight is not None:
        if isinstance(estimator, Pipeline):
            final_step_name = estimator.steps[-1][0]
            sw_key = f"{final_step_name}__sample_weight"
        else:
            sw_key = "sample_weight"
        fit_params[sw_key] = sample_weight
    estimator.fit(X, y, **fit_params)
    return estimator


def _draw_seed(
    random_state: Union[int, np.random.RandomState],
) -> int:
    """
    Return an integer seed: `random_state` itself, or a draw from it if it is a
    `RandomState`.
    """
    if isinstance(random_state, np.random.RandomState):
        return random_state.randint(np.iinfo(np.int32).max)
    return random_state


def _check_cv(
    cv: Optional[Union[int, str, BaseCrossValidator, BaseShuffleSplit]] = None,
    test_size: Optional[Union[int, float]] = None,
    random_state: Optional[Union[int, np.random.RandomState]] = None,
) -> Union[str, BaseCrossValidator, BaseShuffleSplit]:
    """
    Check if cross-validator is
    `None`, `int`, `"prefit"`, `"split"`, `BaseCrossValidator` or
    `BaseShuffleSplit`.
    Return a `LeaveOneOut` instance if integer equal to -1.
    Return a `KFold` instance if integer superior or equal to 2.
    Return a `KFold` instance if `None`.
    Else raise error.

    Parameters
    ----------
    cv: Optional[Union[int, str, BaseCrossValidator, BaseShuffleSplit]]
        Cross-validator to check, by default `None`.

    test_size: Optional[Union[int, float]]
        If float, should be between 0.0 and 1.0 and represent the proportion
        of the dataset to include in the test split. If int, represents the
        absolute number of test samples. If None, it will be set to 0.1.

        If cv is not `"split"`, `test_size` is ignored.

        By default `None`.

    random_state: Optional[Union[int, np.random.RandomState]], optional
        Pseudo random number generator state used for random uniform sampling
        for evaluation quantiles and prediction sets.
        Pass an int for reproducible output across multiple function calls.
        By default ``None`.

    Returns
    -------
    Union[str, BaseCrossValidator, BaseShuffleSplit]
        The cast `cv` parameter.

    Raises
    ------
    ValueError
        If the cross-validator is not valid.
    """
    if random_state is None:
        random_seeds = cast(list, np.random.get_state())[1]
        random_state = np.random.choice(random_seeds)
    if cv is None:
        return KFold(n_splits=5, shuffle=True, random_state=_draw_seed(random_state))
    elif isinstance(cv, int):
        if cv == -1:
            return LeaveOneOut()
        elif cv >= 2:
            return KFold(
                n_splits=cv, shuffle=True, random_state=_draw_seed(random_state)
            )
        else:
            raise ValueError(
                "Invalid cv argument. "
                "Allowed integer values are -1 or int >= 2, "
                "or a suitable BaseCrossValidator object"
            )
    elif isinstance(cv, (BaseCrossValidator, BaseShuffleSplit)):
        # `cv.split` is called at fit and again at conformalization time, so a
        # splitter without an integer seed would give different splits each time.
        if getattr(cv, "shuffle", True) and not isinstance(
            getattr(cv, "random_state", 0), Integral
        ):
            cv = copy.deepcopy(cv)
            if isinstance(cv.random_state, np.random.RandomState):  # type: ignore
                random_state = cv.random_state  # type: ignore
            cv.random_state = _draw_seed(random_state)  # type: ignore
        return cv
    elif cv == "prefit":
        return cv
    elif cv == "split":
        return ShuffleSplit(
            n_splits=1, test_size=test_size, random_state=_draw_seed(random_state)
        )
    else:
        raise ValueError(
            "Invalid cv argument. "
            "Allowed values are -1, int >= 2, "
            "or a suitable BaseCrossValidator object"
        )


def _check_no_agg_cv(
    X: ArrayLike,
    cv: Union[int, str, BaseCrossValidator, BaseShuffleSplit],
    no_agg_cv_array: list,
    y: Optional[ArrayLike] = None,
    groups: Optional[ArrayLike] = None,
) -> bool:
    """
    Check if cross-validator is `"prefit"`, `"split"` or any split
    equivalent `BaseCrossValidator` or `BaseShuffleSplit`.

    Parameters
    ----------
    X: ArrayLike of shape (n_samples, n_features)
        Training data.

    cv: Union[int, str, BaseCrossValidator, BaseShuffleSplit]
        Cross-validator to check.

    no_agg_cv_array: list
        List of all non-aggregated cv methods.

    y: Optional[ArrayLike] of shape (n_samples,)
        Input labels.

        By default `None`.

    groups: Optional[ArrayLike] of shape (n_samples,)
        Group labels for the samples used while splitting the dataset into
        train/test set.

        By default `None`.

    Returns
    -------
    bool
        True if `cv` is a split equivalent / non-aggregated cv method.
    """
    if isinstance(cv, str):
        return cv in no_agg_cv_array
    elif isinstance(cv, int):
        return cv == 1
    elif hasattr(cv, "get_n_splits"):
        return bool(cv.get_n_splits(X, y, groups) == 1)
    else:
        raise ValueError(
            "Invalid cv argument. "
            "Allowed values must have the `get_n_splits` method "
            "with zero or one parameter (X)."
        )


def _check_alpha(
    alpha: Optional[Union[float, Iterable[float]]] = None,
) -> Optional[ArrayLike]:
    """
    Check alpha (or confidence_level) and prepare it as a ArrayLike.

    Parameters
    ----------
    alpha: Union[float, Iterable[float]]
        Can be a float, a list of floats, or a ArrayLike of floats.
        Between 0 and 1, represent the uncertainty of the confidence interval.
        Lower alpha produce larger (more conservative) prediction intervals.
        alpha is the complement of the target coverage level.
        Only used at prediction time. By default 0.1.

    Returns
    -------
    ArrayLike
        Prepared alpha.

    Raises
    ------
    ValueError
        If alpha is not a float or an Iterable of floats between 0 and 1.

    Examples
    --------
    >>> from mapie.utils import _check_alpha
    >>> _check_alpha([0.5, 0.75, 0.9])
    array([0.5 , 0.75, 0.9 ])
    """
    if alpha is None:
        return alpha
    if isinstance(alpha, float):
        alpha_np = np.array([alpha])
    elif isinstance(alpha, Iterable):
        alpha_np = np.array(alpha)
    else:
        raise ValueError(
            "Invalid confidence_level or alpha. Allowed values are float or Iterable."
        )
    if len(alpha_np.shape) != 1:
        raise ValueError(
            "Invalid confidence_level or alpha. "
            "Please provide a one-dimensional list of values."
        )
    if alpha_np.dtype.type not in [np.float64, np.float32]:
        raise ValueError(
            "Invalid confidence_level or alpha. Allowed values are Iterable of floats."
        )
    if np.any(np.logical_or(alpha_np < 0, alpha_np > 1)):
        raise ValueError(
            "Invalid confidence_level or alpha. Allowed values are between 0 and 1."
        )
    return alpha_np


def _check_n_features_in(
    X: ArrayLike,
    cv: Optional[Union[float, str, BaseCrossValidator]] = None,
    estimator: Optional[Union[RegressorMixin, ClassifierMixin]] = None,
) -> int:
    """
    Check the expected number of training features.
    In general it is simply the number of columns in the data.
    If `cv=="prefit"` however,
    it can be deduced from the estimator's `n_features_in_` attribute.
    These two values absolutely must coincide.

    Parameters
    ----------
    cv: Optional[Union[float, str]]
        The cross-validation strategy for computing scores,
        by default `None`.

    X: ArrayLike of shape (n_samples, n_features)
        Data passed into the `fit` method.

    estimator: RegressorMixin
        Backend estimator of MAPIE.

    Returns
    -------
    int
        Expected number of training features.

    Raises
    ------
    ValueError
        If there is an inconsistency between the shape of the dataset
        and the one expected by the estimator.

    Examples
    --------
    >>> import numpy as np
    >>> from mapie.utils import _check_n_features_in
    >>> X = np.array([[1,2,3,4,5], [6,7,8,9,10], [11,12,13,14,15]])
    >>> print(_check_n_features_in(X))
    5
    """
    if hasattr(X, "shape"):
        shape = np.shape(X)
        if len(shape) <= 1:
            n_features_in = 1
        else:
            n_features_in = shape[1]
    else:
        n_features_in = _num_features(X)
    if cv == "prefit" and hasattr(estimator, "n_features_in_"):
        if cast(Any, estimator).n_features_in_ != n_features_in:
            raise ValueError(
                "Invalid mismatch between ", "X.shape and estimator.n_features_in_."
            )
    return n_features_in


def _check_alpha_and_n_samples(
    alphas: Union[Iterable[float], float],
    n: int,
) -> None:
    """
    Check if the quantile can be computed based
    on the number of samples and the alpha value.

    Parameters
    ----------
    alphas: Iterable[float]
        Iterable of floats.

    n: int
        number of samples.

    Raises
    ------
    ValueError
        If the number of samples of the score is too low,
        1/alpha (or 1/(1 - alpha)) must be lower than the number of samples.

    Number of samples of the score is too low,
    1/confidence_level and 1/(1 - confidence_level) must be
    lower than the number of samples.
    """
    if isinstance(alphas, float):
        alphas_: Iterable[float] = [alphas]
    else:
        alphas_ = alphas
    for alpha in alphas_:
        if n < np.max([1 / alpha, 1 / (1 - alpha)]):
            raise ValueError(
                "Number of samples of the score is too low,\n"
                "1/confidence_level and 1/(1 - confidence_level) must be\n"
                "lower than the number of samples."
            )


def _check_n_jobs(n_jobs: Optional[int] = None) -> None:
    """
    Check parameter `n_jobs`.

    Raises
    ------
    ValueError
        If parameter is not valid.

    Examples
    --------
    >>> from mapie.utils import _check_n_jobs
    >>> try:
    ...     _check_n_jobs(0)
    ... except Exception as exception:
    ...     print(exception)
    ...
    Invalid n_jobs argument. Must be different than 0.
    """
    if not isinstance(n_jobs, (int, type(None))):
        raise ValueError("Invalid n_jobs argument. Must be an integer.")

    if n_jobs == 0:
        raise ValueError("Invalid n_jobs argument. Must be different than 0.")


def _check_verbose(verbose: int) -> None:
    """
    Check parameter `verbose`.

    Raises
    ------
    ValueError
        If parameter is not valid.

    Examples
    --------
    >>> from mapie.utils import _check_verbose
    >>> try:
    ...     _check_verbose(-1)
    ... except Exception as exception:
    ...     print(exception)
    ...
    Invalid verbose argument. Must be non-negative.
    """
    if not isinstance(verbose, int):
        raise ValueError("Invalid verbose argument. Must be an integer.")

    if verbose < 0:
        raise ValueError("Invalid verbose argument. Must be non-negative.")


def _check_nan_in_aposteriori_prediction(X: ArrayLike) -> None:
    """
    Check that all the points are used at least once, otherwise this means
    you have set the number of subsamples too low.

    Parameters
    ----------
    X: Array of shape (size of training set, number of estimators) whose rows
    are the predictions by each estimator of each training sample.

    Raises
    ------
    Warning
        If the aggregated predictions of any training sample would be nan.
    Examples
    --------
    >>> import warnings
    >>> warnings.filterwarnings("error")
    >>> import numpy as np
    >>> from mapie.utils import _check_nan_in_aposteriori_prediction
    >>> X = np.array([[1, 2, 3],[np.nan, np.nan, np.nan],[3, 4, 5]])
    >>> try:
    ...     _check_nan_in_aposteriori_prediction(X)
    ... except Exception as exception:
    ...     print(exception)
    ...
    WARNING: at least one point of training set belongs to every resamplings.
    Increase the number of resamplings
    """
    X_np = np.asarray(X)
    # Check whether each sample has only NaN values across all non-sample
    # dimensions: the estimators one for 2D arrays, the estimators and the
    # confidence levels ones for 3D arrays.
    non_sample_axes = tuple(range(1, X_np.ndim))

    if np.any(np.all(np.isnan(X_np), axis=non_sample_axes)):
        warnings.warn(
            "WARNING: at least one point of training set "
            + "belongs to every resamplings.\n"
            "Increase the number of resamplings"
        )


def _check_lower_upper_bounds(
    y_pred_low: NDArray, y_pred_up: NDArray, y_preds: NDArray
) -> None:
    y_pred_low = column_or_1d(y_pred_low)
    y_pred_up = column_or_1d(y_pred_up)
    y_preds = column_or_1d(y_preds)

    any_inversion = np.any(
        (y_pred_low > y_pred_up) | (y_preds < y_pred_low) | (y_preds > y_pred_up)
    )

    if any_inversion:
        initial_logger_level = logging.root.level
        logging.basicConfig(level=logging.INFO)
        logging.info("The predictions are ill-sorted.")
        logging.basicConfig(level=initial_logger_level)


def _check_estimator_fit_predict(
    estimator: Union[RegressorMixin, ClassifierMixin],
) -> None:
    """
    Check that the estimator has a fit and precict method.

    Parameters
    ----------
    estimator: Union[RegressorMixin, ClassifierMixin]
        Estimator to train.

    Raises
    ------
    ValueError
        If the estimator does not have a fit or predict attribute.
    """
    if not (hasattr(estimator, "fit") and hasattr(estimator, "predict")):
        raise ValueError(
            "Invalid estimator. "
            "Please provide a regressor with fit and predict methods."
        )


def _check_alpha_and_last_axis(vector: NDArray, alpha_np: NDArray):
    """Check when the dimension of vector is 3 that its last axis
    size is the same than the number of alphas.

    Parameters
    ----------
    vector: NDArray of shape (n_samples, 1, n_alphas)
        Vector on which compute the quantile.
    alpha_np: NDArray of shape (n_alphas, )
        Confidence levels.


    Raises
    ------
    ValueError
        Error is the last axis dimension is different from the
        number of alphas.
    """
    if len(alpha_np) != vector.shape[2]:
        raise ValueError(
            "In case of the vector has 3 dimensions, the dimension of its"
            + "last axis must be equal to the number of confidence levels"
        )
    else:
        return vector, alpha_np


def _compute_regression_quantile(
    conformity_scores: NDArray,
    alpha_np: NDArray,
    axis: int = 0,
    reverse: bool = False,
    unbounded: bool = False,
) -> NDArray:
    """Compute the alpha quantile of conformity scores for regression
    with finite-sample correction.

    Uses a ``ceil()``-based correction formula to ensure finite-sample
    coverage: quantile level ``ceil(alpha_ref * (n + 1)) / n`` with
    numpy ``method="lower"``. Operates on signed conformity scores to
    support directional quantiles via the ``reverse`` parameter.

    Parameters
    ----------
    conformity_scores: NDArray of shape (n_samples,) or
        (n_samples, n_estimators)
        Values from which the quantile is computed.

    alpha_np: NDArray of shape (n_alpha,)
        NDArray of floats between ``0`` and ``1``, represents the
        uncertainty of the confidence set.

    axis: int
        The axis from which to compute the quantile.

        By default ``0``.

    reverse: bool
        Boolean specifying whether we take the upper or lower
        quantile. If False, the alpha quantile; otherwise the
        (1-alpha) quantile.

        By default ``False``.

    unbounded: bool
        Boolean specifying whether infinite prediction sets
        could be produced (when alpha_np is greater than or
        equal to 1.).

        By default ``False``.

    Returns
    -------
    NDArray of shape (1, n_alpha) or (n_samples, n_alpha)
        The quantiles of the conformity scores.

    Raises
    ------
    ValueError
        If all conformity scores are NaN along the reduction axis.
    """
    n_ref = conformity_scores.shape[1 - axis] if conformity_scores.ndim > 1 else 1
    n_calib: int = np.min(np.sum(~np.isnan(conformity_scores), axis=axis))
    if n_calib == 0:
        raise ValueError(
            "All conformity scores are NaN along the reduction axis. "
            "Cannot compute quantile correction."
        )
    signed = 1 - 2 * reverse

    # Adapt alpha w.r.t upper/lower : alpha vs. 1-alpha
    alpha_ref = (1 - 2 * alpha_np) * reverse + alpha_np

    # Adjust alpha w.r.t quantile correction
    alpha_cor = np.ceil(alpha_ref * (n_calib + 1)) / n_calib

    # The conformal quantile at a level does not exist when the corrected
    # level exceeds 1.0 (i.e. ceil(alpha_ref * (n + 1)) > n)
    quantile: NDArray = np.empty((n_ref, len(alpha_np)))
    for j, (_alpha, _alpha_cor) in enumerate(zip(alpha_ref, alpha_cor)):
        if _alpha_cor > 1.0:
            if unbounded:
                quantile[:, j] = signed * np.inf
            else:
                # TODO: use external function to compute number of needed samples
                need = int(np.ceil((_alpha) * (n_calib + 1)))
                raise ValueError(
                    "The number of calibration samples "
                    f"({n_calib}) is too low to reach the requested "
                    f"level. The corrected quantile level "
                    f"({_alpha_cor:.4f}) exceeds 1.0. Increase the "
                    f"calibration set size to at least {need} or set "
                    "unbounded=True."
                )
        else:
            quantile[:, j] = signed * np.nanquantile(
                signed * conformity_scores,
                _alpha_cor,
                axis=axis,
                method="lower",
            )
    return quantile


def _compute_classification_quantile(
    conformity_scores: NDArray, alpha_np: NDArray
) -> NDArray:
    """Compute the desired quantiles of conformity scores for classification.

    Uses the same ``ceil()``-based finite-sample correction as
    ``_compute_regression_quantile``: quantile level
    ``ceil((1 - alpha) * (n + 1)) / n`` with numpy ``method="lower"``, so the
    returned value is the ``ceil((1 - alpha) * (n + 1))``-th smallest
    conformity score, i.e. the split-conformal order statistic.

    Parameters
    ----------
    conformity_scores: NDArray of shape Union[(n_samples, 1),
        (n_samples, 1, n_alphas)]
        Values from which the quantile is computed. If the array has
        3 dimensions, then each 1-alpha quantile will be computed on
        its corresponding matrix selected on the last axis of the matrix.
    alpha_np: NDArray for shape (n_alphas, )
        Risk levels.

    Returns
    -------
    NDArray of shape (n_alphas, )
        Quantiles of the conformity scores.
    """
    n = len(conformity_scores)
    if len(conformity_scores.shape) <= 2:
        quantiles_ = np.stack(
            [
                np.quantile(
                    conformity_scores,
                    np.ceil((n + 1) * (1 - _alpha)) / n,
                    method="lower",
                )
                for _alpha in alpha_np
            ]
        )

    else:
        _check_alpha_and_last_axis(conformity_scores, alpha_np)
        quantiles_ = np.stack(
            [
                _compute_classification_quantile(
                    conformity_scores[:, :, i], np.array([alpha_])
                )
                for i, alpha_ in enumerate(alpha_np)
            ]
        )[:, 0]
    return cast(NDArray, quantiles_)


def _check_estimator_classification(
    X: ArrayLike,
    y: ArrayLike,
    cv: Union[str, BaseCrossValidator],
    estimator: Optional[ClassifierMixin],
) -> ClassifierMixin:
    """
    Check if estimator is `None`,
    and returns a `LogisticRegression` instance if necessary.
    If the `cv` attribute is `"prefit"`,
    check if estimator is indeed already fitted.
    Parameters
    ----------
    X: ArrayLike of shape (n_samples, n_features)
        Training data.
    y: ArrayLike of shape (n_samples,)
        Training labels.
    cv: Union[str, BaseCrossValidator]
        Cross validation parameter.
    estimator: Optional[ClassifierMixin]
        Estimator to check.
    Returns
    -------
    ClassifierMixin
        The estimator itself or a default `LogisticRegression` instance.
    Raises
    ------
    ValueError
        If the estimator is not `None`
        and has no fit, predict, nor predict_proba methods.
    NotFittedError
        If the estimator is not fitted and `cv` attribute is "prefit".
    """
    if estimator is None:
        return LogisticRegression().fit(X, y)

    if isinstance(estimator, Pipeline):
        est = estimator[-1]
    else:
        est = estimator
    if (
        not hasattr(est, "fit")
        and not hasattr(est, "predict")
        and not hasattr(est, "predict_proba")
    ):
        raise ValueError(
            "Invalid estimator. "
            "Please provide a classifier with fit,"
            "predict, and predict_proba methods."
        )
    if cv == "prefit":
        check_sklearn_user_model_is_fitted(est)

    return estimator


def check_proba_normalized(y_pred_proba: NDArray, axis: int = -1) -> NDArray:
    """
    Check if for all the samples the sum of the probabilities is equal to one.

    Parameters
    ----------
    y_pred_proba: NDArray of shape (n_samples, n_classes) or
    (n_samples, n_train_samples, n_classes)
        Softmax output of a model.

    Returns
    -------
    ArrayLike of shape (n_samples, n_classes)
        Softmax output of a model if the scores all sum to one.

    Raises
    ------
    ValueError
        If the sum of the scores is not equal to one.
    """
    np.testing.assert_allclose(
        np.sum(y_pred_proba, axis=axis),
        1,
        err_msg="The sum of the scores is not equal to one.",
        rtol=1e-5,
    )
    return y_pred_proba.astype(np.float64)


def _check_split_strategy(strategy: Optional[str]) -> str:
    """
    Checks that the split strategy provided is valid
    and defults None split strategy to "uniform".
    Parameters
    ----------
    strategy: Optional[str]
        Can be a string or None.

    Returns
    -------
    str
        The spitting strategy that will be adopted, needs to be a string.

    Raises
    ------
    ValueError
        If the strategy is not part of the valid strategies.
    """
    if strategy is None:
        strategy = "uniform"
    if strategy not in ["uniform", "quantile", "array split"]:
        raise ValueError("Please provide a valid splitting strategy.")
    return strategy


def _check_number_bins(num_bins: int) -> int:
    """
    Checks that the bin specified is a number.

    Parameters
    ----------
    num_bins: int
        An integer that determines the number of bins to create
        on an array.

    Raises
    ------
    ValueError
        When num_bins is not an integer is raises an error.

    ValueError
        When num_bins is a negative number is raises an error.
    """
    if isinstance(num_bins, int) is False:
        raise ValueError("Please provide a bin number as an integer.")
    elif num_bins < 1:
        raise ValueError(
            """
            Please provide a bin number greater than
            or equal to  1.
            """
        )
    else:
        return num_bins


def _check_binary_zero_one(y_true: ArrayLike) -> NDArray:
    """
    Checks if the array is binary and changes a non binary array
    to a zero, one array.

    Parameters
    ----------
    y_true: ArrayLike of shape (n_samples,)
        Could be any array, but in this case is the true values
        as binary input.

    Returns
    -------
    NDArray of shape (n_samples,)
        An array of zero, one values.

    Raises
    ------
    ValueError
        If the input array is not binary, then an error is raised.
    """
    y_true = cast(NDArray, column_or_1d(y_true))
    if type_of_target(y_true) == "binary":
        if (np.unique(y_true) != np.array([0, 1])).any() and len(
            np.unique(y_true)
        ) == 2:
            idx_min = np.where(y_true == np.min(y_true))[0]
            y_true[idx_min] = 0
            idx_max = np.where(y_true == np.max(y_true))[0]
            y_true[idx_max] = 1
            return y_true
        else:
            return y_true
    else:
        raise ValueError("Please provide y_true as a binary array.")


def _check_array_shape_classification(y_true: NDArray, y_pred_set: NDArray) -> NDArray:
    """
    Fix shape of y_pred_set (to 3d array of shape (n_obs, n_class, n_alpha)).

    Parameters
    ----------
    y_true: ArrayLike
        True labels.
    y_pred_set: ArrayLike
        Prediction sets given by booleans of labels.

    Returns
    -------
    NDArray
        Fixed y_pred_set.

    Raises
    ------
    ValueError
        If y_true and y_pred_set doesn't have the same number of samples
        and if y_pred_sets is an array of shape greater than 3 or lower than 2.
    """
    if y_true.shape[0] != y_pred_set.shape[0]:
        raise ValueError(
            f"shape mismatch between y_true {y_true.shape} \
                and y_pred_set {y_pred_set.shape}"
        )
    if len(y_pred_set.shape) != 3:
        if len(y_pred_set.shape) != 2:
            raise ValueError(
                "y_pred_set should be a 3D array of shape \
                (n_obs, n_classes, n_confidence_levels)"
            )
        else:
            y_pred_set = np.expand_dims(y_pred_set, axis=2)
    return y_pred_set


def _check_array_shape_regression(y_true: NDArray, y_intervals: NDArray) -> NDArray:
    """
    Fix shape of y_intervals (to 3d array of shape (n_obs, 2, n_alpha)).

    Parameters
    ----------
    y_true: NDArray
        True labels.
    y_intervals: NDArray
        Lower and upper bound of prediction intervals
        with different alpha risks.

    Returns
    -------
    NDArray
        Fixed y_intervals.

    Raises
    ------
    ValueError
        If y_true and y_intervals doesn't have the same number of samples
        and if y_intervals is an array of shape greater than 3 or lower than 2.
    """
    if len(y_intervals.shape) != 3:
        if len(y_intervals.shape) != 2:
            raise ValueError(
                "y_intervals should be a 3D array of shape"
                " (n_obs, 2, n_confidence_levels)"
            )
        else:
            y_intervals = np.expand_dims(y_intervals, axis=2)
    if y_true.shape[0] != y_intervals.shape[0]:
        raise ValueError(
            f"shape mismatch between y_true {y_true.shape} \
                and y_intervals {y_intervals.shape}"
        )
    return y_intervals


def _check_nb_intervals_sizes(widths: NDArray, num_bins: int) -> None:
    """
    Checks that the number of bins is less than the number of different
    interval widths.

    Parameters
    ----------
    widths: NDArray (n_samples, n_alpha)
        Widths of the prediction intervals.
    num_bins: int
        Number of bins.

    Raises
    ------
    ValueError
        If the number of bins is greater than the number of different widths.
    """
    for alpha in range(widths.shape[1]):
        nb_widths = len(np.unique(widths[:, alpha].round(5)))
        if nb_widths <= num_bins:
            raise ValueError(
                "The number of bins should be lower or equal to the number of \
                different interval widths."
            )


def _check_nb_sets_sizes(sizes: NDArray, num_bins: int) -> None:
    """
    Checks that the number of bins is less than the number of different
    set sizes.

    Parameters
    ----------
    sizes: NDArrat of shape (n_samples, n_alpha)
        Sizes of the prediction sets.
    num_bins: int
        Number of bins.

    Raises
    ------
    ValueError
        If the number of bins is greater than the number of different sizes.
    """
    for alpha in range(sizes.shape[1]):
        nb_sizes = len(np.unique(sizes[:, alpha]))
        if nb_sizes <= num_bins:
            raise ValueError(
                "The number of bins should be less than the number of \
                different set sizes."
            )


def _check_array_nan(array: NDArray) -> None:
    """
    Checks if the array have only NaN values. If it has we throw an error.

    Parameters
    ----------
    array: NDArray
        an array with non-numerical or non-categorical values

    Raises
    ------
    ValueError
        If all elements of the array are NaNs
    """
    if np.isnan(array).all() and len(np.unique(array)) > 0:
        raise ValueError("Array contains only NaN values.")


def _check_array_inf(array: NDArray) -> None:
    """
    Checks if the array have inf.
    If a value is infinite, we throw an error.

    Parameters
    ----------
    array: NDArray
        an array with non-numerical or non-categorical values

    Raises
    ------
    ValueError
        If any elements of the array is +inf or -inf.
    """
    if np.isinf(array).any():
        raise ValueError("Array contains infinite values.")


def _check_arrays_length(*arrays: NDArray) -> None:
    """
    Checks if the length of all arrays given in this function are the same

    Parameters
    ----------
    *arrays: NDArray
        Arrays expected to have the same length

    Raises
    ------
    ValueError
        If the length of the arrays are different
    """
    res = [array.shape[0] for array in arrays]
    if len(np.unique(res)) > 1:
        raise ValueError("There are arrays with different length")


def _check_n_samples(
    X: NDArray, n_samples: Optional[Union[float, int]], indices: NDArray
) -> int:
    """
    Check alpha and prepare it as a ArrayLike.

    Parameters
    ----------
    n_samples: Union[float, int]
        Can be a float between 0 and 1 or a int
        Between 0 and 1, represent the part of data in the train sample
        When n_samples is a int, it represents the number of elements
        in the train sample

    Returns
    -------
    int
        n_samples

    Raises
    ------
    ValueError
        If n_samples is not an int in the range [1, inf)
        or a float in the range (0.0, 1.0)
    """
    if n_samples is None:
        n_samples = len(indices)
    elif isinstance(n_samples, float):
        if 0 < n_samples < 1:
            n_samples = int(np.floor(n_samples * X.shape[0]))
            if n_samples == 0:
                raise ValueError(
                    "The value of n_samples is too small. "
                    "You need to increase it so that n_samples*X.shape[0] > 1"
                    "otherwise n_samples should be an int"
                )
        else:
            raise ValueError(
                "Invalid n_samples. Allowed values "
                "are float in the range (0.0, 1.0) or"
                " int in the range [1, inf)"
            )
    elif isinstance(n_samples, int) and n_samples <= 0:
        raise ValueError(
            "Invalid n_samples. Allowed values "
            "are float in the range (0.0, 1.0) or"
            " int in the range [1, inf)"
        )
    return int(n_samples)


def _check_predict_params(
    predict_params_used_in_fit: bool,
    predict_params: dict,
    cv: Optional[Union[int, str, BaseCrossValidator]] = None,
) -> None:
    """
    Check that if predict_params is used in the predict method,
    it is also used in the fit method. Otherwise, raise an error.
    Parameters
    ----------
    predict_params_used_in_fit: bool
        True if one or more predict_params are used in the fit method

    predict_param: dict
        Contains all predict params used in predict method

    Raises
    ------
    ValueError
        If any predict_params are used in the predict method but none
        are used in the fit method.
    """
    if cv != "prefit":
        if len(predict_params) > 0 and predict_params_used_in_fit is False:
            raise ValueError(
                f"Using 'predict_params' '{predict_params}' "
                f"without using one 'predict_params' in the fit method. "
                f"Please ensure a similar configuration of 'predict_params' "
                f"is used in the fit method before calling it in predict."
            )
        if len(predict_params) == 0 and predict_params_used_in_fit is True:
            raise ValueError(
                "Using one 'predict_params' in the fit method "
                "without using one 'predict_params' in the predict method. "
                "Please ensure a similar configuration of 'predict_params' "
                "is used in the predict method as called in the fit."
            )


def check_valid_ltt_params_index(
    predict_params: NDArray,
    valid_index: Union[List[List[Any]], NDArray],
    alpha: Optional[NDArray] = None,
) -> None:
    """
    Check that valid indices returned by the LTT procedure are not empty
    and issue warnings if needed.

    This function is generic and can be used for:
    - BinaryClassificationController (simple list of valid indices)
    - MultiLabelClassificationController (list of lists of valid indices, one per alpha)

    Parameters
    ----------
    predict_params : NDArray
        Array of tested thresholds / parameters.
    valid_index : Union[List[List[Any]], NDArray]
        List of valid indices returned by LTT.
        - For multi-alpha cases, it should be a list of lists.
        - For binary classification, it is a simple list of indices.
    alpha : Optional[NDArray], default=None
        Array of alpha values corresponding to each level in multi-level classification.
        If None, alpha is omitted from the warning message.

    Warnings
    --------
    - If a sub-list in valid_index is empty, a warning is issued.
      If alpha is provided, it is included in the message.
    - For a simple list, if all predict_params are valid, a warning suggests
      choosing more difficult target levels.
    """
    warning_msg = (
        "No predict parameters were found to control the risk at the "
        "given target and confidence levels. Try using a larger calibration set or "
        "a better model or less strict target and confidence levels."
    )
    if len(valid_index) > 0 and isinstance(valid_index[0], list):
        for i, idx_list in enumerate(valid_index):
            if idx_list == []:
                warnings.warn(
                    warning_msg
                    + (
                        f" The corresponding alpha={alpha[i]}"
                        if alpha is not None
                        else ""
                    )
                )
    else:
        if len(valid_index) == 0:
            warnings.warn(warning_msg)
        elif len(valid_index) == len(predict_params):
            warnings.warn(
                "All provided predict_params control the risk at the given "
                "target and confidence levels. "
                "You may want to use more difficult target levels."
            )


def _transform_confidence_level_to_alpha(
    confidence_level: float,
) -> float:
    # Using decimals to avoid weird-looking float approximations
    # when computing alpha = 1 - confidence_level
    # Such approximations arise even with simple confidence levels like 0.9
    confidence_level_decimal = Decimal(str(confidence_level))
    alpha_decimal = Decimal("1") - confidence_level_decimal
    return float(alpha_decimal)


def _transform_confidence_level_to_alpha_list(
    confidence_level: Union[float, Iterable[float]],
) -> List[float]:
    if isinstance(confidence_level, IterableType):
        confidence_levels = confidence_level
    else:
        confidence_levels = [confidence_level]
    return [
        _transform_confidence_level_to_alpha(confidence_level)
        for confidence_level in confidence_levels
    ]


def _check_if_param_in_allowed_values(
    param: str, param_name: str, allowed_values: list
) -> None:
    if param not in allowed_values:
        raise ValueError(
            f"'{param}' option not valid for parameter '{param_name}'"
            f"Available options are: {allowed_values}"
        )


def _check_cv_not_string(cv: Union[int, str, BaseCrossValidator]) -> None:
    if isinstance(cv, str):
        raise ValueError(
            "'cv' string options not available in MAPIE >= v1.0.0"
            "Use SplitConformalClassifier or SplitConformalRegressor"
            'for "split" and "prefit" modes.'
        )


def _check_cv_not_subsample(
    cv: Union[int, str, BaseCrossValidator],
    caller: str = "CrossConformalRegressor",
) -> None:
    """Check that ``cv`` is not a ``Subsample`` instance.

    ``Subsample`` (bootstrap resampling) should not be used with
    cross-conformal regressors.  Users should use the dedicated
    ``JackknifeAfterBootstrapRegressor`` class instead.

    Parameters
    ----------
    cv : Union[int, str, BaseCrossValidator]
        The cross-validator to check.
    caller : str
        Name of the calling class, used in the error message.
        By default ``"CrossConformalRegressor"``.

    Raises
    ------
    ValueError
        If ``cv`` is a ``Subsample`` instance.
    """
    from mapie.subsample import Subsample

    if isinstance(cv, Subsample):
        raise ValueError(
            f"'cv' must not be a Subsample instance in "
            f"{caller}. "
            f"Use JackknifeAfterBootstrapRegressor instead for "
            f"bootstrap-based conformal prediction."
        )


def _cast_point_predictions_to_ndarray(
    point_predictions: Union[NDArray, Tuple[NDArray, NDArray]],
) -> NDArray:
    if isinstance(point_predictions, tuple):
        raise TypeError(
            "Developer error: use this function to cast point predictions only, "
            "not points + intervals."
        )
    return cast(NDArray, point_predictions)


def _cast_predictions_to_ndarray_tuple(
    predictions: Union[NDArray, Tuple[NDArray, NDArray]],
) -> Tuple[NDArray, NDArray]:
    if not isinstance(predictions, tuple):
        raise TypeError(
            "Developer error: use this function to cast predictions containing points "
            "and intervals, not points only."
        )
    return cast(Tuple[NDArray, NDArray], predictions)


def _prepare_params(params: Union[dict, None]) -> dict:
    return copy.deepcopy(params) if params else {}


def _check_deprecated_sample_weight_kwarg(kwargs: dict) -> None:
    """Raise ``TypeError`` if ``sample_weight`` appears in *kwargs*.

    Since the ``sample_weight`` routing refactor,
    ``sample_weight`` must be passed inside ``fit_params``,
    e.g. ``fit_params={"sample_weight": ...}``.
    This helper catches the old calling convention early and
    gives the caller a clear migration message.
    """
    if "sample_weight" in kwargs:
        raise TypeError(
            "'sample_weight' must be passed inside 'fit_params', "
            "e.g., fit_params={'sample_weight': ...}. "
            "Passing it as a top-level keyword argument is not supported."
        )


class _Unset:
    """Sentinel type marking a deprecated argument that was not supplied."""


_UNSET = _Unset()


def _resolve_renamed_parameter(
    new_name: str,
    new_value: Any,
    old_name: str,
    old_value: Any,
) -> Any:
    """Resolve a renamed keyword argument, warning if the old name is used.

    If the deprecated ``old_name`` argument was supplied (i.e. ``old_value``
    is not the `_UNSET` sentinel), emit a ``FutureWarning`` and return
    that value. Otherwise return ``new_value`` unchanged.

    Parameters
    ----------
    new_name : str
        Name of the current (non-deprecated) parameter.

    new_value : Any
        Value passed (or defaulted) for the current parameter.

    old_name : str
        Name of the deprecated parameter.

    old_value : Any
        Value passed for the deprecated parameter, or `_UNSET` if it
        was not supplied.

    Returns
    -------
    Any
        The value to use for the parameter.
    """
    if isinstance(old_value, _Unset):
        return new_value
    warnings.warn(
        f"`{old_name}` is deprecated and will be removed in a future release. "
        f"Use `{new_name}` instead.",
        FutureWarning,
        stacklevel=3,
    )
    return old_value


def _raise_error_if_previous_method_not_called(
    current_method_name: str,
    previous_method_name: str,
    was_previous_method_called: bool,
) -> None:
    if not was_previous_method_called:
        raise ValueError(
            f"Incorrect method order: call {previous_method_name} "
            f"before calling {current_method_name}."
        )


def _raise_error_if_method_already_called(
    method_name: str,
    was_method_called: bool,
) -> None:
    if was_method_called:
        raise ValueError(
            f"{method_name} method already called. "
            f"MAPIE does not currently support calling {method_name} several times."
        )


def _raise_error_if_fit_called_in_prefit_mode(
    is_mode_prefit: bool,
) -> None:
    if is_mode_prefit:
        raise ValueError(
            "The fit method must be skipped when the prefit parameter is set to True. "
            "Use the conformalize method directly after instanciation."
        )


class NotFittedError(ValueError):
    pass


def check_is_fitted(obj):
    """Check that .is_fitted property is True"""
    if not getattr(obj, "is_fitted", False):
        raise NotFittedError(f"{obj.__class__.__name__} is not fitted yet. ")


FIT_INDICATORS = [
    "n_features_in_",
    "classes_",
    "coef_",
    "feature_names_in_",
    "tree_",
    "estimators_",
    "fitted_",
    "is_fitted",
]


def check_sklearn_user_model_is_fitted(estimator):
    """
    Check whether a user-provided estimator is fitted.

    Logic:
    1. Raise AttributeError for classifiers missing 'classes_'.
    2. Raise warning if no typical fit-related attributes are present.
    3. If `n_features_in_` exists, try a minimal predict-probe.
    """
    if isinstance(estimator, ClassifierMixin) and not hasattr(estimator, "classes_"):
        raise AttributeError(
            "Invalid classifier. "
            "Fitted classifier does not contain "
            "'classes_' attribute."
        )

    present_attrs = [attr for attr in FIT_INDICATORS if hasattr(estimator, attr)]

    if not present_attrs:
        warnings.warn(
            "Estimator does not appear fitted. "
            f"At least one of the expected attributes is missing in : {FIT_INDICATORS}.",
            UserWarning,
        )

    if hasattr(estimator, "n_features_in_"):
        try:
            if "Pipeline" in str(type(estimator)):
                estimator = list(estimator.named_steps.values())[-1]
            estimator.predict(np.zeros((1, estimator.n_features_in_)))
            return True
        except Exception as err:
            raise UserWarning(
                "Estimator does not appear fitted. "
                "It has `n_features_in_` but failed a minimal prediction test "
                f"(shape={(1, estimator.n_features_in_)}). Error: {err}",
                UserWarning,
            )
    return True
