from __future__ import annotations

from typing import Optional, Tuple, Union, cast

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import RandomForestRegressor
from sklearn.utils import check_random_state


class _ResidualQuantileForest:
    """
    Quantile regression forest of the next residual given the previous
    ``window_size`` residuals, as used by SPCI (Xu & Xie, 2023).

    The conditional distribution of a query is the empirical distribution of
    the training targets, each weighted by how often it shares a leaf with the
    query (Meinshausen, 2006).

    Parameters
    ----------
    window_size: int
        Number of past residuals used as input.

    n_estimators: int
        Number of trees of the forest.

    min_samples_leaf: int
        Minimum number of samples per leaf.

    random_state: Optional[Union[int, np.random.RandomState]]
        Controls the randomness of the forest.

    n_jobs: Optional[int]
        Number of jobs to fit the forest, as in scikit-learn.
    """

    def __init__(
        self,
        window_size: int,
        n_estimators: int,
        min_samples_leaf: int,
        random_state: Optional[Union[int, np.random.RandomState]] = None,
        n_jobs: Optional[int] = None,
    ) -> None:
        self.window_size = window_size
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, scores: NDArray) -> _ResidualQuantileForest:
        """
        Fit on a chronologically ordered one-dimensional array of residuals.
        """
        w = self.window_size
        if len(scores) <= w + 1:
            raise ValueError(
                "SPCI needs more conformity scores than `window_size + 1`, "
                f"got {len(scores)} scores and window_size={w}."
            )
        X = np.column_stack([scores[w - 1 - k : len(scores) - 1 - k] for k in range(w)])
        self.targets_ = scores[w:]
        self.forest_ = RandomForestRegressor(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            random_state=check_random_state(self.random_state),
            n_jobs=self.n_jobs,
        ).fit(X, self.targets_)
        self.train_leaves_ = self.forest_.apply(X)
        order = np.argsort(self.targets_)
        self.sorted_targets_ = self.targets_[order]
        self.order_ = order
        return self.set_window(scores)

    def set_window(self, scores: NDArray) -> _ResidualQuantileForest:
        """
        Use the last ``window_size`` residuals of ``scores`` as the input whose
        next residual is predicted, without refitting the forest.
        """
        self.last_window_ = scores[-self.window_size :][::-1]
        return self

    def quantiles(self, levels: NDArray) -> NDArray:
        """
        Quantiles of the next residual given the latest ``window_size``
        residuals seen at fit time.
        """
        query_leaves = self.forest_.apply(self.last_window_[np.newaxis, :])[0]
        same_leaf = self.train_leaves_ == query_leaves
        weights = (same_leaf / same_leaf.sum(axis=0)).mean(axis=1)
        cumulated = np.cumsum(weights[self.order_])
        index = np.searchsorted(cumulated, levels - 1e-12, side="left")
        index = np.maximum(index, np.argmax(cumulated > 0))
        return cast(
            NDArray,
            self.sorted_targets_[np.minimum(index, len(self.sorted_targets_) - 1)],
        )


def _spci_bounds(
    forest: _ResidualQuantileForest,
    alpha_np: NDArray,
    n_beta: int = 11,
) -> Tuple[NDArray, NDArray]:
    """
    Lower and upper residual quantiles of the narrowest interval, for each
    ``alpha``, among the ``n_beta`` candidates
    ``[Q(beta), Q(1 - alpha + beta)]`` with ``beta`` in ``[0, alpha]``.

    Returns
    -------
    Tuple[NDArray, NDArray]
        Lower and upper quantiles, each of shape ``(n_alpha,)``.
    """
    lower = np.empty(len(alpha_np))
    upper = np.empty(len(alpha_np))
    for i, alpha in enumerate(alpha_np):
        betas = np.linspace(0, alpha, n_beta)
        low = forest.quantiles(betas)
        up = forest.quantiles(1 - alpha + betas)
        best = int(np.argmin(up - low))
        lower[i], upper[i] = low[best], up[best]
    return lower, upper
