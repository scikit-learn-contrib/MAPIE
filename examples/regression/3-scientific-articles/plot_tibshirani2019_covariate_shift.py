"""
Conformal Prediction Under Covariate Shift, Tibshirani et al. (2019)
====================================================================

`CovariateShiftSplitConformalRegressor` is run on synthetic data, following the
protocol of the covariate shift experiment that Tibshirani et al. (2019) [1] ran
on the airfoil data set.

Under covariate shift, the features of the test samples follow a different
distribution than the features of the conformalization samples, while the
distribution of the target given the features is unchanged. Split conformal
intervals then lose their coverage guarantee. Weighting each conformity score by
the likelihood ratio of the test to the conformalization features distributions
restores it.

As in [1], each trial randomly splits the data set into three parts: 25% to fit a
linear regression, 25% to conformalize and 50% of test samples. A shifted test
set is then sampled with replacement from the test samples, with probabilities
proportional to `exp(x @ beta)`. This exponential tilting makes the likelihood
ratio known up to a constant. We compare the coverage on the shifted test set of:

- `SplitConformalRegressor`, which ignores the shift,
- `CovariateShiftSplitConformalRegressor` with the oracle likelihood ratio,
- `CovariateShiftSplitConformalRegressor` with a likelihood ratio estimated by a
  logistic regression classifier trained to separate the conformalization
  features from the shifted test features.

To avoid any download, the airfoil data set is replaced by synthetic data whose
noise grows with the first feature, which the tilting shifts.

[1] Tibshirani, R. J., Barber, R. F., Candès, E. J., & Ramdas, A.
"Conformal Prediction Under Covariate Shift."
Advances in Neural Information Processing Systems 32 (NeurIPS 2019).
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression

from mapie.regression import (
    CovariateShiftSplitConformalRegressor,
    SplitConformalRegressor,
)

RANDOM_STATE = 1
N_SAMPLES = 1500
N_TRIALS = 200
CONFIDENCE_LEVEL = 0.9
BETA = np.array([-1.0, 0.5])

rng = np.random.default_rng(RANDOM_STATE)
X = rng.normal(size=(N_SAMPLES, 2))
y = X @ np.array([2.0, -1.0]) + rng.normal(scale=0.5 + np.abs(X[:, 0]))


def oracle_likelihood_ratio(X):
    return np.exp(X @ BETA)


def estimate_likelihood_ratio(X_conformalize, X_shift):
    classifier = LogisticRegression().fit(
        np.vstack([X_conformalize, X_shift]),
        np.r_[np.zeros(len(X_conformalize)), np.ones(len(X_shift))],
    )

    def likelihood_ratio(X):
        proba = classifier.predict_proba(X)
        return proba[:, 1] / proba[:, 0]

    return likelihood_ratio


##############################################################################
# For each trial, we split the data set, sample the shifted test set, and
# compute the empirical coverage and the interval widths of each method on it.
# Weighted intervals can be infinite for test samples with a high likelihood
# ratio, which `allow_infinite_bounds=True` permits.

coverages = {"Unweighted": [], "Weighted (oracle)": [], "Weighted (estimated)": []}
widths = {method: [] for method in coverages}

for _ in range(N_TRIALS):
    pre, conformalize, test = np.split(
        rng.permutation(N_SAMPLES), [N_SAMPLES // 4, N_SAMPLES // 2]
    )
    tilt = oracle_likelihood_ratio(X[test])
    shift = rng.choice(test, size=N_SAMPLES // 4, p=tilt / tilt.sum())

    estimator = LinearRegression().fit(X[pre], y[pre])
    regressors = {
        "Unweighted": SplitConformalRegressor(estimator, CONFIDENCE_LEVEL),
        "Weighted (oracle)": CovariateShiftSplitConformalRegressor(
            oracle_likelihood_ratio, estimator, CONFIDENCE_LEVEL
        ),
        "Weighted (estimated)": CovariateShiftSplitConformalRegressor(
            estimate_likelihood_ratio(X[conformalize], X[shift]),
            estimator,
            CONFIDENCE_LEVEL,
        ),
    }
    for method, regressor in regressors.items():
        regressor.conformalize(X[conformalize], y[conformalize])
        _, intervals = regressor.predict_interval(X[shift], allow_infinite_bounds=True)
        low, up = intervals[:, 0, 0], intervals[:, 1, 0]
        coverages[method].append(np.mean((y[shift] >= low) & (y[shift] <= up)))
        widths[method].append(np.median(up - low))

for method in coverages:
    print(
        f"{method}: mean coverage {np.mean(coverages[method]):.3f}, "
        f"median width {np.median(widths[method]):.2f}"
    )

##############################################################################
# Ignoring the shift, the split conformal intervals under-cover the shifted test
# set. Weighting the conformity scores, with the oracle or the estimated
# likelihood ratio, brings the coverage back to the target level, at the cost
# of wider intervals in the regions the shift makes more likely.

fig, ax = plt.subplots(figsize=(7, 4))
bins = np.linspace(0.7, 1.0, 31)
for method, method_coverages in coverages.items():
    ax.hist(method_coverages, bins=bins, alpha=0.5, label=method)
ax.axvline(CONFIDENCE_LEVEL, color="black", linestyle="--", label="Target")
ax.set_xlabel("Empirical coverage on the shifted test set")
ax.set_ylabel("Number of trials")
ax.legend(loc="upper left")
plt.show()
