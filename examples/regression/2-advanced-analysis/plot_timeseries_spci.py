"""
SPCI technique for time series
==============================

This example compares the `"enbpi"` and `"spci"` methods of
`TimeSeriesRegressor` on the Victoria electricity demand dataset used in
`plot_timeseries_enbpi.py`. SPCI (Sequential Predictive Conformal Inference,
[1]) predicts the next residual from the previous ones with a quantile
regression forest, so that it accounts for the serial dependence of the
residuals. Both methods are updated after each new observation, and the
forest of SPCI is refitted once a day (`refit_every=24`).

[1] Xu, C., & Xie, Y. (2023). Sequential predictive conformal inference for
time series. ICML.
"""

import warnings

import numpy as np
import pandas as pd
from matplotlib import pylab as plt
from sklearn.ensemble import RandomForestRegressor

from mapie.metrics.regression import (
    regression_coverage_score,
    regression_mean_width_score,
)
from mapie.regression import TimeSeriesRegressor
from mapie.subsample import BlockBootstrap

warnings.simplefilter("ignore")

url_file = (
    "https://raw.githubusercontent.com/scikit-learn-contrib/MAPIE/"
    + "master/examples/data/demand_temperature.csv"
)
demand_df = pd.read_csv(url_file, parse_dates=True, index_col=0)
demand_df["Weekofyear"] = demand_df.index.isocalendar().week.astype("int64")
demand_df["Weekday"] = demand_df.index.isocalendar().day.astype("int64")
demand_df["Hour"] = demand_df.index.hour
n_lags = 5
for hour in range(1, n_lags):
    demand_df[f"Lag_{hour}"] = demand_df["Demand"].shift(hour)
features = ["Weekofyear", "Weekday", "Hour", "Temperature"] + [
    f"Lag_{hour}" for hour in range(1, n_lags)
]

num_test_steps = 24 * 7
demand_train = demand_df.iloc[:-num_test_steps].dropna(subset=features)
demand_test = demand_df.iloc[-num_test_steps:]
X_train, y_train = demand_train[features], demand_train["Demand"]
X_test, y_test = demand_test[features], demand_test["Demand"]

alpha = 0.05
model = RandomForestRegressor(max_depth=25, n_estimators=31, random_state=59)
cv = BlockBootstrap(n_resamplings=10, n_blocks=10, overlapping=False, random_state=59)
regressors = {
    "EnbPI": TimeSeriesRegressor(
        model, method="enbpi", cv=cv, agg_function="mean", n_jobs=-1
    ),
    "SPCI": TimeSeriesRegressor(
        model,
        method="spci",
        cv=cv,
        agg_function="mean",
        n_jobs=-1,
        random_state=59,
        spci_params={"refit_every": 24},
    ),
}

results = {}
for name, mapie in regressors.items():
    mapie.fit(X_train, y_train)
    y_pis = np.zeros((num_test_steps, 2, 1))
    for step in range(num_test_steps):
        if step > 0:
            mapie.update(X_test.iloc[step - 1 : step], y_test.iloc[step - 1 : step])
        _, y_pis[step : step + 1] = mapie.predict(
            X_test.iloc[step : step + 1], confidence_level=1 - alpha, ensemble=True
        )
    results[name] = {
        "y_pis": y_pis,
        "coverage": regression_coverage_score(y_test, y_pis)[0],
        "width": regression_mean_width_score(y_pis)[0],
    }
    print(
        f"{name}: coverage {results[name]['coverage']:.3f}, "
        f"mean width {results[name]['width']:.3f}"
    )

fig, axs = plt.subplots(nrows=2, ncols=1, figsize=(15, 12), sharex="col")
for ax, (name, result) in zip(axs, results.items()):
    ax.set_ylabel("Hourly demand (GW)", fontsize=20)
    ax.plot(demand_test.Demand, lw=2, label="Test data", c="C1")
    ax.fill_between(
        demand_test.index,
        result["y_pis"][:, 0, 0],
        result["y_pis"][:, 1, 0],
        color="C2",
        alpha=0.2,
        label="Prediction intervals",
    )
    ax.set_title(
        f"{name}\nCoverage: {result['coverage']:.3f}  Width: {result['width']:.3f}",
        fontweight="bold",
        size=20,
    )
    plt.xticks(size=15, rotation=45)
    plt.yticks(size=15)
axs[0].legend(prop={"size": 22})
plt.show()
