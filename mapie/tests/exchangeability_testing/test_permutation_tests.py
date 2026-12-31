from __future__ import annotations

from functools import partial
from typing import Any, cast

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from mapie.classification import CrossConformalClassifier
from mapie.exchangeability_testing.permutations import (
    MapieEstimator,
    MaxSplitMeanDifferenceTestStatistic,
    PermutationTest,
    PValuePermutationTest,
    SequentialMonteCarloTest,
    TestStatistic,
)
from mapie.regression import (
    CrossConformalRegressor,
    JackknifeAfterBootstrapRegressor,
    SplitConformalRegressor,
)

pytestmark = [
    pytest.mark.filterwarnings(
        "ignore:The provided MAPIE estimator is not fitted:UserWarning"
    ),
    pytest.mark.filterwarnings(
        "ignore:Exchangeability test rejected the null hypothesis:UserWarning"
    ),
]


class DummyMapieClassifier:
    def __init__(self):
        self.conformity_scores_ = np.array([99.0])


class DummyClassificationEstimator:
    def __init__(self, prefit=True):
        self._mapie_classifier = DummyMapieClassifier()
        self._is_fitted = prefit

    def fit(self, X, y):
        self._is_fitted = True
        return self

    def conformalize(self, X, y):
        self._mapie_classifier.conformity_scores_ = np.arange(len(y), dtype=float)
        return self

    @property
    def conformity_scores(self):
        return self._mapie_classifier.conformity_scores_


class DummyUnknownEstimator:
    def __init__(self):
        self._is_fitted = True

    def fit(self, X, y):
        return self

    def conformalize(self, X, y):
        return self


class ConstantStatistic(MaxSplitMeanDifferenceTestStatistic):
    def compute(self, *args: Any, **kwargs: Any) -> float:
        return 1.0


@pytest.fixture
def split_conformal_regressor():
    return SplitConformalRegressor(
        estimator=LinearRegression(),
        prefit=False,
    )


@pytest.fixture
def fitted_split_conformal_regressor(split_conformal_regressor):
    X = np.arange(30, dtype=float).reshape(-1, 1)
    y = 2 * X.ravel() + 1.0
    split_conformal_regressor.fit(X[:10], y[:10])
    return split_conformal_regressor


@pytest.fixture
def conformalized_split_conformal_regressor(fitted_split_conformal_regressor):
    X = np.arange(30, dtype=float).reshape(-1, 1)
    y = 2 * X.ravel() + 1.0
    fitted_split_conformal_regressor.conformalize(X[10:20], y[10:20])
    return fitted_split_conformal_regressor


class TestMaxSplitMeanDifferenceTestStatistic:
    def test_compute(self) -> None:
        statistic = MaxSplitMeanDifferenceTestStatistic()
        scores = np.array([1.0, 3.0, 2.0, 2.0])
        assert statistic.compute(scores) == pytest.approx(2 / np.sqrt(3))

    def test_call_is_alias_of_compute(self) -> None:
        statistic = MaxSplitMeanDifferenceTestStatistic()
        scores = np.array([0.0, 0.0, 1.0, 1.0])
        assert statistic(scores) == statistic.compute(scores)

    def test_abstract_base_methods_raise(self) -> None:
        test_statistic = cast(TestStatistic, object())
        permutation_test = cast(PermutationTest, object())

        with pytest.raises(NotImplementedError):
            TestStatistic.compute(test_statistic)
        with pytest.raises(NotImplementedError):
            PermutationTest.run(permutation_test, np.array([[0.0]]), np.array([0.0]))


@pytest.fixture
def toy_exchangeability_data():
    X = np.arange(20, dtype=float).reshape(-1, 1)
    y = np.concatenate((np.zeros(10), np.ones(10)))
    return X, y


class TestPValuePermutationTest:
    def test_is_exchangeable_is_none_before_running_test(self) -> None:
        test = PValuePermutationTest()
        assert test.is_exchangeable is None

    def test_split_conformal_regressor_conformalize_raises_if_already_conformalized(
        self,
        conformalized_split_conformal_regressor,
    ) -> None:
        estimator = conformalized_split_conformal_regressor

        with pytest.raises(ValueError, match="already called"):
            estimator.conformalize(np.array([[0.0]]), np.array([0.0]))

    def test_init_rejects_invalid_test_level(self) -> None:
        with pytest.raises(ValueError, match="test_level must be in"):
            PValuePermutationTest(test_level=1.0)
        with pytest.raises(ValueError, match="test_level must be in"):
            PValuePermutationTest(test_level=0.0)

    @pytest.mark.parametrize("num_permutations", [0, -1])
    def test_init_rejects_invalid_num_permutations(self, num_permutations) -> None:
        with pytest.raises(ValueError, match="num_permutations must be"):
            PValuePermutationTest(num_permutations=num_permutations)

    def test_init_copies_provided_estimator(
        self,
        conformalized_split_conformal_regressor,
    ) -> None:
        estimator = conformalized_split_conformal_regressor
        estimator._predict_params = {"stale": True}
        estimator.conformity_scores_ = np.array([42.0])
        estimator.quantiles_ = np.array([0.5])
        estimator._mapie_regressor.quantiles_ = np.array([0.9])

        test = PValuePermutationTest(
            random_state=123,
            num_permutations=10,
            mapie_estimator=cast(MapieEstimator, estimator),
        )
        estimator_copy = cast(SplitConformalRegressor, test.mapie_estimator)

        assert test.mapie_estimator is not estimator
        assert estimator_copy._is_conformalized is False
        assert estimator_copy._predict_params == {}
        assert not hasattr(estimator_copy, "conformity_scores_")
        assert not hasattr(estimator_copy, "quantiles_")
        assert not hasattr(estimator_copy._mapie_regressor, "conformity_scores_")
        assert not hasattr(estimator_copy._mapie_regressor, "quantiles_")
        assert estimator._is_conformalized is True
        assert estimator._predict_params == {"stale": True}
        assert hasattr(estimator, "conformity_scores_")
        assert hasattr(estimator._mapie_regressor, "conformity_scores_")

    def test_init_copies_classifier_estimator_without_optional_attrs(self) -> None:
        estimator = DummyClassificationEstimator()

        test = PValuePermutationTest(
            random_state=123,
            num_permutations=10,
            mapie_estimator=cast(Any, estimator),
        )
        estimator_copy = cast(DummyClassificationEstimator, test.mapie_estimator)

        assert estimator_copy is not estimator
        assert not hasattr(estimator_copy, "_is_conformalized")
        assert not hasattr(estimator_copy, "_predict_params")
        assert not hasattr(estimator_copy, "conformity_scores_")
        assert not hasattr(estimator_copy, "quantiles_")
        assert not hasattr(estimator_copy._mapie_classifier, "conformity_scores_")
        assert not hasattr(estimator_copy._mapie_classifier, "quantiles_")

    def test_compute_scores_uses_predict_if_y_pred_is_none(
        self,
        fitted_split_conformal_regressor,
    ) -> None:
        X = np.arange(8, dtype=float).reshape(-1, 1)
        y = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
        test = PValuePermutationTest(
            random_state=123,
            num_permutations=10,
            mapie_estimator=cast(
                MapieEstimator,
                fitted_split_conformal_regressor,
            ),
        )

        scores = test._compute_non_conformity_scores(X, y)
        estimator = cast(SplitConformalRegressor, test.mapie_estimator)

        np.testing.assert_allclose(
            scores, estimator._mapie_regressor.conformity_scores_
        )

    def test_run_fits_provided_unfitted_estimator(
        self, toy_exchangeability_data, split_conformal_regressor
    ) -> None:
        X, y = toy_exchangeability_data
        estimator = split_conformal_regressor
        test = PValuePermutationTest(
            random_state=123,
            num_permutations=10,
            mapie_estimator=cast(MapieEstimator, estimator),
        )

        returned_test = test.run(X, y)
        estimator_copy = cast(SplitConformalRegressor, test.mapie_estimator)

        assert returned_test is test
        assert isinstance(test.is_exchangeable, bool)
        assert estimator_copy._is_fitted is True

    @pytest.mark.parametrize("prefit", [True, False])
    @pytest.mark.parametrize(
        "test_class",
        [PValuePermutationTest, partial(SequentialMonteCarloTest, "binomial")],
    )
    def test_run_twice(self, toy_exchangeability_data, test_class, prefit) -> None:
        """The second run gives the same scores as a new test."""
        X, y = toy_exchangeability_data
        model = LinearRegression().fit(X, y)
        estimator = SplitConformalRegressor(model, prefit=prefit)
        test = test_class(mapie_estimator=estimator, num_permutations=10)

        test.run(X, y)
        scores = test.mapie_estimator.conformity_scores
        test.run(X[::-1], y[::-1])
        test.run(X, y)

        np.testing.assert_array_equal(test.mapie_estimator.conformity_scores, scores)

    @pytest.mark.parametrize(
        "test_class",
        [
            PValuePermutationTest,
            partial(SequentialMonteCarloTest, "binomial"),
            partial(SequentialMonteCarloTest, "aggressive"),
            partial(SequentialMonteCarloTest, "binomial_mixture"),
        ],
    )
    def test_run_twice_with_random_state(self, test_class) -> None:
        """A second run with a fixed random_state gives the same p-values."""
        rng = np.random.RandomState(0)
        X = rng.normal(size=(40, 1))
        y = X.ravel() + rng.normal(size=40) + np.r_[np.zeros(20), np.full(20, 0.5)]
        model = LinearRegression().fit(X, y)
        estimator = SplitConformalRegressor(model, prefit=True)
        test = test_class(
            mapie_estimator=estimator, num_permutations=20, random_state=0
        )

        p_values = test.run(X, y).p_values
        np.testing.assert_array_equal(test.run(X, y).p_values, p_values)

    def test_infer_task_from_estimator_and_target_type(
        self,
        split_conformal_regressor,
    ) -> None:
        classification_test = PValuePermutationTest(
            mapie_estimator=cast(Any, DummyClassificationEstimator())
        )
        regression_test = PValuePermutationTest(
            mapie_estimator=cast(MapieEstimator, split_conformal_regressor)
        )
        default_test = PValuePermutationTest()

        assert classification_test._infer_task(np.array([0, 1])) == "classification"
        assert regression_test._infer_task(np.array([0.1, 0.2])) == "regression"
        assert default_test._infer_task(np.array([0, 1, 0, 1])) == "classification"
        assert default_test._infer_task(np.array([0.1, 0.2, 0.3])) == "regression"

    def test_infer_task_raises_for_unknown_estimator_or_target(self) -> None:
        test_with_unknown_estimator = PValuePermutationTest(
            mapie_estimator=cast(Any, DummyUnknownEstimator())
        )
        default_test = PValuePermutationTest()

        with pytest.raises(ValueError, match="Unable to infer the task"):
            test_with_unknown_estimator._infer_task(np.array([0, 1]))
        with pytest.raises(ValueError, match="Unknown type of target"):
            default_test._infer_task(np.array([[[1.0]], [[2.0]]]))

    def test_unknown_estimator_methods_return_self(self) -> None:
        estimator = DummyUnknownEstimator()

        assert estimator.fit(np.array([[0.0]]), np.array([0.0])) is estimator
        assert estimator.conformalize(np.array([[0.0]]), np.array([0.0])) is estimator

    def test_compute_scores_with_default_classification_estimator(
        self, monkeypatch
    ) -> None:
        from mapie.exchangeability_testing import permutations

        monkeypatch.setattr(
            permutations,
            "SplitConformalClassifier",
            DummyClassificationEstimator,
        )
        test = PValuePermutationTest()
        test.task = "classification"

        scores = test._compute_non_conformity_scores(
            np.arange(6, dtype=float).reshape(-1, 1),
            np.array([0, 1, 0, 1, 0, 1]),
        )

        np.testing.assert_allclose(scores, np.arange(5, dtype=float))

    def test_compute_scores_raises_for_unknown_task(self) -> None:
        test = PValuePermutationTest()
        test.task = cast(Any, "unknown")

        with pytest.raises(ValueError, match="Unknown task type"):
            test._compute_non_conformity_scores(
                np.arange(6, dtype=float).reshape(-1, 1),
                np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0]),
            )

    def test_run_is_reproducible_with_fixed_random_state(
        self, toy_exchangeability_data, split_conformal_regressor
    ) -> None:
        X, y = toy_exchangeability_data
        estimator_1 = split_conformal_regressor
        estimator_2 = SplitConformalRegressor(
            estimator=LinearRegression(),
            prefit=False,
        )

        test_1 = PValuePermutationTest(
            random_state=42,
            num_permutations=50,
            mapie_estimator=cast(MapieEstimator, estimator_1),
        )
        test_2 = PValuePermutationTest(
            random_state=42,
            num_permutations=50,
            mapie_estimator=cast(MapieEstimator, estimator_2),
        )

        test_1.run(X, y)
        test_2.run(X, y)

        assert test_1.is_exchangeable == test_2.is_exchangeable
        np.testing.assert_allclose(test_1.p_values, test_2.p_values)

    def test_run_sets_expected_outputs(
        self,
        toy_exchangeability_data,
        split_conformal_regressor,
    ) -> None:
        X, y = toy_exchangeability_data
        test = PValuePermutationTest(
            random_state=7,
            num_permutations=30,
            mapie_estimator=cast(MapieEstimator, split_conformal_regressor),
        )

        returned_test = test.run(X, y)

        assert returned_test is test
        assert isinstance(test.is_exchangeable, bool)
        assert test.p_values.shape == (31,)
        assert test.p_values[0] == 1.0
        assert np.all((test.p_values >= 0.0) & (test.p_values <= 1.0))
        assert test.is_exchangeable == bool(test.p_values[-1] > test.test_level)

    @pytest.mark.parametrize(
        "estimator",
        [
            CrossConformalRegressor(cv=3),
            CrossConformalClassifier(cv=3),
            JackknifeAfterBootstrapRegressor(),
        ],
    )
    def test_init_rejects_order_agnostic_estimators(self, estimator) -> None:
        with pytest.raises(
            ValueError,
            match="are not supported in permutation tests",
        ):
            PValuePermutationTest(
                random_state=123,
                num_permutations=10,
                mapie_estimator=cast(Any, estimator),
            )


class TestSequentialMonteCarloTest:
    def test_invalid_strategy_raises(self) -> None:
        with pytest.raises(ValueError, match=r"Unknown strategy"):
            SequentialMonteCarloTest(strategy=cast(Any, "unknown"))

    def test_init_rejects_invalid_test_level(self) -> None:
        with pytest.raises(ValueError, match="test_level must be in"):
            SequentialMonteCarloTest(strategy="binomial", test_level=1.0)
        with pytest.raises(ValueError, match="test_level must be in"):
            SequentialMonteCarloTest(strategy="binomial", test_level=0.0)

    @pytest.mark.parametrize("num_permutations", [0, -1])
    def test_init_rejects_invalid_num_permutations(self, num_permutations) -> None:
        with pytest.raises(ValueError, match="num_permutations must be"):
            SequentialMonteCarloTest(
                strategy="binomial", num_permutations=num_permutations
            )

    @pytest.mark.parametrize("strategy", ["aggressive", "binomial", "binomial_mixture"])
    def test_run_sets_expected_outputs(
        self,
        strategy,
        toy_exchangeability_data,
        split_conformal_regressor,
    ) -> None:
        X, y = toy_exchangeability_data
        test = SequentialMonteCarloTest(
            strategy=strategy,
            random_state=7,
            num_permutations=80,
            mapie_estimator=cast(MapieEstimator, split_conformal_regressor),
        )

        returned_test = test.run(X, y)

        assert returned_test is test
        assert isinstance(test.is_exchangeable, bool)
        assert test.p_values.ndim == 1
        assert 1 <= len(test.p_values) <= 81
        assert np.all((test.p_values >= 0.0) & (test.p_values <= 1.0))
        assert test.is_exchangeable == bool(test.p_values[-1] > test.test_level)

    def test_run_is_reproducible_with_fixed_random_state(
        self, toy_exchangeability_data, split_conformal_regressor
    ) -> None:
        X, y = toy_exchangeability_data
        test_1 = SequentialMonteCarloTest(
            strategy="binomial",
            random_state=123,
            num_permutations=60,
            mapie_estimator=cast(MapieEstimator, split_conformal_regressor),
        )
        test_2 = SequentialMonteCarloTest(
            strategy="binomial",
            random_state=123,
            num_permutations=60,
            mapie_estimator=cast(
                MapieEstimator,
                SplitConformalRegressor(
                    estimator=LinearRegression(),
                    prefit=False,
                ),
            ),
        )

        test_1.run(X, y)
        test_2.run(X, y)

        assert test_1.is_exchangeable == test_2.is_exchangeable
        np.testing.assert_allclose(test_1.p_values, test_2.p_values)

    @pytest.mark.parametrize("strategy", ["aggressive", "binomial", "binomial_mixture"])
    def test_run_triggers_early_stopping_with_constant_statistic(
        self,
        strategy,
        toy_exchangeability_data,
        split_conformal_regressor,
    ) -> None:
        X, y = toy_exchangeability_data
        test = SequentialMonteCarloTest(
            strategy=strategy,
            random_state=123,
            num_permutations=80,
            burn_in=0,
            mapie_estimator=cast(MapieEstimator, split_conformal_regressor),
        )
        test.test_statistic = ConstantStatistic()

        returned_test = test.run(X, y)

        assert returned_test is test
        assert isinstance(test.is_exchangeable, bool)
        assert len(test.p_values) < 81
        assert np.all((test.p_values >= 0.0) & (test.p_values <= 1.0))
