import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from mapie.classification import CrossConformalClassifier, SplitConformalClassifier
from mapie.conformity_scores import SAPSConformityScore
from mapie.conformity_scores.sets import SAPSConformityScore as SetsSAPSConformityScore
from mapie.metrics.classification import (
    classification_coverage_score,
    classification_mean_width_score,
)
from mapie.utils import train_conformalize_test_split


RANDOM_STATE = 42


def _make_multiclass_data(
    n_samples: int = 400, n_classes: int = 5, random_state: int = RANDOM_STATE
):
    X, y = make_classification(
        n_samples=n_samples,
        n_features=10,
        n_informative=6,
        n_redundant=2,
        n_classes=n_classes,
        n_clusters_per_class=1,
        random_state=random_state,
    )
    return train_conformalize_test_split(
        X,
        y,
        train_size=0.5,
        conformalize_size=0.25,
        test_size=0.25,
        random_state=random_state,
    )


class TestSAPSConformityScoreInit:
    def test_public_exports_match(self) -> None:
        assert SAPSConformityScore is SetsSAPSConformityScore

    def test_default_parameters(self) -> None:
        score = SAPSConformityScore()
        assert score.weight == 0.2
        assert score.randomize is True

    @pytest.mark.parametrize(
        "invalid_weight",
        [0, 0.0, 1e-12, 1e-8, -0.5, np.nan, np.inf, -np.inf, True, "0.2", None],
    )
    def test_invalid_weight_raises(self, invalid_weight) -> None:
        with pytest.raises(ValueError, match="Invalid weight argument"):
            SAPSConformityScore(weight=invalid_weight)

    @pytest.mark.parametrize("invalid_randomize", [1, 0, "true", None])
    def test_invalid_randomize_raises(self, invalid_randomize) -> None:
        with pytest.raises(ValueError, match="Invalid randomize argument"):
            SAPSConformityScore(randomize=invalid_randomize)


class TestSAPSConformityScoreMath:
    def test_deterministic_scores_exact_formula(self) -> None:
        """Verify S^+(x, y) = p_max + (rank - 1) * weight for all ranks and ties."""
        weight = 0.25
        score = SAPSConformityScore(weight=weight, randomize=False)
        # Sample 0: probs [0.1, 0.6, 0.3] -> ranks [3, 1, 2], p_max=0.6
        # Sample 1: probs [0.5, 0.3, 0.2] -> ranks [1, 2, 3], p_max=0.5
        # Sample 2 (tie): probs [0.4, 0.4, 0.2] -> stable ranks [1, 2, 3], p_max=0.4
        y_pred = np.array(
            [
                [0.1, 0.6, 0.3],
                [0.5, 0.3, 0.2],
                [0.4, 0.4, 0.2],
            ]
        )
        y_enc = np.array([2, 0, 1])  # ranks: 2, 1, 2
        computed = score.get_conformity_scores(y_enc, y_pred, y_enc=y_enc)
        expected = np.array(
            [
                [0.6 + (2 - 1) * weight],
                [0.5 + (1 - 1) * weight],
                [0.4 + (2 - 1) * weight],
            ]
        )
        np.testing.assert_allclose(computed, expected)

    def test_lower_bound_no_cancellation_and_overflow_guard(self) -> None:
        """Direct lower bound avoids subtraction cancellation; huge weight overflows."""
        score = SAPSConformityScore(weight=10.0, randomize=False)
        y_pred = np.array([[0.6, 0.3, 0.1]])
        s_lower, s_upper, _ = score._compute_saps_bounds(y_pred)
        assert s_lower[0, 0] == 0.0
        assert s_lower[0, 1] == 0.6
        assert s_upper[0, 0] == 0.6

        huge_score = SAPSConformityScore(weight=np.finfo(float).max, randomize=False)
        with pytest.raises(ValueError, match="Overflow encountered"):
            huge_score._compute_saps_bounds(y_pred)

    def test_randomized_scores_bounds_reproducibility_and_independent_streams(
        self,
    ) -> None:
        """Randomized scores lie in [S^-, S^+], are reproducible, and use independent
        calibration/prediction RNG streams for integer seeds."""
        weight = 0.2
        y_pred = np.array(
            [
                [0.7, 0.2, 0.1],
                [0.2, 0.5, 0.3],
                [0.1, 0.2, 0.7],
            ]
        )
        y_enc = np.array([0, 2, 0])  # ranks: 1, 2, 3

        s1 = SAPSConformityScore(weight=weight, randomize=True)
        s1.set_external_attributes(classes=np.array([0, 1, 2]), random_state=7)
        scores_1 = s1.get_conformity_scores(y_enc, y_pred, y_enc=y_enc)

        s2 = SAPSConformityScore(weight=weight, randomize=True)
        s2.set_external_attributes(classes=np.array([0, 1, 2]), random_state=7)
        scores_2 = s2.get_conformity_scores(y_enc, y_pred, y_enc=y_enc)

        np.testing.assert_array_equal(scores_1, scores_2)

        # Calibration and prediction child streams must not share the same prefix
        u_calib = s1._get_rng(stream_index=0).uniform(size=5)
        u_pred = s1._get_rng(stream_index=1).uniform(size=5)
        assert not np.allclose(u_calib, u_pred)

        # Non-integer RandomState uses check_random_state path
        s_rng = SAPSConformityScore(weight=weight, randomize=True)
        s_rng.set_external_attributes(
            classes=np.array([0, 1, 2]), random_state=np.random.RandomState(7)
        )
        scores_rng = s_rng.get_conformity_scores(y_enc, y_pred, y_enc=y_enc)
        assert scores_rng.shape == (3, 1)

        s_lower, s_upper, _ = s1._compute_saps_bounds(y_pred)
        idx = y_enc.reshape(-1, 1)
        lower_true = np.take_along_axis(s_lower, idx, axis=1)
        upper_true = np.take_along_axis(s_upper, idx, axis=1)
        assert np.all(scores_1 >= lower_true - 1e-12)
        assert np.all(scores_1 <= upper_true + 1e-12)

    def test_crossval_exact_discrete_boundary(self) -> None:
        """Cross-conformal comparison must be exact at integer, non-integer, and
        near-integer (q = k + delta, 0 < delta < EPSILON) quantile ranks."""
        score = SAPSConformityScore(weight=0.2, randomize=False)
        # 100 calibration scores all equal to 0.5; s_upper is just above 0.5
        # for 90 folds and s_upper = 0.4 < 0.5 for 10 folds -> n_strictly_greater = 90
        n_train = 100
        conformity_scores = np.full((n_train, 1), 0.5)
        y_pred_proba = np.zeros((1, 3, n_train))
        y_pred_proba[0, :, :90] = np.array([[0.5 + 1e-9], [0.3], [0.2 - 1e-9]])
        y_pred_proba[0, :, 90:] = np.array([[0.4], [0.35], [0.25]])

        # Exact integer q = 90.0 -> 90 < 90.0 is False (excluded)
        score.quantiles_ = np.array([90.0, 90.0 + 1e-9, 90.9])
        ps = score.get_prediction_sets(
            y_pred_proba,
            conformity_scores,
            alpha_np=np.array([0.1, 0.1, 0.1]),
            cv=5,
            agg_scores="crossval",
            include_last_label=False,
        )
        assert bool(ps[0, 0, 0]) is False
        assert bool(ps[0, 0, 1]) is True
        assert bool(ps[0, 0, 2]) is True


class TestSAPSWithSplitConformalClassifier:
    @pytest.mark.parametrize("dtype", [np.uint8, bool])
    def test_one_hot_probability_dtype(self, dtype, monkeypatch) -> None:
        y = np.tile([0, 1, 1, 1, 2], 10)
        X = np.arange(len(y)).reshape(-1, 1)
        estimator = DummyClassifier(strategy="constant", constant=1).fit(X, y)
        predict_proba = estimator.predict_proba
        monkeypatch.setattr(
            estimator, "predict_proba", lambda X: predict_proba(X).astype(dtype)
        )
        clf = SplitConformalClassifier(
            estimator=estimator,
            confidence_level=0.5,
            conformity_score=SAPSConformityScore(randomize=False),
        ).conformalize(X, y)
        _, sets = clf.predict_set(
            X[:1], conformity_score_params={"include_last_label": False}
        )
        np.testing.assert_array_equal(sets[0, :, 0], [False, True, False])

    def test_randomized_boundary_with_small_weight(self) -> None:
        y = np.tile([0, 0, 0, 1, 2], 10)
        X = np.arange(len(y)).reshape(-1, 1)
        estimator = DummyClassifier(strategy="constant", constant=0).fit(X, y)
        clf = SplitConformalClassifier(
            estimator=estimator,
            confidence_level=0.5,
            conformity_score=SAPSConformityScore(weight=1.01e-8, randomize=False),
            random_state=RANDOM_STATE,
        ).conformalize(X, y)
        # The median calibration score is 1. A randomized second-rank score
        # lies strictly above 1 even though its distance can be below 1e-8.
        _, sets = clf.predict_set(
            X, conformity_score_params={"include_last_label": "randomized"}
        )
        assert sets[:, 0, 0].all()
        assert not sets[:, 1:, 0].any()

    @pytest.mark.parametrize(
        "conformity_score,include_last_label",
        [
            ("saps", True),
            ("saps", "randomized"),
            (SAPSConformityScore(0.3, randomize=True), True),
            (SAPSConformityScore(0.3, randomize=True), "randomized"),
            (SAPSConformityScore(0.3, randomize=False), False),
            (SAPSConformityScore(0.3, randomize=False), True),
            (SAPSConformityScore(0.3, randomize=False), "randomized"),
        ],
    )
    def test_split_conformal_shapes_and_types(
        self, conformity_score, include_last_label
    ) -> None:
        X_train, X_conf, X_test, y_train, y_conf, _ = _make_multiclass_data()
        clf = (
            SplitConformalClassifier(
                estimator=LogisticRegression(),
                confidence_level=[0.8, 0.9],
                conformity_score=conformity_score,
                prefit=False,
                random_state=RANDOM_STATE,
            )
            .fit(X_train, y_train)
            .conformalize(X_conf, y_conf)
        )
        y_pred, y_ps = clf.predict_set(
            X_test,
            conformity_score_params={"include_last_label": include_last_label},
        )
        assert y_pred.shape == (len(X_test),)
        assert y_ps.shape == (len(X_test), 5, 2)
        assert y_ps.dtype == bool

        # Higher confidence level must yield larger or equal average set size
        widths = classification_mean_width_score(y_ps)
        assert widths[1] >= widths[0]

    def test_randomize_true_with_include_last_label_false_raises(self) -> None:
        """Reject mismatched randomize=True + include_last_label=False that would
        cause systematic under-coverage."""
        X_train, X_conf, X_test, y_train, y_conf, _ = _make_multiclass_data()
        clf = (
            SplitConformalClassifier(
                estimator=LogisticRegression(),
                confidence_level=0.9,
                conformity_score=SAPSConformityScore(weight=0.2, randomize=True),
                prefit=False,
                random_state=RANDOM_STATE,
            )
            .fit(X_train, y_train)
            .conformalize(X_conf, y_conf)
        )
        with pytest.raises(
            ValueError,
            match="randomize=True is incompatible with include_last_label=False",
        ):
            clf.predict_set(
                X_test, conformity_score_params={"include_last_label": False}
            )

    def test_set_nesting_across_include_last_label_modes(self) -> None:
        """For a fixed calibrated score, False <= randomized <= True pointwise."""
        X_train, X_conf, X_test, y_train, y_conf, _ = _make_multiclass_data()
        clf = (
            SplitConformalClassifier(
                estimator=LogisticRegression(),
                confidence_level=0.9,
                conformity_score=SAPSConformityScore(weight=0.2, randomize=False),
                prefit=False,
                random_state=RANDOM_STATE,
            )
            .fit(X_train, y_train)
            .conformalize(X_conf, y_conf)
        )
        _, ps_false = clf.predict_set(
            X_test, conformity_score_params={"include_last_label": False}
        )
        _, ps_rand = clf.predict_set(
            X_test, conformity_score_params={"include_last_label": "randomized"}
        )
        _, ps_true = clf.predict_set(
            X_test, conformity_score_params={"include_last_label": True}
        )
        assert np.all(ps_false <= ps_rand)
        assert np.all(ps_rand <= ps_true)
        # include_last_label=True guarantees non-empty prediction sets
        assert np.all(ps_true[:, :, 0].sum(axis=1) >= 1)

    def test_binary_target_rejected(self) -> None:
        X, y = make_classification(
            n_samples=100, n_features=4, n_classes=2, random_state=RANDOM_STATE
        )
        clf = SplitConformalClassifier(
            estimator=LogisticRegression(),
            confidence_level=0.9,
            conformity_score="saps",
            prefit=False,
            random_state=RANDOM_STATE,
        ).fit(X[:60], y[:60])
        with pytest.raises(
            ValueError, match="Invalid conformity score for binary target"
        ):
            clf.conformalize(X[60:], y[60:])

    def test_invalid_include_last_label_raises(self) -> None:
        X_train, X_conf, X_test, y_train, y_conf, _ = _make_multiclass_data()
        clf = (
            SplitConformalClassifier(
                estimator=LogisticRegression(),
                confidence_level=0.9,
                conformity_score="saps",
                prefit=False,
                random_state=RANDOM_STATE,
            )
            .fit(X_train, y_train)
            .conformalize(X_conf, y_conf)
        )
        with pytest.raises(ValueError, match="Invalid include_last_label argument"):
            clf.predict_set(
                X_test, conformity_score_params={"include_last_label": "invalid"}
            )


class TestSAPSWithCrossConformalClassifier:
    @pytest.mark.parametrize("agg_scores", ["mean", "crossval"])
    @pytest.mark.parametrize(
        "randomize,include_last_label",
        [
            (True, True),
            (True, "randomized"),
            (False, False),
        ],
    )
    def test_cross_conformal_modes(
        self, agg_scores, randomize, include_last_label
    ) -> None:
        X, y = make_classification(
            n_samples=200,
            n_features=6,
            n_informative=4,
            n_classes=4,
            n_clusters_per_class=1,
            random_state=RANDOM_STATE,
        )
        clf = CrossConformalClassifier(
            estimator=LogisticRegression(),
            confidence_level=[0.8, 0.9],
            conformity_score=SAPSConformityScore(weight=0.2, randomize=randomize),
            cv=3,
            random_state=RANDOM_STATE,
        ).fit_conformalize(X[:150], y[:150])
        y_pred, y_ps = clf.predict_set(
            X[150:],
            conformity_score_params={"include_last_label": include_last_label},
            agg_scores=agg_scores,
        )
        assert y_pred.shape == (50,)
        assert y_ps.shape == (50, 4, 2)
        assert y_ps.dtype == bool


class TestSAPSTheoreticalCoverage:
    @pytest.mark.parametrize(
        "randomize,include_last_label",
        [
            (True, "randomized"),
            (True, True),
            (False, False),
        ],
    )
    def test_empirical_marginal_coverage_meets_nominal_level(
        self, randomize, include_last_label
    ) -> None:
        """Verify empirical coverage meets 1 - alpha on a large test split."""
        X, y = make_classification(
            n_samples=2500,
            n_features=12,
            n_informative=8,
            n_classes=6,
            n_clusters_per_class=1,
            random_state=RANDOM_STATE,
        )
        X_train, X_conf, X_test, y_train, y_conf, y_test = (
            train_conformalize_test_split(
                X,
                y,
                train_size=0.4,
                conformalize_size=0.2,
                test_size=0.4,
                random_state=RANDOM_STATE,
            )
        )
        confidence_level = 0.9
        clf = (
            SplitConformalClassifier(
                estimator=LogisticRegression(max_iter=500),
                confidence_level=confidence_level,
                conformity_score=SAPSConformityScore(weight=0.2, randomize=randomize),
                prefit=False,
                random_state=RANDOM_STATE,
            )
            .fit(X_train, y_train)
            .conformalize(X_conf, y_conf)
        )
        _, y_ps = clf.predict_set(
            X_test,
            conformity_score_params={"include_last_label": include_last_label},
        )
        coverage = classification_coverage_score(y_test, y_ps)[0]
        # Allow a small finite-sample Monte Carlo tolerance for n_test=1000
        assert coverage >= confidence_level - 0.025

    def test_string_and_shifted_labels_produce_identical_sets(self) -> None:
        """Prediction sets must be invariant to label encoding (int, shifted, str)."""
        X_train, X_conf, X_test, y_train, y_conf, _ = _make_multiclass_data()

        def _fit_predict(y_tr, y_cf):
            clf = (
                SplitConformalClassifier(
                    estimator=LogisticRegression(),
                    confidence_level=0.9,
                    conformity_score=SAPSConformityScore(weight=0.2, randomize=True),
                    prefit=False,
                    random_state=RANDOM_STATE,
                )
                .fit(X_train, y_tr)
                .conformalize(X_conf, y_cf)
            )
            _, y_ps = clf.predict_set(
                X_test, conformity_score_params={"include_last_label": "randomized"}
            )
            return y_ps

        ps_int = _fit_predict(y_train, y_conf)
        ps_shifted = _fit_predict(y_train + 1, y_conf + 1)
        ps_str = _fit_predict(y_train.astype(str), y_conf.astype(str))
        np.testing.assert_array_equal(ps_int, ps_shifted)
        np.testing.assert_array_equal(ps_int, ps_str)

    @pytest.mark.parametrize("weight", [1e-4, 0.2, 10.0])
    def test_extreme_weights_produce_valid_finite_scores(self, weight: float) -> None:
        X_train, X_conf, X_test, y_train, y_conf, _ = _make_multiclass_data()
        clf = (
            SplitConformalClassifier(
                estimator=LogisticRegression(),
                confidence_level=0.9,
                conformity_score=SAPSConformityScore(weight=weight),
                prefit=False,
                random_state=RANDOM_STATE,
            )
            .fit(X_train, y_train)
            .conformalize(X_conf, y_conf)
        )
        assert np.all(np.isfinite(clf.conformity_scores))
        _, y_ps = clf.predict_set(X_test)
        assert y_ps.shape == (len(X_test), 5, 1)
        assert np.all(y_ps[:, :, 0].sum(axis=1) >= 1)
