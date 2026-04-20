import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.evaluate import (
    compare_models,
    cross_validate_model,
    evaluate_on_holdout,
    score_mae,
    split_val_test,
)


def _holdout_df(n=300):
    rng = np.random.RandomState(42)
    return pd.DataFrame({
        "group": np.where(rng.rand(n) < 0.5, "A", "B"),
        "x1": rng.normal(0, 1, n),
        "target": rng.normal(0, 10, n),
    })


def _simple_regression_data(n=100):
    rng = np.random.RandomState(42)
    x = rng.normal(0, 1, n)
    y = 2 * x + rng.normal(0, 0.5, n)
    return pd.DataFrame({"x": x, "target": y})


def _linear_pipe():
    return Pipeline([
        ("select", FunctionTransformer(lambda df: df[["x"]].values, validate=False)),
        ("model", LinearRegression()),
    ])


class TestSplitValTest:

    def test_sizes(self):
        val, test = split_val_test(_holdout_df(300))
        assert len(val) == 150
        assert len(test) == 150

    def test_no_overlap(self):
        df = _holdout_df(300)
        val, test = split_val_test(df)
        combined = pd.concat([val, test], ignore_index=True)
        assert len(combined) == len(df)
        assert combined["target"].nunique() == len(combined)

    def test_stratified(self):
        df = _holdout_df(300)
        val, test = split_val_test(df, stratify_col="group")
        # Class proportion should roughly match the parent
        p_parent = (df["group"] == "A").mean()
        p_val = (val["group"] == "A").mean()
        assert abs(p_val - p_parent) < 0.02

    def test_reproducible(self):
        df = _holdout_df(300)
        v1, _ = split_val_test(df, seed=42)
        v2, _ = split_val_test(df, seed=42)
        pd.testing.assert_frame_equal(v1, v2)


class TestScoreMae:

    def test_perfect(self):
        y = np.array([1.0, 2.0, 3.0])
        assert score_mae(y, y) == 0.0

    def test_known(self):
        assert score_mae([1.0, 2.0, 3.0], [2.0, 3.0, 4.0]) == 1.0


class TestCrossValidate:

    def test_keys_and_length(self):
        result = cross_validate_model(
            _linear_pipe(), _simple_regression_data(), target="target", n_splits=3,
        )
        assert set(result) == {"cv_scores", "cv_mean", "cv_std"}
        assert len(result["cv_scores"]) == 3

    def test_better_than_dummy(self):
        df = _simple_regression_data(200)
        good = cross_validate_model(_linear_pipe(), df, target="target", n_splits=5)
        dummy = cross_validate_model(
            Pipeline([
                ("select", FunctionTransformer(lambda df: df[["x"]].values, validate=False)),
                ("model", DummyRegressor(strategy="mean")),
            ]),
            df, target="target", n_splits=5,
        )
        assert good["cv_mean"] < dummy["cv_mean"]


class TestEvaluateOnHoldout:

    def test_returns_score_and_predictions(self):
        df = _simple_regression_data(100)
        train, val = df.iloc[:70], df.iloc[70:]
        result = evaluate_on_holdout(_linear_pipe(), train, val, target="target")
        assert set(result) == {"score", "predictions"}
        assert isinstance(result["score"], float)
        assert len(result["predictions"]) == 30


class TestCompareModels:

    def test_sort_order(self):
        results = {
            "a": {"cv_mean": 12.0, "cv_std": 1.0, "val_score": 15.0},
            "b": {"cv_mean": 10.0, "cv_std": 0.5, "val_score": 9.0},
            "c": {"cv_mean": 11.0, "cv_std": 0.8, "val_score": 11.0},
        }
        table = compare_models(results)
        assert list(table["val_score"]) == [9.0, 11.0, 15.0]
