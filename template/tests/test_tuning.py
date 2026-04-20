import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.tuning import grid_search_cv


def _data(n=150):
    rng = np.random.RandomState(0)
    x = rng.normal(size=n)
    y = 3 * x + rng.normal(scale=0.5, size=n)
    return pd.DataFrame({"x": x, "target": y})


def _builder(alpha):
    return Pipeline([
        ("select", FunctionTransformer(lambda df: df[["x"]].values, validate=False)),
        ("model", Ridge(alpha=alpha)),
    ])


class TestGridSearch:

    def test_returns_shape(self):
        result = grid_search_cv(
            _builder, {"alpha": [0.1, 1.0, 10.0]},
            _data(), target="target", n_splits=3,
        )
        assert set(result) == {"best_params", "best_score", "all_results"}
        assert len(result["all_results"]) == 3

    def test_best_is_minimum(self):
        result = grid_search_cv(
            _builder, {"alpha": [0.1, 1.0, 10.0]},
            _data(), target="target", n_splits=3,
        )
        means = [r["cv_mean"] for r in result["all_results"]]
        assert result["best_score"] == min(means)
        best_row = next(r for r in result["all_results"]
                        if r["cv_mean"] == result["best_score"])
        assert best_row["params"] == result["best_params"]

    def test_multi_param_product(self):
        def builder(alpha, fit_intercept):
            return Pipeline([
                ("select", FunctionTransformer(lambda df: df[["x"]].values, validate=False)),
                ("model", Ridge(alpha=alpha, fit_intercept=fit_intercept)),
            ])

        result = grid_search_cv(
            builder,
            {"alpha": [0.1, 1.0], "fit_intercept": [True, False]},
            _data(), target="target", n_splits=3,
        )
        assert len(result["all_results"]) == 4  # 2 × 2
