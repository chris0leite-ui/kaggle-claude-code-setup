import numpy as np
import pandas as pd
import pytest

from src.diagnostics import compute_ks_tests, plot_distribution_shifts


@pytest.fixture
def frames():
    rng = np.random.RandomState(0)
    train = pd.DataFrame({"x1": rng.normal(0, 1, 500), "x2": rng.normal(0, 1, 500)})
    val = pd.DataFrame({"x1": rng.normal(0, 1, 200), "x2": rng.normal(0, 1, 200)})
    # Deliberate shift on x1 in test
    test = pd.DataFrame({"x1": rng.normal(3, 1, 200), "x2": rng.normal(0, 1, 200)})
    return train, val, test


class TestKSTests:

    def test_columns(self, frames):
        result = compute_ks_tests(*frames, features=["x1", "x2"])
        assert list(result.columns) == [
            "feature", "ks_stat_val", "p_val", "ks_stat_test", "p_test",
        ]
        assert set(result["feature"]) == {"x1", "x2"}

    def test_shift_detected(self, frames):
        result = compute_ks_tests(*frames, features=["x1", "x2"])
        row_x1 = result.set_index("feature").loc["x1"]
        # Strong shift: p ≪ 0.05
        assert row_x1["p_test"] < 0.001
        # No shift on x2: p reasonably large
        row_x2 = result.set_index("feature").loc["x2"]
        assert row_x2["p_test"] > 0.01


class TestPlotDistributionShifts:

    def test_writes_files(self, frames, tmp_path):
        plot_distribution_shifts(*frames, features=["x1", "x2"], out_dir=tmp_path)
        assert (tmp_path / "dist_x1.png").exists()
        assert (tmp_path / "dist_x2.png").exists()
        assert (tmp_path / "dist_summary.png").exists()
