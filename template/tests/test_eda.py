import numpy as np
import pandas as pd

from src.eda import correlations, detect_sentinels, zero_variance_cols


def test_detect_sentinels_finds_value():
    df = pd.DataFrame({
        "a": [1.0, 2.0, 999.0, 3.0],
        "b": [4.0, 5.0, 6.0, 7.0],
        "c": [999.0, 999.0, 1.0, 2.0],
    })
    sentinels = detect_sentinels(df, sentinel=999.0)
    assert sentinels == {"a": 1, "c": 2}


def test_detect_sentinels_empty_when_absent():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    assert detect_sentinels(df) == {}


def test_zero_variance_cols():
    df = pd.DataFrame({
        "const_num": [1, 1, 1],
        "const_str": ["x", "x", "x"],
        "varied": [1, 2, 3],
    })
    assert set(zero_variance_cols(df)) == {"const_num", "const_str"}


def test_correlations_sorted_by_abs():
    rng = np.random.RandomState(0)
    x = rng.normal(size=200)
    df = pd.DataFrame({
        "strong_pos": x,
        "strong_neg": -x + rng.normal(scale=0.1, size=200),
        "noise": rng.normal(size=200),
        "target": x + rng.normal(scale=0.1, size=200),
    })
    corr = correlations(df, target="target")
    # Target column should be dropped; first two entries are the strong features.
    assert "target" not in corr.index
    assert set(corr.index[:2]) == {"strong_pos", "strong_neg"}
    # |r| is monotonically decreasing
    abs_vals = corr.abs().values
    assert np.all(np.diff(abs_vals) <= 1e-9)
