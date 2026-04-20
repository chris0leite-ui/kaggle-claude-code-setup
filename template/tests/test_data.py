import pandas as pd
import pytest

from src.data import split_holdout, load_train_holdout


@pytest.fixture
def csv_path(tmp_path):
    df = pd.DataFrame({
        "id": range(500),
        "x": range(500),
        "target": [i * 0.1 for i in range(500)],
    })
    p = tmp_path / "dataset.csv"
    df.to_csv(p, index=False)
    return p


class TestSplitHoldout:

    def test_sizes(self, csv_path):
        train, holdout = split_holdout(csv_path, holdout_frac=0.2, seed=42)
        assert len(train) + len(holdout) == 500
        assert abs(len(holdout) - 100) <= 1

    def test_no_id_overlap(self, csv_path):
        train, holdout = split_holdout(csv_path, holdout_frac=0.2, seed=42)
        assert len(set(train["id"]) & set(holdout["id"])) == 0

    def test_reproducible(self, csv_path):
        train1, _ = split_holdout(csv_path, holdout_frac=0.2, seed=42)
        train2, _ = split_holdout(csv_path, holdout_frac=0.2, seed=42)
        assert list(train1["id"]) == list(train2["id"])


class TestLoadTrainHoldout:

    def test_creates_and_caches(self, tmp_path, csv_path):
        # Move the csv into a dedicated data_dir that load_train_holdout manages.
        data_dir = tmp_path / "d"
        data_dir.mkdir()
        csv_path.rename(data_dir / "dataset.csv")

        t1, h1 = load_train_holdout(data_dir=data_dir)
        assert (data_dir / "train.csv").exists()
        assert (data_dir / "holdout.csv").exists()

        # Second call returns cached files byte-identically.
        t2, h2 = load_train_holdout(data_dir=data_dir)
        pd.testing.assert_frame_equal(t1, t2)
        pd.testing.assert_frame_equal(h1, h2)
