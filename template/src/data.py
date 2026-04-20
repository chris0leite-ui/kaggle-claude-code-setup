"""Data loading and holdout-split helpers."""

from pathlib import Path

import pandas as pd


def split_holdout(path, holdout_frac: float = 0.2, seed: int = 42):
    """Split a labelled CSV into train / holdout DataFrames."""
    df = pd.read_csv(path)
    holdout = df.sample(frac=holdout_frac, random_state=seed)
    train = df.drop(holdout.index).reset_index(drop=True)
    holdout = holdout.reset_index(drop=True)
    return train, holdout


def load_train_holdout(
    data_dir=None,
    source_filename: str = "dataset.csv",
    train_filename: str = "train.csv",
    holdout_filename: str = "holdout.csv",
    holdout_frac: float = 0.2,
    seed: int = 42,
):
    """Load train/holdout, creating them from the source CSV if absent.

    Caches the split to ``data_dir`` so repeated runs see the same rows.
    """
    data_dir = Path(data_dir) if data_dir is not None else Path("data")
    train_path = data_dir / train_filename
    holdout_path = data_dir / holdout_filename

    if train_path.exists() and holdout_path.exists():
        return pd.read_csv(train_path), pd.read_csv(holdout_path)

    train, holdout = split_holdout(
        data_dir / source_filename, holdout_frac=holdout_frac, seed=seed
    )
    train.to_csv(train_path, index=False)
    holdout.to_csv(holdout_path, index=False)
    return train, holdout
