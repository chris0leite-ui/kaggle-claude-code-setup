"""Distribution-shift diagnostics (train vs val vs test).

The wider diagnostics suite from the source project (SHAP, EBM shape
plots, residual analysis, cluster MAE) was competition-specific and
kept in ``legacy/`` — port what you need per competition.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats


def compute_ks_tests(train_df, val_df, test_df, features) -> pd.DataFrame:
    """Per-feature two-sample KS tests: train-vs-val, train-vs-test."""
    rows = []
    for feat in features:
        tr = train_df[feat].dropna().values
        va = val_df[feat].dropna().values
        te = test_df[feat].dropna().values
        ks_val, p_val = stats.ks_2samp(tr, va)
        ks_test, p_test = stats.ks_2samp(tr, te)
        rows.append({
            "feature": feat,
            "ks_stat_val": ks_val,
            "p_val": p_val,
            "ks_stat_test": ks_test,
            "p_test": p_test,
        })
    return pd.DataFrame(rows)


def plot_distribution_shifts(train_df, val_df, test_df, features, out_dir) -> None:
    """Overlay histograms per feature across train/val/test, plus a summary grid."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for feat in features:
        fig, ax = plt.subplots(figsize=(6, 4))
        bins = 40
        ax.hist(train_df[feat].dropna(), bins=bins, alpha=0.5,
                label=f"Train (n={len(train_df)})", density=True, color="steelblue")
        ax.hist(val_df[feat].dropna(), bins=bins, alpha=0.5,
                label=f"Val (n={len(val_df)})", density=True, color="coral")
        ax.hist(test_df[feat].dropna(), bins=bins, alpha=0.5,
                label=f"Test (n={len(test_df)})", density=True, color="seagreen")
        ax.set_xlabel(feat)
        ax.set_ylabel("Density")
        ax.set_title(f"Distribution: {feat}")
        ax.legend(fontsize=8)
        plt.tight_layout()
        fig.savefig(out_dir / f"dist_{feat}.png", dpi=120)
        plt.close(fig)

    n_feats = len(features)
    ncols = 3
    nrows = (n_feats + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 3.5 * nrows))
    axes = axes.flatten()
    last_i = 0
    for i, feat in enumerate(features):
        ax = axes[i]
        ax.hist(train_df[feat].dropna(), bins=30, alpha=0.5,
                label="Train", density=True, color="steelblue")
        ax.hist(val_df[feat].dropna(), bins=30, alpha=0.5,
                label="Val", density=True, color="coral")
        ax.hist(test_df[feat].dropna(), bins=30, alpha=0.5,
                label="Test", density=True, color="seagreen")
        ax.set_title(feat, fontsize=10)
        if i == 0:
            ax.legend(fontsize=7)
        last_i = i
    for j in range(last_i + 1, len(axes)):
        axes[j].set_visible(False)
    fig.suptitle("Feature Distribution Shift: Train vs Val vs Test", fontsize=13)
    plt.tight_layout()
    fig.savefig(out_dir / "dist_summary.png", dpi=120)
    plt.close(fig)
