"""Evaluation framework: CV, holdout split, scoring, model comparison.

Metric-agnostic — pass a scikit-learn scoring string or a callable
``(y_true, y_pred) -> float``. Lower-is-better is assumed throughout
(MAE, RMSE); pass ``greater_is_better=True`` for scores like R^2 or
accuracy.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import get_scorer, mean_absolute_error
from sklearn.model_selection import KFold, StratifiedShuffleSplit, cross_val_score


def split_val_test(holdout_df, stratify_col=None, val_frac: float = 0.5, seed: int = 42):
    """Split a holdout frame into val and test.

    If ``stratify_col`` is provided and present in ``holdout_df``, the
    split is stratified on it; otherwise a random permutation is used.
    """
    if stratify_col is not None and stratify_col in holdout_df.columns:
        sss = StratifiedShuffleSplit(
            n_splits=1, test_size=1 - val_frac, random_state=seed
        )
        val_idx, test_idx = next(sss.split(holdout_df, holdout_df[stratify_col]))
    else:
        rng = np.random.RandomState(seed)
        idx = rng.permutation(len(holdout_df))
        n_val = int(len(holdout_df) * val_frac)
        val_idx, test_idx = idx[:n_val], idx[n_val:]

    val = holdout_df.iloc[val_idx].reset_index(drop=True)
    test = holdout_df.iloc[test_idx].reset_index(drop=True)
    return val, test


def score_mae(y_true, y_pred) -> float:
    return float(mean_absolute_error(y_true, y_pred))


def cross_validate_model(
    model,
    train_df,
    target: str,
    n_splits: int = 5,
    seed: int = 42,
    scoring: str = "neg_mean_absolute_error",
):
    """Run k-fold CV, return {cv_scores, cv_mean, cv_std}.

    Scores are returned in "lower-is-better" orientation when
    ``scoring`` starts with ``"neg_"`` (sklearn convention) — the sign
    is flipped so the returned numbers are the positive metric.
    """
    X = train_df.drop(columns=[target])
    y = train_df[target]
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    raw = cross_val_score(model, X, y, cv=kf, scoring=scoring)
    scores = -raw if scoring.startswith("neg_") else raw
    return {
        "cv_scores": scores,
        "cv_mean": float(scores.mean()),
        "cv_std": float(scores.std()),
    }


def evaluate_on_holdout(model, train_df, val_df, target: str, scorer=score_mae):
    """Fit on train, predict on val, return {score, predictions}.

    ``scorer`` is any callable ``(y_true, y_pred) -> float``.
    """
    X_train = train_df.drop(columns=[target])
    y_train = train_df[target]
    X_val = val_df.drop(columns=[target])
    y_val = val_df[target]

    model.fit(X_train, y_train)
    preds = model.predict(X_val)
    return {"score": scorer(y_val, preds), "predictions": preds}


def compare_models(results, sort_by: str = "val_score"):
    """Build a comparison table sorted ascending by ``sort_by``.

    ``results``: dict of {model_name: {cv_mean, cv_std, val_score, ...}}.
    """
    rows = [{"model": name, **metrics} for name, metrics in results.items()]
    return pd.DataFrame(rows).sort_values(sort_by).reset_index(drop=True)


def final_test_evaluation(model, train_df, val_df, test_df, target: str, scorer=score_mae):
    """Retrain on train+val, evaluate on test. Call once for the final model."""
    combined = pd.concat([train_df, val_df], ignore_index=True)
    X_train = combined.drop(columns=[target])
    y_train = combined[target]
    X_test = test_df.drop(columns=[target])
    y_test = test_df[target]

    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    return {"test_score": scorer(y_test, preds), "predictions": preds}
