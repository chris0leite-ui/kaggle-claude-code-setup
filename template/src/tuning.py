"""Hyperparameter grid search with cross-validation."""

import itertools

from .evaluate import cross_validate_model


def grid_search_cv(
    builder_fn,
    param_grid,
    train_df,
    target: str,
    n_splits: int = 5,
    seed: int = 42,
    scoring: str = "neg_mean_absolute_error",
):
    """Exhaustive grid search. Lower-is-better on the returned metric.

    Args:
        builder_fn: callable(**params) -> sklearn estimator/Pipeline.
        param_grid: dict of {param_name: [values]}.
        train_df:   training DataFrame containing ``target``.
        target:     target column name.
        scoring:    sklearn scoring string passed through to CV.

    Returns:
        {best_params, best_score, all_results}.
    """
    keys = list(param_grid.keys())
    values = list(param_grid.values())
    combos = list(itertools.product(*values))

    all_results = []
    best_score = float("inf")
    best_params = None

    for combo in combos:
        params = dict(zip(keys, combo))
        model = builder_fn(**params)
        cv_result = cross_validate_model(
            model, train_df, target=target,
            n_splits=n_splits, seed=seed, scoring=scoring,
        )
        all_results.append({
            "params": params,
            "cv_mean": cv_result["cv_mean"],
            "cv_std": cv_result["cv_std"],
            "cv_scores": cv_result["cv_scores"],
        })
        if cv_result["cv_mean"] < best_score:
            best_score = cv_result["cv_mean"]
            best_params = params

    return {
        "best_params": best_params,
        "best_score": best_score,
        "all_results": all_results,
    }
