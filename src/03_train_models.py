"""
Step 3 of the CS439 wildfire project: train and compare regression models across the three
ablation tiers.

Models (progressing from simple to complex, as in the proposal):
    mean_baseline  predicts the training-set mean of log_burned_acres
    ols            ordinary least squares
    ridge          L2-regularised, alpha chosen by internal cross-validation
    lasso          L1-regularised, alpha chosen by internal cross-validation
    decision_tree  single tree, depth / leaf size tuned by grid search
    random_forest  bagged trees, randomised search
    xgboost        gradient boosting, randomised search (skipped if xgboost is not installed)

Design choices that protect against leakage:
    * Rows, features and the 80/20 split come from 02_preprocessing.load_tier_data(), so every
      model and every tier sees identical train and test rows.
    * The preprocessor (imputation, scaling, one-hot, optional PCA) is the first step of a
      scikit-learn Pipeline. Hyperparameter search and internal CV therefore refit it inside
      every training fold.
    * The test set is only used once per model, for the final metrics.
    * Linear models are run both without and with PCA on the 12 weather features (the
      dimensionality-reduction experiment from the proposal). Tree models do not need it.

Outputs (written incrementally so a crash does not lose finished models):
    results/metrics_table.csv         one row per tier x model x reduction
    results/predictions.csv.gz        test-set predictions (log scale) for every run
    results/models/*.joblib           fitted pipelines used for SHAP (git-ignored)

Run from anywhere:
    python src/03_train_models.py                 # full run
    python src/03_train_models.py --quick         # small grids, 3-fold CV; for testing
    python src/03_train_models.py --tiers 1 3 --models ridge xgboost
"""

import argparse
import importlib
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
prep = importlib.import_module("02_preprocessing")

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
MODELS_DIR = RESULTS_DIR / "models"
METRICS_PATH = RESULTS_DIR / "metrics_table.csv"
PREDICTIONS_PATH = RESULTS_DIR / "predictions.csv.gz"

RANDOM_STATE = prep.RANDOM_STATE
ALL_MODELS = ["mean_baseline", "ols", "ridge", "lasso", "decision_tree", "random_forest", "xgboost"]
LINEAR_MODELS = {"ols", "ridge", "lasso"}
N_PCA_COMPONENTS = prep.DEFAULT_N_COMPONENTS

try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except ImportError:  # keep the rest of the pipeline usable
    HAS_XGBOOST = False


# ---------------------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------------------
def make_estimator(name, quick):
    """Return an estimator (or a search object wrapping a Pipeline) factory input.

    Returns (final_step, search_spec). If search_spec is None the model is fitted directly.
    Otherwise search_spec = (kind, param_grid_or_distributions, n_iter).
    """
    if name == "mean_baseline":
        return DummyRegressor(strategy="mean"), None
    if name == "ols":
        return LinearRegression(), None
    if name == "ridge":
        return RidgeCV(alphas=np.logspace(-2, 3, 12)), None
    if name == "lasso":
        return LassoCV(alphas=20 if quick else 40, cv=3 if quick else 5, max_iter=5000,
                       random_state=RANDOM_STATE, n_jobs=-1), None
    if name == "decision_tree":
        grid = ({"model__max_depth": [4, 8, 12], "model__min_samples_leaf": [25, 100]} if quick else
                {"model__max_depth": [4, 6, 8, 10, 14],
                 "model__min_samples_leaf": [10, 25, 50, 100]})
        return DecisionTreeRegressor(random_state=RANDOM_STATE), ("grid", grid, None)
    if name == "random_forest":
        dist = {"model__max_features": [0.2, 0.33, 0.5],
                "model__min_samples_leaf": [3, 5, 10, 20],
                "model__max_depth": [12, 16, 20]}
        est = RandomForestRegressor(n_estimators=100 if quick else 250, n_jobs=-1,
                                    random_state=RANDOM_STATE)
        return est, ("random", dist, 3 if quick else 8)
    if name == "xgboost":
        if not HAS_XGBOOST:
            return None, None
        dist = {"model__n_estimators": [200, 400, 700],
                "model__learning_rate": [0.02, 0.05, 0.1],
                "model__max_depth": [3, 5, 7],
                "model__min_child_weight": [1, 5, 20],
                "model__subsample": [0.7, 0.9],
                "model__colsample_bytree": [0.5, 0.8],
                "model__reg_lambda": [1.0, 5.0, 20.0]}
        est = XGBRegressor(tree_method="hist", n_jobs=-1, random_state=RANDOM_STATE)
        return est, ("random", dist, 3 if quick else 15)
    raise ValueError(f"unknown model {name}")


def build_fit_object(name, tier, reduction, quick):
    """Pipeline(preprocess -> model), wrapped in a CV search when the model has hyperparameters."""
    estimator, search = make_estimator(name, quick)
    if estimator is None:
        return None
    pipe = Pipeline([
        ("prep", prep.build_preprocessor(tier, reduction, N_PCA_COMPONENTS)),
        ("model", estimator),
    ])
    if search is None:
        return pipe
    kind, params, n_iter = search
    cv = KFold(n_splits=3 if quick else 5, shuffle=True, random_state=RANDOM_STATE)
    scoring = "neg_root_mean_squared_error"
    # Tree ensembles already use all cores internally, so the outer search runs serially.
    outer_jobs = -1 if name == "decision_tree" else 1
    if kind == "grid":
        return GridSearchCV(pipe, params, cv=cv, scoring=scoring, n_jobs=outer_jobs, refit=True)
    return RandomizedSearchCV(pipe, params, n_iter=n_iter, cv=cv, scoring=scoring,
                              n_jobs=outer_jobs, random_state=RANDOM_STATE, refit=True)


# ---------------------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------------------
def regression_metrics(y_true_log, y_pred_log, prefix):
    """Metrics on the log scale (what the models optimise) and on the acre scale."""
    y_true_log = np.asarray(y_true_log, dtype=float)
    y_pred_log = np.asarray(y_pred_log, dtype=float)
    acres_true = np.expm1(y_true_log)
    acres_pred = np.expm1(np.clip(y_pred_log, 0, None))
    return {
        f"{prefix}_rmse_log": float(np.sqrt(mean_squared_error(y_true_log, y_pred_log))),
        f"{prefix}_mae_log": float(mean_absolute_error(y_true_log, y_pred_log)),
        f"{prefix}_r2_log": float(r2_score(y_true_log, y_pred_log)),
        f"{prefix}_rmse_acres": float(np.sqrt(mean_squared_error(acres_true, acres_pred))),
        f"{prefix}_mae_acres": float(mean_absolute_error(acres_true, acres_pred)),
    }


def n_output_features(fitted_pipeline):
    try:
        return int(len(fitted_pipeline.named_steps["prep"].get_feature_names_out()))
    except Exception:
        return None


# ---------------------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------------------
def reductions_for(model, requested):
    if model in LINEAR_MODELS:
        return requested
    return ["none"]


def run(tiers, models, reductions, quick, train_subsample=None):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    save_model_name = "xgboost" if HAS_XGBOOST else "random_forest"
    if "xgboost" in models and not HAS_XGBOOST:
        print("WARNING: xgboost is not installed; skipping it. Random forest is saved for SHAP.")

    metric_rows, pred_frames = [], []
    for tier in tiers:
        X_train, X_test, y_train, y_test = prep.load_tier_data(tier)
        if train_subsample and train_subsample < len(X_train):
            keep = X_train.sample(train_subsample, random_state=RANDOM_STATE).index
            X_train, y_train = X_train.loc[keep], y_train.loc[keep]
        print(f"\n=== Tier {tier}: {X_train.shape[1]} input features, "
              f"{len(X_train)} train / {len(X_test)} test rows ===")

        for model in models:
            for reduction in reductions_for(model, reductions):
                obj = build_fit_object(model, tier, reduction, quick)
                if obj is None:
                    continue
                label = f"tier{tier}/{model}/{reduction}"
                start = time.time()
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        obj.fit(X_train, y_train)
                except Exception as exc:  # one failing model should not stop the run
                    print(f"  {label}: FAILED ({type(exc).__name__}: {exc})")
                    continue
                seconds = time.time() - start

                fitted = obj.best_estimator_ if hasattr(obj, "best_estimator_") else obj
                pred_train = fitted.predict(X_train)
                pred_test = fitted.predict(X_test)
                row = {"tier": tier, "model": model, "reduction": reduction,
                       "n_train": len(X_train), "n_test": len(X_test),
                       "n_input_features": X_train.shape[1],
                       "n_output_features": n_output_features(fitted),
                       **regression_metrics(y_test, pred_test, "test"),
                       **regression_metrics(y_train, pred_train, "train"),
                       "cv_rmse_log": (float(-obj.best_score_) if hasattr(obj, "best_score_")
                                       else np.nan),
                       "best_params": (str({k.replace("model__", ""): v
                                            for k, v in obj.best_params_.items()})
                                       if hasattr(obj, "best_params_") else ""),
                       "fit_seconds": round(seconds, 1)}
                metric_rows.append(row)
                pred_frames.append(pd.DataFrame({
                    "fire_id": X_test.index, "tier": tier, "model": model,
                    "reduction": reduction, "y_true_log": y_test.to_numpy(),
                    "y_pred_log": np.asarray(pred_test, dtype=float)}))
                print(f"  {label:<34} test RMSE {row['test_rmse_log']:.3f}  "
                      f"MAE {row['test_mae_log']:.3f}  R2 {row['test_r2_log']:+.3f}  "
                      f"({seconds:.0f}s)")

                if model == save_model_name and reduction == "none":
                    joblib.dump(fitted, MODELS_DIR / f"tier{tier}_{model}_none.joblib", compress=3)

                # Save after every model so partial results survive an interruption.
                pd.DataFrame(metric_rows).round(5).to_csv(METRICS_PATH, index=False)
                pd.concat(pred_frames).to_csv(PREDICTIONS_PATH, index=False, float_format="%.5f")

    metrics = pd.DataFrame(metric_rows)
    print(f"\nSaved {METRICS_PATH.relative_to(ROOT)} ({len(metrics)} rows) and "
          f"{PREDICTIONS_PATH.relative_to(ROOT)}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--tiers", nargs="+", type=int, default=[1, 2, 3], choices=[1, 2, 3])
    parser.add_argument("--models", nargs="+", default=ALL_MODELS, choices=ALL_MODELS)
    parser.add_argument("--reductions", nargs="+", default=["none", "pca"],
                        choices=["none", "pca", "svd"],
                        help="applied to the weather block of the linear models only")
    parser.add_argument("--quick", action="store_true",
                        help="small hyperparameter grids and 3-fold CV (for testing)")
    parser.add_argument("--train-subsample", type=int, default=None,
                        help="use only this many training rows (for testing)")
    args = parser.parse_args()
    run(args.tiers, args.models, args.reductions, args.quick, args.train_subsample)
    print("Model training completed successfully.")


if __name__ == "__main__":
    main()
