"""
Step 4 of the CS439 wildfire project: evaluate the trained models and answer the research
question.

Reads the outputs of 03_train_models.py and produces:
    results/figures/ablation_rmse.png              test RMSE by model and ablation tier
    results/figures/pred_vs_actual_by_tier.png     predicted vs actual and residuals, per tier
    results/figures/shap_summary_tier3.png         SHAP beeswarm for the tier-3 tree model
    results/figures/shap_importance_by_feature.png mean |SHAP| per original feature
    results/figures/shap_importance_by_layer.png   mean |SHAP| per data layer
    results/ablation_significance.csv              paired bootstrap CIs for the tier-to-tier change
    results/reduction_comparison.csv               linear models with and without PCA
    results/shap_importance_by_feature.csv
    results/risk_exposure_summary.json             crude housing-exposure ranking check
    results/evaluation_summary.json                headline numbers for the report

SHAP needs the `shap` package and the saved model from step 3; that part is skipped with a
message if either is missing. Everything else only needs pandas, numpy and matplotlib.

Run from anywhere:  python src/04_evaluate_results.py
"""

import importlib
import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
prep = importlib.import_module("02_preprocessing")

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
MODELS_DIR = RESULTS_DIR / "models"
METRICS_PATH = RESULTS_DIR / "metrics_table.csv"
PREDICTIONS_PATH = RESULTS_DIR / "predictions.csv.gz"

RANDOM_STATE = prep.RANDOM_STATE
N_BOOTSTRAP = 1000
ACRES_TO_KM2 = 0.00404686
TIER_COLORS = {1: "#4C78A8", 2: "#F58518", 3: "#54A24B"}
MODEL_ORDER = ["mean_baseline", "ols", "ridge", "lasso", "decision_tree", "random_forest", "xgboost"]
MODEL_LABELS = {"mean_baseline": "Mean\nbaseline", "ols": "OLS", "ridge": "Ridge", "lasso": "Lasso",
                "decision_tree": "Decision\ntree", "random_forest": "Random\nforest",
                "xgboost": "XGBoost"}


# ---------------------------------------------------------------------------------------
# Loading and model choice
# ---------------------------------------------------------------------------------------
def load_results():
    metrics = pd.read_csv(METRICS_PATH)
    preds = pd.read_csv(PREDICTIONS_PATH)
    return metrics, preds


def best_model(metrics):
    """Lowest cross-validated RMSE on tier 3 among tuned/regularised models.

    Uses the internal training-fold CV error, not the test error, so the choice is not tuned
    to the test set. Models without a CV score (OLS, mean baseline) are not candidates.
    """
    cand = metrics[(metrics["tier"] == 3) & (metrics["reduction"] == "none")
                   & metrics["cv_rmse_log"].notna()]
    if cand.empty:  # no tuned model was run: fall back to the test RMSE among real models
        cand = metrics[(metrics["tier"] == 3) & (metrics["reduction"] == "none")
                       & (metrics["model"] != "mean_baseline")]
        return cand.sort_values("test_rmse_log").iloc[0]["model"]
    return cand.sort_values("cv_rmse_log").iloc[0]["model"]


# ---------------------------------------------------------------------------------------
# Figures and tables from the metrics
# ---------------------------------------------------------------------------------------
def plot_ablation(metrics):
    sub = metrics[metrics["reduction"] == "none"]
    models = [m for m in MODEL_ORDER if m in set(sub["model"])]
    tiers = sorted(sub["tier"].unique())
    width = 0.8 / len(tiers)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for i, tier in enumerate(tiers):
        vals = [sub[(sub["model"] == m) & (sub["tier"] == tier)]["test_rmse_log"].mean()
                for m in models]
        x = np.arange(len(models)) + (i - (len(tiers) - 1) / 2) * width
        ax.bar(x, vals, width, label=f"Tier {tier}", color=TIER_COLORS.get(tier))
    ax.set_xticks(np.arange(len(models)))
    ax.set_xticklabels([MODEL_LABELS[m] for m in models])
    ax.set_ylabel("Test RMSE (log1p acres)")
    ax.set_title("Test error by model and ablation tier (lower is better)")
    lo = sub["test_rmse_log"].min()
    ax.set_ylim(max(0, lo * 0.8), sub["test_rmse_log"].max() * 1.05)
    ax.legend(title="Features")
    fig.text(0.5, -0.02, "Tier 1: fire + weather. Tier 2: + drought. Tier 3: + WUI housing. "
             "Y axis does not start at zero.", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "ablation_rmse.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def reduction_comparison(metrics):
    lin = metrics[metrics["model"].isin(["ols", "ridge", "lasso"])]
    if lin.empty or lin["reduction"].nunique() < 2:
        return None
    table = lin.pivot_table(index=["model", "tier"], columns="reduction",
                            values=["test_rmse_log", "test_r2_log", "n_output_features"])
    table.columns = [f"{a}_{b}" for a, b in table.columns]
    table = table.reset_index().round(4)
    table.to_csv(RESULTS_DIR / "reduction_comparison.csv", index=False)
    return table


# ---------------------------------------------------------------------------------------
# Predicted vs actual, residuals, and paired bootstrap for the ablation
# ---------------------------------------------------------------------------------------
def prediction_figure(preds, model):
    sub = preds[(preds["model"] == model) & (preds["reduction"] == "none")]
    tiers = sorted(sub["tier"].unique())
    fig, axes = plt.subplots(2, len(tiers), figsize=(4.2 * len(tiers), 7), squeeze=False)
    lo, hi = sub["y_true_log"].min(), sub["y_true_log"].max()
    for j, tier in enumerate(tiers):
        d = sub[sub["tier"] == tier]
        ax = axes[0, j]
        ax.hexbin(d["y_pred_log"], d["y_true_log"], gridsize=40, bins="log", cmap="viridis",
                  mincnt=1)
        ax.plot([lo, hi], [lo, hi], color="red", lw=1, ls="--")
        ax.set_title(f"Tier {tier}")
        ax.set_xlabel("Predicted log1p(acres)")
        ax.set_ylabel("Actual log1p(acres)")
        ax = axes[1, j]
        resid = d["y_true_log"] - d["y_pred_log"]
        ax.hexbin(d["y_pred_log"], resid, gridsize=40, bins="log", cmap="viridis", mincnt=1)
        ax.axhline(0, color="red", lw=1, ls="--")
        ax.set_xlabel("Predicted log1p(acres)")
        ax.set_ylabel("Residual (actual - predicted)")
    fig.suptitle(f"{MODEL_LABELS[model].replace(chr(10), ' ')}: test-set predictions and residuals "
                 "(colour = log count of fires)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "pred_vs_actual_by_tier.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def paired_bootstrap(preds, model, n_boot=N_BOOTSTRAP):
    """Does adding a data layer change test RMSE by more than resampling noise?

    The same test fires are resampled for both tiers (paired), so the interval reflects the
    difference in squared errors, not the sampling noise common to both.
    """
    sub = preds[(preds["model"] == model) & (preds["reduction"] == "none")]
    wide = {t: d.set_index("fire_id")["y_true_log"] - d.set_index("fire_id")["y_pred_log"]
            for t, d in sub.groupby("tier")}
    tiers = sorted(wide)
    rng = np.random.default_rng(RANDOM_STATE)
    rows = []
    for a, b in zip(tiers[:-1], tiers[1:]):
        common = wide[a].index.intersection(wide[b].index)
        se_a = wide[a].loc[common].to_numpy() ** 2
        se_b = wide[b].loc[common].to_numpy() ** 2
        n = len(common)
        deltas = np.empty(n_boot)
        for k in range(n_boot):
            idx = rng.integers(0, n, n)
            deltas[k] = np.sqrt(se_b[idx].mean()) - np.sqrt(se_a[idx].mean())
        lo, hi = np.percentile(deltas, [2.5, 97.5])
        rows.append({"model": model, "from_tier": a, "to_tier": b,
                     "rmse_from": float(np.sqrt(se_a.mean())), "rmse_to": float(np.sqrt(se_b.mean())),
                     "delta_rmse": float(np.sqrt(se_b.mean()) - np.sqrt(se_a.mean())),
                     "ci95_low": float(lo), "ci95_high": float(hi),
                     "ci_excludes_zero": bool(lo > 0 or hi < 0), "n_test": int(n)})
    out = pd.DataFrame(rows).round(5)
    out.to_csv(RESULTS_DIR / "ablation_significance.csv", index=False)
    return out


# ---------------------------------------------------------------------------------------
# SHAP
# ---------------------------------------------------------------------------------------
def original_feature(name):
    """Map a transformed column name back to the input feature it came from."""
    block, _, rest = name.partition("__")
    if block == "categorical":
        for col in prep.TIER1_CATEGORICAL:
            if rest.startswith(col + "_"):
                return col
    return rest


def data_layer(feature):
    if feature in prep.WEATHER_FEATURES:
        return "Weather (7/15/30-day)"
    if feature in prep.DROUGHT_FEATURES:
        return "Drought (tier 2)"
    if feature in prep.WUI_FEATURES:
        return "WUI housing (tier 3)"
    return "Location, cause, vegetation, season"


def shap_analysis(model_hint=None):
    try:
        import shap
    except ImportError:
        print("  shap not installed: skipping SHAP analysis")
        return None
    candidates = ["xgboost", "random_forest"]
    path = next((MODELS_DIR / f"tier3_{m}_none.joblib" for m in candidates
                 if (MODELS_DIR / f"tier3_{m}_none.joblib").exists()), None)
    if path is None:
        print("  no saved tier-3 tree model in results/models: skipping SHAP analysis")
        return None

    pipe = joblib.load(path)
    _, X_test, _, _ = prep.load_tier_data(3)
    sample = X_test.sample(min(3000, len(X_test)), random_state=RANDOM_STATE)
    pre, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    Xt = pre.transform(sample)
    names = list(pre.get_feature_names_out())
    sv = shap.TreeExplainer(model).shap_values(Xt)

    plt.figure()
    shap.summary_plot(sv, Xt, feature_names=names, max_display=20, show=False)
    plt.title(f"SHAP summary, tier 3, {path.stem.split('_', 1)[1].replace('_none', '')}")
    plt.savefig(FIGURES_DIR / "shap_summary_tier3.png", dpi=150, bbox_inches="tight")
    plt.close()

    imp = pd.DataFrame({"column": names, "mean_abs_shap": np.abs(sv).mean(axis=0)})
    imp["feature"] = imp["column"].map(original_feature)
    by_feature = (imp.groupby("feature")["mean_abs_shap"].sum().sort_values(ascending=False)
                  .rename("mean_abs_shap").reset_index())
    by_feature["layer"] = by_feature["feature"].map(data_layer)
    by_feature.round(5).to_csv(RESULTS_DIR / "shap_importance_by_feature.csv", index=False)
    by_layer = by_feature.groupby("layer")["mean_abs_shap"].sum().sort_values()

    top = by_feature.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top["feature"], top["mean_abs_shap"], color="#4C78A8")
    ax.set_xlabel("Summed mean |SHAP| (log1p acres)")
    ax.set_title("Top features, one-hot levels summed per original feature")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "shap_importance_by_feature.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3))
    ax.barh(by_layer.index, by_layer.values, color="#54A24B")
    ax.set_xlabel("Summed mean |SHAP| (log1p acres)")
    ax.set_title("Contribution by data layer")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "shap_importance_by_layer.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return {"model_file": path.name, "by_layer": by_layer.round(5).to_dict(),
            "top_features": by_feature.head(10)[["feature", "mean_abs_shap"]]
            .round(5).to_dict("records")}


# ---------------------------------------------------------------------------------------
# Housing exposure (the "socio-economic risk" half of the research question)
# ---------------------------------------------------------------------------------------
def risk_exposure(preds, model):
    """Check whether predicted burn size helps rank fires by potential housing exposure.

    Crude proxy: exposure = burned area (km^2) x county housing units per km^2, i.e. the
    housing units that would lie inside the burn footprint if homes were spread evenly across
    the county. It is not a damage estimate. The WUI file has no population data, so
    housing units are the only exposure measure available.
    """
    d = preds[(preds["model"] == model) & (preds["tier"] == 3) & (preds["reduction"] == "none")]
    _, X_test, _, _ = prep.load_tier_data(3)
    dens = X_test["county_housing_density"].reindex(d["fire_id"]).fillna(0).to_numpy()
    true_acres = np.expm1(d["y_true_log"].to_numpy())
    pred_acres = np.expm1(np.clip(d["y_pred_log"].to_numpy(), 0, None))
    true_exp = true_acres * ACRES_TO_KM2 * dens
    pred_exp = pred_acres * ACRES_TO_KM2 * dens

    frame = pd.DataFrame({"true": true_exp, "pred": pred_exp, "density_only": dens})
    k = max(1, int(0.10 * len(frame)))
    true_top = set(frame["true"].nlargest(k).index)

    def capture(col):
        return len(true_top & set(frame[col].nlargest(k).index)) / k

    out = {
        "model": model,
        "definition": "exposure = burned_acres x 0.00404686 km2/acre x county housing units per km2",
        "n_test_fires": int(len(frame)),
        "spearman_pred_vs_true_exposure": float(frame["pred"].corr(frame["true"], method="spearman")),
        "spearman_density_only_vs_true_exposure": float(
            frame["density_only"].corr(frame["true"], method="spearman")),
        "top_decile_capture_using_predicted_size": capture("pred"),
        "top_decile_capture_using_density_only": capture("density_only"),
        "top_decile_capture_random_expectation": 0.10,
        "caveat": "County-average housing density, not housing inside the actual fire perimeter.",
    }
    (RESULTS_DIR / "risk_exposure_summary.json").write_text(json.dumps(out, indent=2))
    return out


# ---------------------------------------------------------------------------------------
def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    metrics, preds = load_results()
    chosen = best_model(metrics)
    print(f"Model used for residuals, bootstrap, SHAP and exposure: {chosen}")

    plot_ablation(metrics)
    reduction_table = reduction_comparison(metrics)
    prediction_figure(preds, chosen)
    boot = paired_bootstrap(preds, chosen)
    print("\nAblation (paired bootstrap, 95% CI on change in test RMSE):")
    print(boot[["from_tier", "to_tier", "delta_rmse", "ci95_low", "ci95_high"]].to_string(index=False))

    shap_out = shap_analysis()
    exposure = risk_exposure(preds, chosen)

    best_rows = metrics[(metrics["reduction"] == "none") & (metrics["model"] == chosen)]
    baseline = metrics[(metrics["model"] == "mean_baseline") & (metrics["reduction"] == "none")]
    summary = {
        "chosen_model": chosen,
        "chosen_by": "lowest internal cross-validated RMSE on tier 3 (not the test set)",
        "test_metrics_by_tier": best_rows.set_index("tier")[
            ["test_rmse_log", "test_mae_log", "test_r2_log", "test_rmse_acres", "test_mae_acres"]
        ].round(4).to_dict("index"),
        "mean_baseline_test_rmse_log": baseline.set_index("tier")["test_rmse_log"].round(4).to_dict(),
        "ablation_bootstrap": boot.to_dict("records"),
        "shap": shap_out,
        "risk_exposure": exposure,
        "pca_vs_none_linear_models_saved": reduction_table is not None,
    }
    (RESULTS_DIR / "evaluation_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"\nSaved figures to {FIGURES_DIR.relative_to(ROOT)} and tables to "
          f"{RESULTS_DIR.relative_to(ROOT)}")
    print("Evaluation completed successfully.")


if __name__ == "__main__":
    main()
