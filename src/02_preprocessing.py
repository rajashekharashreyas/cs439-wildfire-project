"""
Step 2 of the CS439 wildfire project: feature engineering, ablation tiers, train/test split
and reusable (unfitted) scikit-learn preprocessing pipelines.

No models are trained here. Reuse from other scripts or notebooks with:

    import importlib
    prep = importlib.import_module("02_preprocessing")   # with src/ on sys.path
    X_train, X_test, y_train, y_test = prep.load_tier_data(tier=3)
    preprocessor = prep.build_preprocessor(tier=3, reduction="pca", n_components=4)
    # Put `preprocessor` first in a Pipeline so it is refit inside every CV fold.

Outputs:
    data/processed/feature_groups.json
    data/processed/train_test_split.json
    data/processed/data_quality_report.json   (adds a "preprocessing" section)
    results/figures/weather_explained_variance.png

Run from anywhere:  python src/02_preprocessing.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
FIGURES_DIR = ROOT / "results" / "figures"
MERGED_PATH = PROCESSED_DIR / "wildfires_merged.parquet"
FEATURE_GROUPS_PATH = PROCESSED_DIR / "feature_groups.json"
SPLIT_PATH = PROCESSED_DIR / "train_test_split.json"
REPORT_PATH = PROCESSED_DIR / "data_quality_report.json"

RANDOM_STATE = 42
TEST_SIZE = 0.2
DEFAULT_N_COMPONENTS = 4
REDUCTIONS = ("none", "pca", "svd")

ID_COLUMN = "fire_id"
TARGET = "log_burned_acres"
TARGET_ORIGINAL = "burned_acres"

# ---------------------------------------------------------------------------------------
# Feature groups
# ---------------------------------------------------------------------------------------
# The 12 overlapping pre-discovery weather windows; the only block PCA/SVD is applied to.
WEATHER_FEATURES = [f"{v}_{w}" for v in ("temp", "wind", "hum", "prec")
                    for w in ("pre_7", "pre_15", "pre_30")]
TIER1_CONTINUOUS = ["latitude", "longitude", "remoteness"]
CYCLICAL_FEATURES = ["month_sin", "month_cos"]
TIER1_CATEGORICAL = ["cause", "state", "vegetation_code"]
DROUGHT_FEATURES = ["drought_d0_pct", "drought_d1_pct", "drought_d2_pct",
                    "drought_d3_pct", "drought_d4_pct", "drought_dsci"]
WUI_FEATURES = ["intermix_housing_units", "interface_housing_units", "total_wui_housing_units",
                "total_housing_units", "intermix_area_km2", "interface_area_km2",
                "total_wui_area_km2", "total_area_km2", "wui_housing_density",
                "county_housing_density", "pct_housing_in_wui", "pct_area_wui"]

# Columns in the merged file that are never features, and why.
EXCLUDED_COLUMNS = {
    "burned_acres": "target (original scale, kept for evaluation)",
    "log_burned_acres": "target (log1p scale)",
    "fire_id": "identifier",
    "fire_name": "free-text identifier, 47% missing",
    "discovery_date": "raw date; represented by month_sin/month_cos",
    "discovery_datetime": "raw timestamp, 48% missing",
    "discovery_year": "not used, to avoid learning year-specific artefacts",
    "discovery_month": "represented cyclically by month_sin/month_cos",
    "weather_data_found": "data-availability flag (weather missingness is imputed)",
    "weather_station_distance_m": "weather-data quality metadata, not a fire or weather attribute",
    "county_fips": "high-cardinality join key; county is described by the WUI features",
    "county_fips_state": "join metadata",
    "county_name": "join metadata",
    "county_match_method": "join metadata",
    "county_state_mismatch": "join metadata",
    "drought_map_date": "join metadata",
    "drought_release_date": "join metadata",
    "drought_report_age_days": "join metadata (always 3-9 days by construction)",
    "wui_reference_year": "join metadata",
    "in_primary_sample": "sample flag",
}


def feature_groups(tier):
    """Feature lists for an ablation tier (1, 2 or 3)."""
    if tier not in (1, 2, 3):
        raise ValueError("tier must be 1, 2 or 3")
    continuous = list(TIER1_CONTINUOUS)
    if tier >= 2:
        continuous += DROUGHT_FEATURES
    if tier >= 3:
        continuous += WUI_FEATURES
    return {
        "weather": list(WEATHER_FEATURES),
        "continuous": continuous,
        "cyclical": list(CYCLICAL_FEATURES),
        "categorical": list(TIER1_CATEGORICAL),
    }


def all_features(tier):
    return [c for cols in feature_groups(tier).values() for c in cols]


# ---------------------------------------------------------------------------------------
# Data loading and feature engineering
# ---------------------------------------------------------------------------------------
def add_engineered_features(df):
    df = df.copy()
    df[TARGET] = np.log1p(df[TARGET_ORIGINAL])
    month = df["discovery_date"].dt.month
    df["discovery_month"] = month
    df["month_sin"] = np.sin(2 * np.pi * month / 12)
    df["month_cos"] = np.cos(2 * np.pi * month / 12)
    # Vegetation is a land-cover code, so it is treated as a category, not a number.
    df["vegetation_code"] = df["vegetation_code"].astype("Int64").astype(str).replace("<NA>", np.nan)
    df["vegetation_code"] = df["vegetation_code"].astype(object)
    return df


def load_primary_sample():
    """Merged wildfires restricted to the primary analysis sample, with engineered features."""
    df = pd.read_parquet(MERGED_PATH)
    df = df[df["in_primary_sample"]].copy()
    return add_engineered_features(df).sort_values(ID_COLUMN).reset_index(drop=True)


def make_split(df):
    """One reproducible 80/20 split by fire_id, shared by every tier."""
    train_ids, test_ids = train_test_split(
        df[ID_COLUMN].to_numpy(), test_size=TEST_SIZE, random_state=RANDOM_STATE, shuffle=True)
    return sorted(train_ids.tolist()), sorted(test_ids.tolist())


def load_split():
    split = json.loads(SPLIT_PATH.read_text())
    return split["train_fire_ids"], split["test_fire_ids"]


def load_tier_data(tier, target=TARGET):
    """Raw (untransformed) features and target for one tier, using the saved split.

    Returns X_train, X_test, y_train, y_test. Index is fire_id. The rows are identical for
    every tier; only the columns differ.
    """
    df = load_primary_sample().set_index(ID_COLUMN)
    train_ids, test_ids = load_split()
    cols = all_features(tier)
    return (df.loc[train_ids, cols], df.loc[test_ids, cols],
            df.loc[train_ids, target], df.loc[test_ids, target])


# ---------------------------------------------------------------------------------------
# Preprocessing pipelines
# ---------------------------------------------------------------------------------------
def weather_pipeline(reduction="none", n_components=DEFAULT_N_COMPONENTS):
    """Impute -> standardize -> optional PCA / truncated SVD for the weather block."""
    steps = [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    if reduction == "pca":
        steps.append(("reduce", PCA(n_components=n_components, random_state=RANDOM_STATE)))
    elif reduction == "svd":
        steps.append(("reduce", TruncatedSVD(n_components=n_components, random_state=RANDOM_STATE)))
    elif reduction != "none":
        raise ValueError(f"reduction must be one of {REDUCTIONS}")
    return Pipeline(steps)


def build_preprocessor(tier, reduction="none", n_components=DEFAULT_N_COMPONENTS):
    """Unfitted ColumnTransformer for a tier. Fit it on training data only."""
    groups = feature_groups(tier)
    return ColumnTransformer(
        transformers=[
            ("weather", weather_pipeline(reduction, n_components), groups["weather"]),
            ("continuous", Pipeline([("impute", SimpleImputer(strategy="median")),
                                     ("scale", StandardScaler())]), groups["continuous"]),
            # sin/cos are already on [-1, 1]; they are never missing, imputer is a safeguard.
            ("cyclical", SimpleImputer(strategy="median"), groups["cyclical"]),
            ("categorical", Pipeline([
                ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]), groups["categorical"]),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


# ---------------------------------------------------------------------------------------
# Explained variance (weather block, training data only)
# ---------------------------------------------------------------------------------------
def weather_explained_variance(X_train):
    """Explained-variance ratios of PCA and truncated SVD on the standardized weather block."""
    base = weather_pipeline("none").fit_transform(X_train[WEATHER_FEATURES])
    k = len(WEATHER_FEATURES)
    pca = PCA(n_components=k, random_state=RANDOM_STATE).fit(base)
    svd = TruncatedSVD(n_components=k - 1, random_state=RANDOM_STATE).fit(base)
    return {
        "pca": pca.explained_variance_ratio_.round(5).tolist(),
        "svd": svd.explained_variance_ratio_.round(5).tolist(),
        "pca_loadings_first4": pd.DataFrame(
            pca.components_[:4].T, index=WEATHER_FEATURES,
            columns=[f"PC{i + 1}" for i in range(4)]).round(3).to_dict(),
    }


def plot_explained_variance(ev, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, key, title in [(axes[0], "pca", "PCA"), (axes[1], "svd", "Truncated SVD")]:
        ratios = np.array(ev[key])
        x = np.arange(1, len(ratios) + 1)
        ax.bar(x, ratios, color="#4C78A8", label="per component")
        ax.plot(x, ratios.cumsum(), marker="o", color="#E45756", label="cumulative")
        ax.axhline(0.9, color="grey", ls="--", lw=1)
        ax.set_title(f"{title}: 12 pre-discovery weather features")
        ax.set_xlabel("Component")
        ax.set_xticks(x)
    axes[0].set_ylabel("Explained variance ratio")
    axes[0].legend(loc="center right")
    fig.text(0.5, -0.02, "Fit on the standardized, median-imputed training set only. "
             "Dashed line: 90%.", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------------------
def validate(df, train_ids, test_ids):
    checks = {}
    ids = set(df[ID_COLUMN])
    checks["train_test_disjoint"] = not (set(train_ids) & set(test_ids))
    checks["train_test_cover_sample"] = set(train_ids) | set(test_ids) == ids
    checks["fire_id_unique"] = bool(df[ID_COLUMN].is_unique)
    forbidden = {TARGET, TARGET_ORIGINAL, "fire_size_class", "fire_mag", "putout_time",
                 "cont_clean_date", "cont_date_final"} | {f"{v}_cont" for v in ("temp", "wind", "hum", "prec")}
    for tier in (1, 2, 3):
        feats = all_features(tier)
        checks[f"tier{tier}_no_leakage_or_target"] = not (set(feats) & forbidden)
        checks[f"tier{tier}_columns_exist"] = set(feats) <= set(df.columns)
        checks[f"tier{tier}_no_excluded_columns"] = not (set(feats) & set(EXCLUDED_COLUMNS))
    checks["tiers_nested"] = set(all_features(1)) < set(all_features(2)) < set(all_features(3))
    checks["target_finite"] = bool(np.isfinite(df[TARGET]).all())
    failed = [k for k, v in checks.items() if not v]
    if failed:
        raise AssertionError(f"validation failed: {failed}")
    return checks


def fit_check(df, train_ids, test_ids):
    """Fit every tier x reduction on training rows only; confirm output shapes, no NaNs."""
    d = df.set_index(ID_COLUMN)
    out = {}
    for tier in (1, 2, 3):
        cols = all_features(tier)
        for red in REDUCTIONS:
            prep = build_preprocessor(tier, red)
            Xtr = prep.fit_transform(d.loc[train_ids, cols])
            Xte = prep.transform(d.loc[test_ids, cols])
            assert not np.isnan(Xtr).any() and not np.isnan(Xte).any()
            assert Xtr.shape[1] == Xte.shape[1]
            out[f"tier{tier}_{red}"] = {"n_output_features": int(Xtr.shape[1])}
    return out


# ---------------------------------------------------------------------------------------
def run_preprocessing():
    if FIGURES_DIR.exists() and not FIGURES_DIR.is_dir():
        raise RuntimeError(f"{FIGURES_DIR} exists but is a file, not a directory")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = load_primary_sample()
    train_ids, test_ids = make_split(df)
    checks = validate(df, train_ids, test_ids)
    print(f"Primary sample: {len(df)} fires -> train {len(train_ids)}, test {len(test_ids)}")

    SPLIT_PATH.write_text(json.dumps({
        "random_state": RANDOM_STATE, "test_size": TEST_SIZE, "id_column": ID_COLUMN,
        "n_train": len(train_ids), "n_test": len(test_ids),
        "note": "identical rows and assignment for all three tiers",
        "train_fire_ids": train_ids, "test_fire_ids": test_ids,
    }))

    tiers = {f"tier{t}": {"groups": feature_groups(t), "features": all_features(t),
                          "n_input_features": len(all_features(t))} for t in (1, 2, 3)}
    tiers["tier1"]["description"] = "wildfire characteristics, location, season and pre-discovery weather"
    tiers["tier2"]["description"] = "tier 1 + US Drought Monitor state drought severity (last report published before discovery)"
    tiers["tier3"]["description"] = "tier 2 + county WUI housing and land-area features (no population data available)"
    FEATURE_GROUPS_PATH.write_text(json.dumps({
        "target": TARGET, "target_original": TARGET_ORIGINAL,
        "target_definition": "log_burned_acres = np.log1p(burned_acres)", "id_column": ID_COLUMN,
        "dimensionality_reduction": {
            "options": list(REDUCTIONS), "applied_to": "weather group only",
            "default_n_components": DEFAULT_N_COMPONENTS},
        **tiers, "excluded_columns": EXCLUDED_COLUMNS,
    }, indent=2))

    train = df.set_index(ID_COLUMN).loc[train_ids]
    ev = weather_explained_variance(train)
    fig_path = FIGURES_DIR / "weather_explained_variance.png"
    plot_explained_variance(ev, fig_path)
    shapes = fit_check(df, train_ids, test_ids)

    cum = np.cumsum(ev["pca"])
    report = json.loads(REPORT_PATH.read_text())
    report["preprocessing"] = {
        "generated_by": "src/02_preprocessing.py",
        "primary_sample_rows": len(df),
        "n_train": len(train_ids), "n_test": len(test_ids),
        "split": f"random 80/20, random_state={RANDOM_STATE}, by fire_id; same rows for all tiers",
        "target": "log_burned_acres = log1p(burned_acres); burned_acres kept for evaluation",
        "target_summary_train": train[TARGET_ORIGINAL].describe().round(3).to_dict(),
        "feature_tiers": {k: {"n_input_features": v["n_input_features"], "features": v["features"]}
                          for k, v in tiers.items()},
        "transformations": {
            "weather": "median impute -> StandardScaler -> none | PCA | TruncatedSVD",
            "continuous": "median impute -> StandardScaler",
            "cyclical": "month_sin, month_cos (median impute safeguard, no scaling)",
            "categorical": "constant 'Missing' impute -> OneHotEncoder(handle_unknown='ignore')",
            "fit_on": "training rows only; build_preprocessor() returns an unfitted transformer "
                      "for reuse inside CV folds",
        },
        "output_feature_counts": shapes,
        "weather_explained_variance": {
            "pca_ratio": ev["pca"], "svd_ratio": ev["svd"],
            "pca_cumulative": cum.round(4).tolist(),
            "pca_components_for_80pct": int(np.searchsorted(cum, 0.80) + 1),
            "pca_components_for_90pct": int(np.searchsorted(cum, 0.90) + 1),
            "pca_loadings_first4": ev["pca_loadings_first4"],
            "note": "data are standardized (centered) before SVD, so truncated SVD and PCA "
                    "give nearly identical components here",
            "figure": str(fig_path.relative_to(ROOT)),
        },
        "train_missing_pct_before_imputation": {
            c: round(float(v), 3) for c, v in (train[all_features(3)].isna().mean() * 100).items() if v > 0},
        "validation_checks": checks,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, default=str))
    print(f"Saved {FEATURE_GROUPS_PATH.relative_to(ROOT)}, {SPLIT_PATH.relative_to(ROOT)}, "
          f"{fig_path.relative_to(ROOT)}; updated {REPORT_PATH.relative_to(ROOT)}")
    print("PCA cumulative explained variance:", cum.round(3).tolist())
    print("Output feature counts:", {k: v["n_output_features"] for k, v in shapes.items()})
    print("Preprocessing completed successfully.")


if __name__ == "__main__":
    run_preprocessing()
