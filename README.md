# cs439-wildfire-project
# Predicting Wildfire Burn Area and Socio-Economic Risk Exposure
**CS 439: Intro to Data Science — Final Project**

## Team Members
* Shreyas Rajashekhara
* Anish Jha

Individual contributions are listed in [Team contributions](#team-contributions).

## Project Overview
This project uses supervised machine learning regression to predict wildfire burn area and assess local socio-economic risk exposure. We integrate three distinct datasets:
1. **Kaggle US Wildfire Data:** Spatial coordinates, dates, ignition causes, vegetation types, and 7-, 15-, and 30-day pre-discovery weather windows.
2. **US Drought Monitor:** Weekly state-level drought severity scores.
3. **County Wildland-Urban Interface (WUI) statistics** (SILVIS Lab, University of Wisconsin-Madison, v4, 2023): county housing units and land area in intermix and interface WUI for 1990, 2000, 2010 and 2020. The workbook has no population data.

A Census 2020 county boundary file (`cb_2020_us_county_500k.zip`) is used only as a geographic lookup to place each fire in a county. It is not a predictive dataset. The pipeline downloads it to `data/external/` on first run.

## Repository Structure
- `data/raw/` — Original datasets (never modified). **Not stored in GitHub because of file size; see [Getting the raw data](#getting-the-raw-data).**
- `data/external/` — Downloaded county boundary lookup (git-ignored).
- `data/processed/` — Cleaned, merged and split data produced by the pipeline.
- `notebooks/` — Jupyter notebooks used for Exploratory Data Analysis (EDA) and early prototyping.
- `src/` — Modular Python scripts for data cleaning, feature engineering, modeling, and evaluation.
- `results/` — Saved figures, metrics tables, and model evaluation outputs.

## Getting the raw data
The three raw files must be placed in `data/raw/` with exactly these names before running anything:

| File | Source |
|---|---|
| `us_wildfires.csv` | Kaggle US Wildfire Data (FPA-FOD subset with weather windows). **TODO: add the Kaggle dataset URL.** |
| `us_drought_monitor.csv` | US Drought Monitor state statistics, weekly, 2000-2015, cumulative percent area (StatisticFormatID=1). **TODO: add the download URL or query used.** |
| `county_wui.xlsx` | SILVIS Lab county WUI summary statistics (v4, 2023). **TODO: add the URL.** |

The Census county boundary file downloads automatically. If the course staff cannot get the raw files, they can skip step 2 below only if `data/processed/` is present (see the note under "How to Run the Code").

## How to Run the Code
Tested with Python 3.13. Run every command from the project root.

1. Install required dependencies (a virtual environment is recommended):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Build the cleaned and merged data (needs the raw files and internet access for the county boundary file):
   ```bash
   python src/01_data_pipeline.py                 # default: decade WUI snapshots
   python src/01_data_pipeline.py --wui-strategy strict   # optional: stricter temporal availability
   ```
3. Build the feature tiers, train/test split and explained-variance summary:
   ```bash
   python src/02_preprocessing.py
   ```
4. Re-run the EDA notebook (writes figures to `results/figures/`):
   ```bash
   jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda_exploration.ipynb
   ```
5. Train and compare all models on the three ablation tiers (writes `results/metrics_table.csv`, `results/predictions.csv.gz` and fitted models to `results/models/`):
   ```bash
   python src/03_train_models.py            # full run (slow: tunes random forest and XGBoost)
   python src/03_train_models.py --quick    # small grids and 3-fold CV, for a fast check
   ```
6. Evaluate: ablation figure, residual plots, bootstrap confidence intervals, SHAP and the housing-exposure check (writes to `results/` and `results/figures/`):
   ```bash
   python src/04_evaluate_results.py
   ```

**Note on steps 3-6:** steps 3 onward only need the files in `data/processed/`, not the raw data. If `data/processed/` has been provided, start at step 3.

## Data Pipeline

### Outputs (`data/processed/`)
| File | Contents |
|---|---|
| `wildfires_cleaned.parquet` | All 1992-2015 fires, cleaned, with county FIPS |
| `drought_cleaned.parquet` | Weekly state drought D0-D4 (cumulative %) and DSCI, with publication date |
| `wui_cleaned.parquet` | One row per county and WUI reference year (1990-2020) |
| `wildfires_merged.parquet` | 2000-2015 fires with drought and WUI features; `in_primary_sample` flags the analysis rows |
| `feature_groups.json` | Feature lists for the three ablation tiers, and excluded columns with reasons |
| `train_test_split.json` | `fire_id`s of the 80/20 split (`random_state=42`), shared by all tiers |
| `data_quality_report.json` | Shapes, missing values, duplicates, cleaning rules, merge counts, leakage prevention, tiers |

### Key decisions
- **Target:** `burned_acres` (source `fire_size`, already in acres). Models should use `log_burned_acres = log1p(burned_acres)`.
- **Identifier:** `fire_id` is the original row index of `us_wildfires.csv`.
- **Leakage removed:** containment dates, `putout_time`, `fire_size_class`, `fire_mag` (derived from the size class) and the `*_cont` weather columns (weather up to containment).
- **Weather cleaning:** `-1` means no weather file was found. Windows where temperature, wind, humidity and precipitation are all exactly `0` had no observations. Humidity of exactly `0` is impossible. All three are set to missing. Values outside physical bounds are also set to missing. Zero precipitation and zero wind are otherwise kept.
- **Drought join:** USDM maps are valid as of Tuesday and published on Thursday. Each fire gets the most recent report published *strictly before* its discovery date (state-level backward as-of join).
- **WUI join:** fires are placed in counties with a GeoPandas point-in-polygon join. The 2000 WUI snapshot is used for 2000-2009 fires and the 2010 snapshot for 2010-2015 fires. `--wui-strategy strict` uses the last census year strictly before the fire year instead. The 2020 snapshot is never used.
- **Primary sample:** fires from 2000-2015 with both a drought and a WUI match. This covers the contiguous US. Alaska, Hawaii and Puerto Rico are excluded because the WUI workbook does not cover them.

### Ablation tiers (same rows and split for all three)
- **Tier 1:** location, remoteness, cause, state, vegetation code, cyclical month, and 7/15/30-day pre-discovery temperature, wind, humidity and precipitation.
- **Tier 2:** Tier 1 plus drought D0-D4 percentages and DSCI.
- **Tier 3:** Tier 2 plus WUI housing units, land area, housing densities and WUI shares.

`src/02_preprocessing.py` provides `load_tier_data(tier)` and `build_preprocessor(tier, reduction="none" | "pca" | "svd", n_components=4)`. The latter returns an *unfitted* scikit-learn `ColumnTransformer`: median imputation, standard scaling, one-hot encoding, and optional PCA/SVD on the weather block. Put it at the start of a `Pipeline` so it is fit only on training folds.

## Modeling and Evaluation

### Models (`src/03_train_models.py`)
| Model | Tuning |
|---|---|
| Mean baseline | none (predicts the training mean) |
| OLS | none |
| Ridge, Lasso | alpha chosen by internal cross-validation (`RidgeCV`, `LassoCV`) |
| Decision tree | grid search over depth and leaf size, 5-fold CV |
| Random forest | randomised search, 5-fold CV |
| XGBoost | randomised search, 5-fold CV (skipped if `xgboost` is not installed) |

- All models are `Pipeline(preprocessor -> model)`, so imputation, scaling, one-hot encoding and PCA are refit inside every cross-validation fold.
- The linear models are run with and without PCA on the 12 weather features. The tree models use the raw weather features.
- The same train and test rows are used for every model and tier. The test set is used once per model for the final metrics.
- Metrics (test set): RMSE, MAE and R² on the log scale, plus RMSE and MAE in acres. The mean baseline is the reference.

### Evaluation (`src/04_evaluate_results.py`)
- `results/figures/ablation_rmse.png`: test RMSE for every model and tier.
- `results/ablation_significance.csv`: paired bootstrap 95% intervals for the change in test RMSE from tier 1 to 2 and from tier 2 to 3.
- `results/figures/pred_vs_actual_by_tier.png`: predicted vs actual and residual plots.
- `results/figures/shap_*.png` and `results/shap_importance_by_feature.csv`: SHAP importance for the tier-3 tree model.
- `results/risk_exposure_summary.json`: whether predicted burn size improves the ranking of fires by potential housing exposure. Exposure is a crude proxy (burned area times county-average housing density), not a damage estimate.
- `results/evaluation_summary.json`: headline numbers.

The model used for the residual plots, bootstrap, SHAP and exposure check is chosen by internal cross-validation error on tier 3, not by test error.

## Results
**TODO: paste the final metrics table (`results/metrics_table.csv`) and the main findings here after running steps 5-6.**

## Limitations
- The 80/20 split is random. Fires close in space and time can land in both train and test, which can make test scores optimistic.
- The target is heavily right-skewed and the data contain only fires of 0.26 acres or more.
- The WUI workbook has no population data, so exposure is measured in housing units only.
- County housing density is a county average, not the housing near each fire.
- Weather comes from the nearest station, and station distance varies.

## Team contributions
**TODO: each member adds a short summary of what they did, plus links to the main commits or pull requests.**

| Member | Contributions |
|---|---|
| Shreyas Rajashekhara | TODO |
| Anish Jha | TODO |
