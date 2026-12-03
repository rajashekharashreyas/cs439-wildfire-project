# cs439-wildfire-project
# Predicting Wildfire Burn Area and Socio-Economic Risk Exposure
**CS 439: Intro to Data Science — Final Project**

## Team Members
* Shreyas Rajashekhara
* Anish Jha

## Project Overview
This project uses supervised machine learning regression to predict wildfire burn area and assess local socio-economic risk exposure. We integrate three distinct datasets:
1. **Kaggle US Wildfire Data:** Spatial coordinates, dates, ignition causes, vegetation types, and 7-, 15-, and 30-day pre-discovery weather windows.
2. **US Drought Monitor:** Weekly state-level drought severity scores.
3. **County Wildland-Urban Interface (WUI) statistics** (SILVIS Lab, University of Wisconsin-Madison, v4, 2023): county housing units and land area in intermix and interface WUI for 1990, 2000, 2010 and 2020. The workbook has no population data.

A Census 2020 county boundary file (`cb_2020_us_county_500k.zip`) is used only as a geographic lookup to place each fire in a county. It is not a predictive dataset. The pipeline downloads it to `data/external/` on first run.

## Repository Structure
- `data/raw/` — Original datasets (never modified).
- `data/external/` — Downloaded county boundary lookup (git-ignored).
- `data/processed/` — Cleaned, merged and split data produced by the pipeline.
- `notebooks/` — Jupyter notebooks used for Exploratory Data Analysis (EDA) and early prototyping.
- `src/` — Modular Python scripts for data cleaning, feature engineering, modeling, and evaluation.
- `results/` — Saved figures, metrics tables, and model evaluation outputs.

## How to Run the Code
1. Install required dependencies (a virtual environment is recommended):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Build the cleaned and merged data (from the project root):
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
