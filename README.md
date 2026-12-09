# Predicting Wildfire Burn Area and Socio-Economic Risk Exposure

**CS 439: Intro to Data Science, Final Project** · Shreyas Rajashekhara and Anish Jha

We predict how large a US wildfire will become (log of burned acres) from information available when it
is discovered. Three datasets are combined: Kaggle wildfire records with pre-discovery weather, the US
Drought Monitor, and county wildland-urban interface (WUI) housing statistics. We compare seven models,
test whether drought and housing data add accuracy, check robustness on unseen years and states, and
test whether predicted burn size helps rank fires by potential housing exposure.

**Main findings** (37,226 fires, contiguous US, 2000-2015):
- XGBoost explains 73% of the variance in log burned area (R² 0.731, RMSE 1.32 vs 2.54 for a mean baseline); linear models reach about 0.36.
- Drought and housing data add no measurable accuracy (paired bootstrap 95% intervals include zero).
- Accuracy holds on future years (R² 0.73 when trained on 2000-2012 and tested on 2013-2015) but falls to 0.56 on unseen states, and to 0.31 when location features are hidden.

---

## 1. Setup (about 5 minutes)

Tested with **Python 3.13** on macOS. Run every command from the project root.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**macOS only:** XGBoost needs the OpenMP library. If `import xgboost` fails with
`libxgboost.dylib could not be loaded`, run `brew install libomp`.

No API keys are needed. All raw data is included in `data/raw/`. The only download is the Census county
boundary file, which step 1 fetches automatically (internet access needed once).

## 2. Running the project

All outputs used in the report are **already in the repository** (`data/processed/` and `results/`),
so each step can be run on its own. Run the steps in order to reproduce everything from the raw data.

| Step | Command | Time | Writes |
|---|---|---|---|
| 1. Clean and merge the three datasets | `python src/01_data_pipeline.py` | ~10 s | `data/processed/*.parquet`, `data_quality_report.json` |
| 2. Feature tiers, train/test split, PCA | `python src/02_preprocessing.py` | ~5 s | `data/processed/feature_groups.json`, `train_test_split.json` |
| 3. Exploratory analysis | `jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda_exploration.ipynb` | ~15 s | EDA figures in `results/figures/` |
| 4. Train all models (30 runs) | `python src/03_train_models.py` | **~35 min** | `results/metrics_table.csv`, `predictions.csv.gz`, `results/models/` |
| 5. Evaluation, bootstrap, SHAP, exposure | `python src/04_evaluate_results.py` | ~1 min | `results/*.csv`, `*.json`, result figures |
| 6. Hold-out experiments (years, states, location hidden) | `jupyter nbconvert --to notebook --execute --inplace notebooks/02_model_experimentation.ipynb` | 1-15 min | `results/holdout_results.csv`, `holdout_comparison.png` |

Step 5 needs the fitted models from step 4, and step 6 reads the tuned hyperparameters from step 4, so
run them after it.

**Reproducibility.** Steps 1-3 rebuild `data/processed/` byte-for-byte (fixed seed `random_state=42`).
The model results (steps 4-6) are deterministic on a given machine, but XGBoost and random forest can
give slightly different numbers on another computer or library version. In our tests, test R² on the
random and year splits changed by about 0.003 or less and the unseen-state R² by up to 0.02 per tier; no
conclusion changed. The numbers in the report are the files shipped in `results/`.

**Fast check of the modelling code (about 1 minute).** Step 4 overwrites the results shipped with the
project, so back them up first:

```bash
cp -r results results_backup
python src/03_train_models.py --quick --train-subsample 5000   # small grids, 3-fold CV, 5,000 rows
python src/04_evaluate_results.py
rm -rf results && mv results_backup results                     # restore the original results
```

The quick run gives lower scores than the full run (for example XGBoost R² about 0.68 instead of 0.73)
because it trains on fewer rows with a smaller search.

## 3. Data

The three raw files are included in `data/raw/` and do not need to be downloaded.

| File | Dataset | Source | Licence |
|---|---|---|---|
| `us_wildfires.csv` | U.S. Wildfire data (plus other attributes): 55,367 fires, 1992-2015, a subset of the FPA-FOD records with 7/15/30-day pre-discovery weather | [Kaggle, capcloudcoder](https://www.kaggle.com/datasets/capcloudcoder/us-wildfire-data-plus-other-attributes); original records: Short (2017), [doi:10.2737/RDS-2013-0009.4](https://doi.org/10.2737/RDS-2013-0009.4) | None stated on Kaggle |
| `us_drought_monitor.csv` | Weekly state drought statistics, 2000-2015 (percent of area in D0-D4, cumulative) | [US Drought Monitor](https://droughtmonitor.unl.edu), National Drought Mitigation Center: Data → Comprehensive Statistics | Free to use |
| `county_wui.xlsx` | County WUI housing units and land area, 1990-2020 (SILVIS Lab, v4) | Radeloff et al. (2023), [doi:10.2737/RDS-2015-0012-4](https://doi.org/10.2737/RDS-2015-0012-4) | Free to use |
| `data/external/` (auto-downloaded) | Census 2020 county boundaries, used only to place fires in counties | [US Census Bureau](https://www2.census.gov/geo/tiger/GENZ2020/shp/cb_2020_us_county_500k.zip) | Public domain |

Every cleaning rule, merge count and removed column (with the reason) is recorded in
`data/processed/data_quality_report.json`.

## 4. Repository layout

```
data/raw/            original datasets (never modified)
data/processed/      cleaned and merged data, feature lists, train/test split, data quality report
notebooks/
  01_eda_exploration.ipynb        exploratory analysis and figures
  02_model_experimentation.ipynb  hold-out experiments (year, state, location hidden)
src/
  01_data_pipeline.py     load, clean and merge the datasets; leakage removal
  02_preprocessing.py     feature tiers, train/test split, preprocessing pipeline (imputation, scaling, one-hot, PCA/SVD)
  03_train_models.py      train and tune 7 models on 3 feature tiers
  04_evaluate_results.py  ablation bootstrap, residuals, SHAP, housing-exposure check
results/             metrics tables, predictions, summaries
results/figures/     every figure in the report
```

## 5. Method in brief

- **Target:** `log1p(burned_acres)`, because fire size is extremely right-skewed.
- **Feature tiers** (same rows and split): tier 1 = location, cause, vegetation, season and pre-discovery weather; tier 2 adds state drought; tier 3 adds county WUI housing. The difference between tiers measures what each dataset adds.
- **Models:** mean baseline, OLS, Ridge, Lasso, decision tree, random forest, XGBoost. Linear models are also run with PCA on the 12 weather features.
- **Validation:** one 80/20 train/test split shared by every model; hyperparameters tuned by 5-fold cross-validation on the training set only. Preprocessing sits inside a scikit-learn `Pipeline`, so it is refit in every fold.
- **Leakage prevention:** columns only known after a fire (size class, containment dates and weather up to containment) are removed; each fire gets only drought reports published before its discovery date.
- **Evaluation:** RMSE, MAE and R² on the log scale (plus acres); paired bootstrap intervals for the tier differences; SHAP for interpretation; year and state hold-outs for robustness.

## 6. Results

Test set of 7,446 fires (log scale). Full table: `results/metrics_table.csv`.

| Model | R² tier 1 | R² tier 3 | RMSE tier 3 |
|---|---|---|---|
| Mean baseline | 0.000 | 0.000 | 2.537 |
| OLS / Ridge / Lasso | 0.339 | 0.357 | 2.035 |
| Decision tree | 0.702 | 0.695 | 1.402 |
| Random forest | 0.724 | 0.723 | 1.335 |
| **XGBoost** | **0.730** | **0.731** | **1.317** |

XGBoost R² under harder evaluation schemes (`results/holdout_results.csv`):

| | Random 80/20 | Future years (2013-2015) | Unseen states (5-fold) |
|---|---|---|---|
| Tier 3 | 0.731 | 0.731 | 0.565 |
| Tier 1, location hidden | 0.313 | 0.320 | 0.216 |

**Where to find each result:**

| Result | File |
|---|---|
| Target distribution, fires by state and year, drought and housing vs fire size, weather correlations | `results/figures/` (written by the EDA notebook) |
| Weather PCA/SVD explained variance | `results/figures/weather_explained_variance.png` |
| Model comparison by tier | `results/figures/ablation_rmse.png`, `results/metrics_table.csv` |
| Bootstrap intervals for drought and housing | `results/ablation_significance.csv` |
| Predicted vs actual, residuals | `results/figures/pred_vs_actual_by_tier.png` |
| Hold-out experiments | `results/figures/holdout_comparison.png`, `results/holdout_results.csv` |
| SHAP importance | `results/figures/shap_summary_tier3.png`, `shap_importance_by_layer.png`, `results/shap_importance_by_feature.csv` |
| Housing-exposure check | `results/risk_exposure_summary.json` |
| All headline numbers | `results/evaluation_summary.json` |

## 7. Limitations

- Location carries about half of the model's skill, and accuracy drops on states not seen in training.
- Drought is measured per state and housing per county, not at the fire itself.
- 24-30% of weather values are missing (median-imputed), and weather comes from the nearest station.
- The exposure measure is a proxy (burned area × county housing density) and counts housing units, not people; it is not a damage estimate.
- The hold-out experiments reuse hyperparameters tuned on the random split.

## 8. Team contributions

Both members worked on the whole project. Each also submits an individual contribution statement.

| Part of the project | Led by | Supporting |
|---|---|---|
| Data pipeline, cleaning and data quality report (`01_data_pipeline.py`) | Anish Jha | Shreyas Rajashekhara |
| Exploratory analysis and figures (`01_eda_exploration.ipynb`) | Anish Jha | Shreyas Rajashekhara |
| Preprocessing, feature tiers and PCA/SVD (`02_preprocessing.py`) | Anish Jha | Shreyas Rajashekhara |
| Model training and tuning (`03_train_models.py`) | Shreyas Rajashekhara | Anish Jha |
| Evaluation, bootstrap and SHAP (`04_evaluate_results.py`) | Shreyas Rajashekhara | Anish Jha |
| Hold-out experiments (`02_model_experimentation.ipynb`) | Shreyas Rajashekhara | Anish Jha |
| Report, slides and video | Both | Both |

## 9. References

Full references are in the report. Data: Short (2017), FPA-FOD, doi:10.2737/RDS-2013-0009.4 (via the
Kaggle subset above); Svoboda et al. (2002), *The Drought Monitor*, BAMS 83(8); Radeloff et al. (2023),
WUI 1990-2020, doi:10.2737/RDS-2015-0012-4; US Census Bureau (2020), cartographic boundary files.
Software: scikit-learn, XGBoost, SHAP, pandas, GeoPandas.
