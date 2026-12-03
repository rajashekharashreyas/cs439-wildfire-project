"""
Step 1 of the CS439 wildfire project: load, clean and integrate the three datasets.

Inputs (never modified):
    data/raw/us_wildfires.csv        Kaggle US wildfires (FPA-FOD subset + NOAA GSOD weather windows)
    data/raw/us_drought_monitor.csv  US Drought Monitor, weekly state statistics 2000-2015
    data/raw/county_wui.xlsx         SILVIS Lab county WUI summary statistics 1990-2020
Supporting geographic lookup (downloaded once if missing; not a predictive dataset):
    data/external/cb_2020_us_county_500k.zip  Census 2020 cartographic county boundaries

Outputs:
    data/processed/wildfires_cleaned.parquet
    data/processed/drought_cleaned.parquet
    data/processed/wui_cleaned.parquet
    data/processed/wildfires_merged.parquet
    data/processed/data_quality_report.json   (02_preprocessing.py appends its own section)

Run from anywhere:  python src/01_data_pipeline.py [--wui-strategy decade|strict]
"""

import argparse
import json
import re
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------
# Paths and settings
# --------------------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
EXTERNAL_DIR = ROOT / "data" / "external"
PROCESSED_DIR = ROOT / "data" / "processed"

WILDFIRE_CSV = RAW_DIR / "us_wildfires.csv"
DROUGHT_CSV = RAW_DIR / "us_drought_monitor.csv"
WUI_XLSX = RAW_DIR / "county_wui.xlsx"

COUNTY_URL = "https://www2.census.gov/geo/tiger/GENZ2020/shp/cb_2020_us_county_500k.zip"
COUNTY_ZIP = EXTERNAL_DIR / "cb_2020_us_county_500k.zip"

REPORT_PATH = PROCESSED_DIR / "data_quality_report.json"

# Primary analysis window: the years covered by all three datasets.
START_YEAR, END_YEAR = 2000, 2015

# USDM maps describe conditions as of Tuesday and are published on Thursday.
DROUGHT_PUBLICATION_LAG_DAYS = 2

# Points that fall just outside every county polygon (coastline, lakes) are assigned to
# the nearest county in the same state if it is within this distance.
NEAREST_COUNTY_MAX_METERS = 5_000

VALID_STATES = {
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "DC", "FL", "GA", "HI", "ID", "IL", "IN",
    "IA", "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH",
    "NJ", "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT",
    "VT", "VA", "WA", "WV", "WI", "WY", "PR",
}

WEATHER_VARS = ["temp", "wind", "hum", "prec"]
PRE_WINDOWS = ["pre_30", "pre_15", "pre_7"]

# Physical plausibility bounds for multi-day weather summaries. Values outside are set
# to missing. Units: temperature degC (mean), humidity % (mean), wind as provided by the
# source (mean; units undocumented), precipitation mm (total over the window).
TEMP_BOUNDS = (-50.0, 45.0)
HUMIDITY_BOUNDS = (0.0, 100.0)  # 0 itself is treated as missing (see clean_weather)
WIND_MAX = 25.0
PRECIP_MAX = {"pre_7": 1000.0, "pre_15": 1500.0, "pre_30": 2000.0}

# Columns removed from the wildfire data and why. Leakage columns describe the fire after
# discovery or are derived from the target itself.
REMOVED_WILDFIRE_COLUMNS = {
    "fire_size_class": "target leakage: size class is a binned version of the target (fire_size)",
    "fire_mag": "target leakage: one-to-one with fire_size_class (B=0.1 ... G=100)",
    "cont_clean_date": "target leakage: containment date is only known after the fire",
    "cont_date_final": "target leakage: containment date/time is only known after the fire",
    "putout_time": "target leakage: time to containment is only known after the fire",
    "Temp_cont": "target leakage: weather aggregated up to containment",
    "Wind_cont": "target leakage: weather aggregated up to containment",
    "Hum_cont": "target leakage: weather aggregated up to containment",
    "Prec_cont": "target leakage: weather aggregated up to containment",
    "Unnamed: 0.1": "duplicate of the row index already kept as fire_id",
    "disc_date_pre": "redundant: always discovery date minus 30 days",
    "disc_pre_year": "redundant: year of discovery date minus 30 days",
    "disc_pre_month": "redundant: month of discovery date minus 30 days",
    "wstation_usaf": "identifier of the matched weather station",
    "wstation_wban": "identifier of the matched weather station",
    "weather_file": "file name of the weather record (kept only as a weather_data_found flag)",
    "wstation_byear": "station metadata, not a fire characteristic",
    "wstation_eyear": "station metadata that can postdate the fire (end of station record)",
}

WILDFIRE_RENAMES = {
    "Unnamed: 0": "fire_id",
    "fire_size": "burned_acres",
    "stat_cause_descr": "cause",
    "disc_clean_date": "discovery_date",
    "disc_date_final": "discovery_datetime",
    "dstation_m": "weather_station_distance_m",
    "Vegetation": "vegetation_code",
}


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def missing_pct(df):
    """Percent missing per column, rounded, only for columns with any missing values."""
    pct = (df.isna().mean() * 100).round(3)
    return {col: float(v) for col, v in pct.items() if v > 0}


def to_json_safe(obj):
    """Convert numpy/pandas scalars inside nested structures so json.dump accepts them."""
    if isinstance(obj, dict):
        return {str(k): to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.strftime("%Y-%m-%d")
    return obj


def snake_case(name):
    return re.sub(r"[^0-9a-zA-Z]+", "_", name).strip("_").lower()


# --------------------------------------------------------------------------------------
# Dataset 1: wildfires
# --------------------------------------------------------------------------------------
def clean_weather(df, report):
    """Replace invalid meteorological values with NaN using variable-specific rules.

    1. Weather file not found: the source fills every weather column with -1.
    2. Empty window: when a station had no observations in a window, the source fills
       temp, wind, humidity and precipitation with exactly 0 together. A real window
       never has all four at exactly 0 (a multi-day mean humidity of 0% is impossible).
    3. Humidity of exactly 0 on its own: missing dew point; impossible as a multi-day mean.
    4. Physical plausibility bounds (see constants above).
    Zero precipitation and zero wind outside an empty window are kept: they can be real.
    """
    rules = {}
    found = df["weather_data_found"]
    weather_cols = [f"{v}_{w}" for v in WEATHER_VARS for w in PRE_WINDOWS]

    sentinel = (~found).sum()
    df.loc[~found, weather_cols] = np.nan
    rules["file_not_found_sentinel_-1"] = {
        "rows": int(sentinel),
        "rule": "weather_file == 'File Not Found' -> all weather columns are -1 -> NaN",
    }
    leftover_neg1 = int((df.loc[found, weather_cols] == -1).sum().sum())
    rules["remaining_-1_values_in_found_rows"] = leftover_neg1

    for w in PRE_WINDOWS:
        cols = [f"{v}_{w}" for v in WEATHER_VARS]
        empty = (df[cols] == 0).all(axis=1)
        df.loc[empty, cols] = np.nan

        hum = f"hum_{w}"
        hum_zero = df[hum] == 0
        df.loc[hum_zero, hum] = np.nan

        temp = f"temp_{w}"
        temp_bad = (df[temp] < TEMP_BOUNDS[0]) | (df[temp] > TEMP_BOUNDS[1])
        df.loc[temp_bad, temp] = np.nan

        hum_bad = (df[hum] < HUMIDITY_BOUNDS[0]) | (df[hum] > HUMIDITY_BOUNDS[1])
        df.loc[hum_bad, hum] = np.nan

        wind = f"wind_{w}"
        wind_bad = (df[wind] < 0) | (df[wind] > WIND_MAX)
        df.loc[wind_bad, wind] = np.nan

        prec = f"prec_{w}"
        prec_bad = (df[prec] < 0) | (df[prec] > PRECIP_MAX[w])
        df.loc[prec_bad, prec] = np.nan

        rules[w] = {
            "empty_window_all_four_zero_rows": int(empty.sum()),
            "humidity_zero_outside_empty_window_set_missing": int(hum_zero.sum()),
            "temperature_out_of_bounds": int(temp_bad.sum()),
            "humidity_out_of_bounds": int(hum_bad.sum()),
            "wind_out_of_bounds": int(wind_bad.sum()),
            "precipitation_out_of_bounds": int(prec_bad.sum()),
        }

    rules["bounds"] = {
        "temperature_degC": TEMP_BOUNDS,
        "humidity_pct": "(0, 100]",
        "wind_max_source_units": WIND_MAX,
        "precipitation_max_mm": PRECIP_MAX,
    }
    rules["kept_as_valid"] = "zero precipitation and zero wind outside an empty window"
    report["weather_cleaning"] = rules
    return df


def load_and_clean_wildfires(report):
    print(f"Loading {WILDFIRE_CSV.relative_to(ROOT)} ...")
    raw = pd.read_csv(WILDFIRE_CSV, low_memory=False)
    info = {"original_shape": list(raw.shape), "original_missing_pct": missing_pct(raw)}

    # The first header cell is empty, so pandas names it "Unnamed: 0.1". Both index columns
    # are the same 0..n-1 counter left by earlier saves; keep one as a stable fire_id.
    assert raw["Unnamed: 0.1"].equals(raw["Unnamed: 0"]), "index columns disagree"
    assert raw["Unnamed: 0"].is_unique, "row index is not unique"

    df = raw.copy()
    df["weather_data_found"] = df["weather_file"].ne("File Not Found")
    df = df.drop(columns=list(REMOVED_WILDFIRE_COLUMNS))
    df = df.rename(columns=WILDFIRE_RENAMES)
    df.columns = [snake_case(c) for c in df.columns]

    # Dates. discovery_datetime only exists for about half the rows, so it is kept for
    # reference but discovery_date drives every join.
    df["discovery_date"] = pd.to_datetime(df["discovery_date"], format="%m/%d/%Y")
    df["discovery_datetime"] = pd.to_datetime(
        df["discovery_datetime"], format="%m/%d/%Y %H:%M", errors="coerce"
    )
    month_mismatch = (df["discovery_date"].dt.strftime("%b") != df["discovery_month"]).sum()
    datetime_mismatch = (
        df["discovery_datetime"].notna()
        & (df["discovery_datetime"].dt.normalize() != df["discovery_date"])
    ).sum()
    df["discovery_year"] = df["discovery_date"].dt.year
    df["discovery_month"] = df["discovery_date"].dt.month

    df["fire_name"] = df["fire_name"].str.strip().replace("", np.nan)
    df["cause"] = df["cause"].str.strip()
    df["state"] = df["state"].str.strip().str.upper()
    df["vegetation_code"] = df["vegetation_code"].astype("Int64")

    # Coordinate and state validation (state/coordinate agreement is checked later
    # against county polygons).
    bad_coords = (
        df["latitude"].isna() | df["longitude"].isna()
        | ~df["latitude"].between(17, 72) | ~df["longitude"].between(-180, -64)
    )
    bad_state = ~df["state"].isin(VALID_STATES)
    bad_target = df["burned_acres"].isna() | (df["burned_acres"] <= 0)
    invalid = bad_coords | bad_state | bad_target
    df = df[~invalid].copy()

    df = clean_weather(df, info)

    exact_dups = int(df.drop(columns=["fire_id"]).duplicated().sum())
    likely_dups = int(
        df.duplicated(["discovery_date", "latitude", "longitude", "burned_acres", "cause"]).sum()
    )

    info.update({
        "final_shape": list(df.shape),
        "target": {
            "column": "burned_acres",
            "units": "acres (FPA-FOD FIRE_SIZE; consistent with NWCG size-class bounds, "
                     "e.g. class B = 0.26-9.9 acres)",
            "min": float(df["burned_acres"].min()),
            "median": float(df["burned_acres"].median()),
            "max": float(df["burned_acres"].max()),
            "note": "the source contains only class B and larger fires (>= 0.26 acres)",
        },
        "identifier": "fire_id (original row index 0..n-1, unique)",
        "date_range": [df["discovery_date"].min(), df["discovery_date"].max()],
        "rows_removed_invalid": {
            "bad_coordinates": int(bad_coords.sum()),
            "invalid_state": int(bad_state.sum()),
            "missing_or_nonpositive_target": int(bad_target.sum()),
        },
        "discovery_month_mismatches": int(month_mismatch),
        "discovery_datetime_date_mismatches": int(datetime_mismatch),
        "exact_duplicate_rows_excluding_id": exact_dups,
        "possible_duplicates_same_date_location_size_cause": likely_dups,
        "duplicate_handling": "exact duplicates would be dropped (none found); possible "
                              "duplicates are kept because distinct reports can share these values",
        "removed_columns": REMOVED_WILDFIRE_COLUMNS,
        "final_missing_pct": missing_pct(df),
    })
    if exact_dups:
        df = df[~df.drop(columns=["fire_id"]).duplicated()].copy()
    report["wildfires"] = info
    print(f"  wildfires: {raw.shape} -> {df.shape}")
    return df


# --------------------------------------------------------------------------------------
# Dataset 2: US Drought Monitor
# --------------------------------------------------------------------------------------
def load_and_clean_drought(report):
    print(f"Loading {DROUGHT_CSV.relative_to(ROOT)} ...")
    raw = pd.read_csv(DROUGHT_CSV)
    info = {"original_shape": list(raw.shape), "original_missing_pct": missing_pct(raw)}

    fmt = raw["StatisticFormatID"].unique().tolist()
    assert fmt == [1], f"expected cumulative percent-area statistics, got format {fmt}"

    df = pd.DataFrame({
        "state": raw["StateAbbreviation"].str.strip().str.upper(),
        "map_date": pd.to_datetime(raw["MapDate"].astype(str), format="%Y%m%d"),
        "valid_start": pd.to_datetime(raw["ValidStart"]),
        "valid_end": pd.to_datetime(raw["ValidEnd"]),
        "drought_none_pct": raw["None"],
        "drought_d0_pct": raw["D0"],
        "drought_d1_pct": raw["D1"],
        "drought_d2_pct": raw["D2"],
        "drought_d3_pct": raw["D3"],
        "drought_d4_pct": raw["D4"],
    })
    d_cols = [f"drought_d{i}_pct" for i in range(5)]

    assert (df["map_date"] == df["valid_start"]).all(), "MapDate should equal ValidStart"
    not_tuesday = int((df["map_date"].dt.day_of_week != 1).sum())
    df["release_date"] = df["map_date"] + pd.Timedelta(days=DROUGHT_PUBLICATION_LAG_DAYS)

    bad_state = ~df["state"].isin(VALID_STATES)
    out_of_range = ~df[["drought_none_pct"] + d_cols].apply(lambda s: s.between(0, 100)).all(axis=1)
    none_plus_d0 = (df["drought_none_pct"] + df["drought_d0_pct"] - 100).abs()
    order_diffs = np.column_stack([df[d_cols[i]] - df[d_cols[i + 1]] for i in range(4)])
    order_violation = (order_diffs < -0.011).any(axis=1)  # allow 0.01 rounding
    violations = df.loc[order_violation, ["state", "map_date"] + d_cols]
    # The few rows that break cumulative ordering are made monotone (D(k+1) <= Dk) so
    # every category stays nested; the report lists them.
    df[d_cols] = df[d_cols].cummin(axis=1)

    dups = int(df.duplicated(["state", "map_date"]).sum())
    df = df[~bad_state & ~out_of_range].drop_duplicates(["state", "map_date"])

    # Drought Severity and Coverage Index (0-500) from cumulative percentages.
    df["drought_dsci"] = df[d_cols].sum(axis=1)
    df = df.sort_values(["state", "map_date"]).reset_index(drop=True)

    info.update({
        "final_shape": list(df.shape),
        "statistic_format": "cumulative percent of state area (StatisticFormatID=1): "
                            "D0 includes D1-D4, so DSCI = D0+D1+D2+D3+D4",
        "states": sorted(df["state"].unique()),
        "n_states": int(df["state"].nunique()),
        "map_date_range": [df["map_date"].min(), df["map_date"].max()],
        "weeks_per_state": df.groupby("state").size().agg(["min", "max"]).to_dict(),
        "map_dates_not_tuesday": not_tuesday,
        "publication_rule": f"maps are valid as of Tuesday (MapDate) and published "
                            f"{DROUGHT_PUBLICATION_LAG_DAYS} days later on Thursday "
                            "(release_date); joins use release_date",
        "invalid_state_rows": int(bad_state.sum()),
        "out_of_range_rows": int(out_of_range.sum()),
        "max_abs_none_plus_d0_minus_100": float(none_plus_d0.max()),
        "cumulative_order_violations_fixed": violations.assign(
            map_date=violations["map_date"].dt.strftime("%Y-%m-%d")
        ).to_dict("records"),
        "duplicate_state_date_rows": dups,
        "final_missing_pct": missing_pct(df),
    })
    report["drought"] = info
    print(f"  drought: {raw.shape} -> {df.shape}")
    return df


# --------------------------------------------------------------------------------------
# Dataset 3: county WUI
# --------------------------------------------------------------------------------------
WUI_GROUPS = {"Intermix WUI": "intermix", "Interface WUI": "interface",
              "WUI (total)": "wui", "Non-WUI": "non_wui"}


def read_wui_sheet(sheet, value_name):
    """Read one grouped-year sheet (two header rows) into long format."""
    raw = pd.read_excel(WUI_XLSX, sheet_name=sheet, header=[0, 1])
    id_cols = raw.columns[:3]
    ids = raw[id_cols].copy()
    ids.columns = ["fips", "county_name", "county_state"]
    parts = []
    for group, short in WUI_GROUPS.items():
        block = raw[group].copy()
        # Keep only the four census years; stray trailing cells become extra columns.
        block = block[[c for c in block.columns if str(c) in {"1990", "2000", "2010", "2020"}]]
        block.columns = [int(c) for c in block.columns]
        assert block.shape[1] == 4, f"{sheet}/{group}: expected 4 year columns"
        long = block.join(ids).melt(id_vars=list(ids.columns), var_name="wui_year",
                                     value_name=f"{short}_{value_name}")
        parts.append(long.set_index(["fips", "county_name", "county_state", "wui_year"]))
    return pd.concat(parts, axis=1).reset_index()


def load_and_clean_wui(report):
    print(f"Loading {WUI_XLSX.relative_to(ROOT)} ...")
    sheets = pd.ExcelFile(WUI_XLSX).sheet_names
    housing = read_wui_sheet("HOUSING", "housing_units")
    area = read_wui_sheet("AREA (KM)", "area_km2")
    area_pct = read_wui_sheet("AREA%", "area_share")
    housing_pct = read_wui_sheet("HOUSING%", "housing_share")

    keys = ["fips", "county_name", "county_state", "wui_year"]
    df = housing.merge(area, on=keys, validate="1:1")
    n_counties = df["fips"].nunique()

    # FIPS: five-character strings with leading zeros.
    df["fips"] = df["fips"].astype(int).astype(str).str.zfill(5)
    assert df["fips"].str.fullmatch(r"\d{5}").all()
    df["county_state"] = df["county_state"].str.strip().str.upper()
    df["county_name"] = df["county_name"].str.strip()

    df["total_housing_units"] = df["wui_housing_units"] + df["non_wui_housing_units"]
    df["total_area_km2"] = df["wui_area_km2"] + df["non_wui_area_km2"]

    # Consistency checks: components add up, and the workbook's share sheets use the same
    # denominators (this also confirms which area/housing totals the shares refer to).
    housing_sum_err = (df["intermix_housing_units"] + df["interface_housing_units"]
                       - df["wui_housing_units"]).abs().max()
    area_sum_err = (df["intermix_area_km2"] + df["interface_area_km2"] - df["wui_area_km2"]).abs().max()
    shares = area_pct.merge(housing_pct, on=keys)
    shares["fips"] = shares["fips"].astype(int).astype(str).str.zfill(5)
    chk = df.merge(shares, on=["fips", "wui_year"], suffixes=("", "_s"))
    with np.errstate(divide="ignore", invalid="ignore"):
        area_share_err = (chk["wui_area_km2"] / chk["total_area_km2"] - chk["wui_area_share"]).abs().max()
        housing_share_err = (chk["wui_housing_units"] / chk["total_housing_units"]
                             - chk["wui_housing_share"]).abs().max()

    zero_wui_area = int((df["wui_area_km2"] == 0).sum())
    zero_total_housing = int((df["total_housing_units"] == 0).sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        df["wui_housing_density"] = np.where(
            df["wui_area_km2"] > 0, df["wui_housing_units"] / df["wui_area_km2"], np.nan)
        df["county_housing_density"] = np.where(
            df["total_area_km2"] > 0, df["total_housing_units"] / df["total_area_km2"], np.nan)
        df["pct_housing_in_wui"] = np.where(
            df["total_housing_units"] > 0,
            100 * df["wui_housing_units"] / df["total_housing_units"], np.nan)
        df["pct_area_wui"] = np.where(
            df["total_area_km2"] > 0, 100 * df["wui_area_km2"] / df["total_area_km2"], np.nan)

    df = df.rename(columns={"wui_housing_units": "total_wui_housing_units",
                            "wui_area_km2": "total_wui_area_km2"})
    df = df.sort_values(["fips", "wui_year"]).reset_index(drop=True)
    dup_keys = int(df.duplicated(["fips", "wui_year"]).sum())
    assert dup_keys == 0

    report["wui"] = {
        "sheets": sheets,
        "sheets_used": ["HOUSING", "AREA (KM)"],
        "sheets_used_for_validation": ["AREA%", "HOUSING%"],
        "n_counties": int(n_counties),
        "reference_years": sorted(df["wui_year"].unique().tolist()),
        "final_shape": list(df.shape),
        "states_covered": int(df["county_state"].nunique()),
        "coverage_note": "contiguous US plus DC only; no Alaska, Hawaii or Puerto Rico",
        "fips_vintage_note": "2020 county definitions (e.g. 46102 Oglala Lakota, 08014 Broomfield)",
        "area_units": "km^2 (sheet 'AREA (KM)'; WUI + non-WUI area reproduces county land area)",
        "density_units": "housing units per km^2",
        "max_abs_error_intermix_plus_interface_vs_total": {
            "housing": float(housing_sum_err), "area_km2": float(area_sum_err)},
        "max_abs_error_vs_workbook_shares": {
            "area_share": float(area_share_err), "housing_share": float(housing_share_err)},
        "zero_denominators_set_to_nan": {
            "wui_area_km2_zero": zero_wui_area, "total_housing_zero": zero_total_housing},
        "population_features": "not available in the workbook; none created",
        "duplicate_fips_year_rows": dup_keys,
        "final_missing_pct": missing_pct(df),
    }
    print(f"  wui: {n_counties} counties x {df['wui_year'].nunique()} years -> {df.shape}")
    return df


# --------------------------------------------------------------------------------------
# County lookup for wildfires (supporting geographic reference)
# --------------------------------------------------------------------------------------
def ensure_county_boundaries():
    if not COUNTY_ZIP.exists():
        EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)
        print(f"Downloading county boundaries from {COUNTY_URL} ...")
        urllib.request.urlretrieve(COUNTY_URL, COUNTY_ZIP)
    return COUNTY_ZIP


def assign_counties(fires, report):
    """Assign a 2020-vintage county FIPS to each fire from its coordinates."""
    import geopandas as gpd

    counties = gpd.read_file(f"zip://{ensure_county_boundaries()}")[["GEOID", "STUSPS", "geometry"]]
    counties = counties.rename(columns={"GEOID": "county_fips", "STUSPS": "county_fips_state"})
    pts = gpd.GeoDataFrame(
        fires[["fire_id", "state"]],
        geometry=gpd.points_from_xy(fires["longitude"], fires["latitude"]),
        crs="EPSG:4269",  # FPA-FOD coordinates are NAD83
    ).to_crs(counties.crs)

    inside = gpd.sjoin(pts, counties, how="left", predicate="within")
    multi = int(inside["fire_id"].duplicated().sum())
    inside = inside.drop_duplicates("fire_id")
    inside["county_match_method"] = np.where(inside["county_fips"].notna(), "within", None)

    # Fallback: nearest county in the same state, within a short distance (projected CRS).
    unmatched = inside[inside["county_fips"].isna()][["fire_id", "state", "geometry"]]
    n_nearest = 0
    if len(unmatched):
        albers = "EPSG:5070"
        near = gpd.sjoin_nearest(
            unmatched.to_crs(albers), counties.to_crs(albers), how="left",
            max_distance=NEAREST_COUNTY_MAX_METERS, distance_col="county_distance_m",
        ).drop_duplicates("fire_id")
        near = near[near["county_fips_state"] == near["state"]]
        n_nearest = len(near)
        near = near.set_index("fire_id")
        idx = inside["fire_id"].isin(near.index)
        inside.loc[idx, "county_fips"] = inside.loc[idx, "fire_id"].map(near["county_fips"])
        inside.loc[idx, "county_fips_state"] = inside.loc[idx, "fire_id"].map(near["county_fips_state"])
        inside.loc[idx, "county_match_method"] = "nearest_within_5km"

    out = fires.merge(
        inside[["fire_id", "county_fips", "county_fips_state", "county_match_method"]],
        on="fire_id", how="left", validate="1:1")
    out["county_state_mismatch"] = out["county_fips"].notna() & (out["county_fips_state"] != out["state"])

    report["county_assignment"] = {
        "method": "GeoPandas point-in-polygon join of fire coordinates (NAD83) to Census 2020 "
                  "cartographic county boundaries (1:500k); fallback to nearest county in the "
                  f"same state within {NEAREST_COUNTY_MAX_METERS} m",
        "boundary_file": COUNTY_URL,
        "fires": len(out),
        "matched_within_polygon": int((out["county_match_method"] == "within").sum()),
        "matched_nearest_fallback": int(n_nearest),
        "unmatched": int(out["county_fips"].isna().sum()),
        "unmatched_by_state": out.loc[out["county_fips"].isna(), "state"].value_counts().to_dict(),
        "points_in_multiple_polygons": multi,
        "county_state_differs_from_reported_state": int(out["county_state_mismatch"].sum()),
        "state_mismatch_handling": "kept; drought joins use the reported state and WUI joins use "
                                   "the county containing the coordinates",
    }
    assert out["fire_id"].is_unique
    return out


# --------------------------------------------------------------------------------------
# Integration
# --------------------------------------------------------------------------------------
def wui_reference_year(year, strategy):
    """Which WUI snapshot a fire in `year` may use.

    decade (primary): 2000 snapshot for 2000-2009 fires, 2010 snapshot for 2010-2015.
    strict: most recent snapshot from a census year strictly before the fire year
            (2000 fires -> 1990, 2001-2010 -> 2000, 2011-2015 -> 2010).
    Neither strategy ever uses the 2020 snapshot for fires before 2016.
    """
    if strategy == "decade":
        ref = (year // 10) * 10
    elif strategy == "strict":
        ref = ((year - 1) // 10) * 10
    else:
        raise ValueError(f"unknown WUI strategy {strategy}")
    assert (ref <= 2010).all() if hasattr(ref, "all") else ref <= 2010
    return ref


def merge_datasets(fires, drought, wui, wui_strategy, report):
    n_all = len(fires)
    in_period = fires["discovery_year"].between(START_YEAR, END_YEAR)
    fires = fires[in_period].copy()
    period_info = {"fires_all_years": n_all, "fires_2000_2015": len(fires),
                   "fires_removed_outside_period": int(n_all - len(fires))}

    # ---- Drought: backward as-of join on publication date, strictly before discovery ----
    drought_feats = ["drought_d0_pct", "drought_d1_pct", "drought_d2_pct",
                     "drought_d3_pct", "drought_d4_pct", "drought_dsci"]
    left = fires.sort_values("discovery_date")
    right = drought[["state", "release_date", "map_date"] + drought_feats].sort_values("release_date")
    merged = pd.merge_asof(
        left, right, left_on="discovery_date", right_on="release_date", by="state",
        direction="backward", allow_exact_matches=False,
    )
    assert len(merged) == len(fires) and merged["fire_id"].is_unique, "drought join changed rows"
    matched = merged["release_date"].notna()
    assert (merged.loc[matched, "release_date"] < merged.loc[matched, "discovery_date"]).all()
    assert (merged.loc[matched, "map_date"] < merged.loc[matched, "discovery_date"]).all()
    merged["drought_report_age_days"] = (merged["discovery_date"] - merged["map_date"]).dt.days
    merged = merged.rename(columns={"map_date": "drought_map_date",
                                    "release_date": "drought_release_date"})
    drought_info = {
        "join": "pandas merge_asof by state, direction=backward on release_date "
                "(MapDate + 2 days), strictly earlier than the discovery date",
        "matched": int(matched.sum()),
        "unmatched": int((~matched).sum()),
        "match_rate_pct": round(100 * matched.mean(), 3),
        "unmatched_reasons": {
            "no report published yet (fires 2000-01-01 to 2000-01-06)": int(
                (~matched & (merged["discovery_date"] <= "2000-01-06")).sum()),
            "state not in drought data": int((~matched & ~merged["state"].isin(drought["state"])).sum()),
        },
        "report_age_days": merged["drought_report_age_days"].describe().round(2).to_dict(),
    }

    # ---- WUI: county FIPS + reference year ----
    merged["wui_reference_year"] = wui_reference_year(merged["discovery_year"], wui_strategy)
    wui_feats = ["intermix_housing_units", "interface_housing_units", "total_wui_housing_units",
                 "total_housing_units", "intermix_area_km2", "interface_area_km2",
                 "total_wui_area_km2", "total_area_km2", "wui_housing_density",
                 "county_housing_density", "pct_housing_in_wui", "pct_area_wui"]
    wui_right = wui[["fips", "wui_year", "county_name"] + wui_feats].rename(
        columns={"fips": "county_fips", "wui_year": "wui_reference_year"})
    before = len(merged)
    merged = merged.merge(wui_right, on=["county_fips", "wui_reference_year"],
                          how="left", validate="m:1", indicator="_wui_merge")
    assert len(merged) == before and merged["fire_id"].is_unique, "WUI join changed rows"
    wui_matched = merged["_wui_merge"].eq("both")
    no_county = merged["county_fips"].isna()
    county_not_in_wui = ~no_county & ~wui_matched
    wui_info = {
        "join": "county_fips + wui_reference_year, many-to-one",
        "strategy": wui_strategy,
        "reference_year_counts": merged["wui_reference_year"].value_counts().sort_index().to_dict(),
        "matched": int(wui_matched.sum()),
        "unmatched": int((~wui_matched).sum()),
        "match_rate_pct": round(100 * wui_matched.mean(), 3),
        "unmatched_no_county": int(no_county.sum()),
        "unmatched_county_not_in_workbook": int(county_not_in_wui.sum()),
        "unmatched_by_state": merged.loc[~wui_matched, "state"].value_counts().to_dict(),
        "county_fips_not_in_workbook": sorted(merged.loc[county_not_in_wui, "county_fips"].unique().tolist()),
    }
    merged = merged.drop(columns="_wui_merge")

    # ---- Primary analysis sample: fires that have every dataset ----
    merged["in_primary_sample"] = matched.values & wui_matched.values
    sample = merged["in_primary_sample"]
    integration = {
        "period": period_info,
        "drought_merge": drought_info,
        "wui_merge": wui_info,
        "primary_sample": {
            "rule": "fires discovered 2000-2015 with a prior drought report and a WUI county "
                    "match (i.e. contiguous US + DC); other rows are kept in the merged file "
                    "with in_primary_sample = False for auditing",
            "rows": int(sample.sum()),
            "excluded": int((~sample).sum()),
            "excluded_by_state": merged.loc[~sample, "state"].value_counts().to_dict(),
            "states_in_sample": int(merged.loc[sample, "state"].nunique()),
        },
        "geographic_coverage": {
            "wildfires": "50 states except DC, plus Puerto Rico",
            "drought": "50 states + DC + PR",
            "wui": "contiguous US + DC",
        },
        "missing_pct_primary_sample": missing_pct(merged[sample]),
    }
    report["integration"] = integration
    merged = merged.sort_values("fire_id").reset_index(drop=True)
    print(f"  merged: {len(merged)} fires 2000-2015, primary sample {int(sample.sum())}")
    return merged


# --------------------------------------------------------------------------------------
def save_parquet(df, name):
    path = PROCESSED_DIR / name
    df.to_parquet(path, index=False)
    print(f"  saved {path.relative_to(ROOT)} {df.shape}")


def run_data_pipeline(wui_strategy="decade"):
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    report = {"generated_by": "src/01_data_pipeline.py", "wui_strategy": wui_strategy,
              "analysis_period": [START_YEAR, END_YEAR]}

    fires = load_and_clean_wildfires(report)
    drought = load_and_clean_drought(report)
    wui = load_and_clean_wui(report)
    fires = assign_counties(fires, report)
    report["wildfires"]["final_shape_with_county"] = list(fires.shape)

    save_parquet(fires, "wildfires_cleaned.parquet")
    save_parquet(drought, "drought_cleaned.parquet")
    save_parquet(wui, "wui_cleaned.parquet")

    merged = merge_datasets(fires, drought, wui, wui_strategy, report)
    save_parquet(merged, "wildfires_merged.parquet")

    report["leakage_prevention"] = {
        "removed_from_data": {k: v for k, v in REMOVED_WILDFIRE_COLUMNS.items()
                              if v.startswith("target leakage")},
        "drought": "only reports published strictly before the discovery date are attached",
        "wui": "2020 snapshot never used; snapshot chosen by discovery year "
               f"(strategy '{wui_strategy}')",
        "targets": "burned_acres and log_burned_acres are excluded from every feature list "
                   "(see 02_preprocessing.py)",
    }
    REPORT_PATH.write_text(json.dumps(to_json_safe(report), indent=2))
    print(f"  saved {REPORT_PATH.relative_to(ROOT)}")
    print("Data pipeline completed successfully.")
    return merged


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--wui-strategy", choices=["decade", "strict"], default="decade",
                        help="decade: 2000 WUI for 2000-2009 fires, 2010 for 2010-2015 (default); "
                             "strict: latest census snapshot strictly before the fire year")
    run_data_pipeline(parser.parse_args().wui_strategy)
