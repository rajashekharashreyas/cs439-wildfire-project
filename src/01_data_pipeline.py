import pandas as pd
import numpy as np

def load_and_clean_wildfires(filepath):
    """
    Loads the primary US Wildfire dataset, cleans missing/sentinel values,
    and removes post-discovery leakage columns.
    """
    print("Loading primary wildfire dataset...")
    df = pd.read_csv(filepath)
    
    # 1. Recode sentinel weather values (-1 and 0) as NaN
    weather_cols = ['DISCOVERY_DATE', 'CONT_DATE', 'FIRE_SIZE'] # Add your specific weather columns here
    # Example for general numerical weather features:
    df.replace({-1: np.nan, 0: np.nan}, inplace=True)
    
    # 2. Remove post-discovery tracking metrics to prevent data leakage
    leakage_columns = ['CONT_DATE', 'CONT_TIME', 'FIRE_SIZE_CODE']
    existing_leakage = [col for col in leakage_columns if col in df.columns]
    df.drop(columns=existing_leakage, inplace=True)
    
    print(f"Primary dataset cleaned. Shape: {df.shape}")
    return df

def merge_drought_and_census(wildfire_df, drought_filepath, census_filepath):
    """
    Merges weekly drought severity scores and US Census WUI/population data.
    """
    print("Merging secondary drought and census datasets...")
    
    # Example merge logic (adjust key columns based on your actual CSV headers):
    # drought_df = pd.read_csv(drought_filepath)
    # census_df = pd.read_csv(census_filepath)
    
    # merged_df = pd.merge(wildfire_df, drought_df, on=['STATE', 'WEEK'], how='left')
    # merged_df = pd.merge(merged_df, census_df, on='FIPS_CODE', how='left')
    
    return wildfire_df

if __name__ == "__main__":
    # Update these paths to match your actual local file locations
    RAW_DATA_PATH = "data/raw/us_wildfires.csv"
    PROCESSED_OUTPUT_PATH = "data/processed/merged_wildfire_data.parquet"
    
    # Run pipeline steps
    # df_wildfires = load_and_clean_wildfires(RAW_DATA_PATH)
    # df_final = merge_drought_and_census(df_wildfires, "data/raw/drought.csv", "data/raw/census.csv")
    
    # Save processed output ready for modeling
    # df_final.to_parquet(PROCESSED_OUTPUT_PATH)
    print("Data pipeline script template ready.")
