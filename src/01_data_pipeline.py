import pandas as pd
import os

def run_data_pipeline():
    # Define file paths
    raw_path = "data/raw/us_wildfires.csv"
    processed_dir = "data/processed"
    processed_path = os.path.join(processed_dir, "cleaned_wildfires.csv")
    
    # Ensure the processed folder exists
    os.makedirs(processed_dir, exist_ok=True)
    
    print(f"Loading raw dataset from {raw_path}...")
    # low_memory=False helps avoid warnings with mixed column types
    df = pd.read_csv(raw_path, low_memory=False)
    print(f"Initial dataset shape: {df.shape}")
    
    # Drop rows where critical target variables like FIRE_SIZE are missing
    if 'FIRE_SIZE' in df.columns:
        df = df.dropna(subset=['FIRE_SIZE'])
        print(f"Shape after dropping missing fire sizes: {df.shape}")
    
    # Drop post-discovery columns to prevent data leakage during prediction
    leakage_cols = ['CONT_DATE', 'CONT_TIME', 'FIRE_SIZE_CODE']
    cols_to_drop = [col for col in leakage_cols if col in df.columns]
    if cols_to_drop:
        df.drop(columns=cols_to_drop, inplace=True)
        print(f"Dropped leakage columns: {cols_to_drop}")
        
    # Save the cleaned dataset to the processed folder
    print(f"Saving processed dataset to {processed_path}...")
    df.to_csv(processed_path, index=False)
    print("Data pipeline completed successfully!")

if __name__ == "__main__":
    run_data_pipeline()
