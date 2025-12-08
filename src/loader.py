import pandas as pd
import os

def load_data(filepath):
    """
    Load the insurance data from a CSV/Text file.
    
    Args:
        filepath (str): Path to the data file.
        
    Returns:
        pd.DataFrame: The loaded DataFrame.
    """
    # The file is pipe-delimited based on inspection
    try:
        df = pd.read_csv(filepath, sep='|', low_memory=False)
        # Convert date columns to datetime objects
        date_cols = ['TransactionMonth', 'VehicleIntroDate']
        for col in date_cols:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors='coerce')
        return df
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

if __name__ == "__main__":
    # Test the loader
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'MachineLearningRating_v3.txt')
    df = load_data(data_path)
    if df is not None:
        print(f"Data loaded successfully. Shape: {df.shape}")
        print(df.head())
    else:
        print("Failed to load data.")
