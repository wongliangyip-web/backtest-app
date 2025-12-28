import pandas as pd
import numpy as np
import os

def load_data(filepath):
    """
    Load CSV data and normalize columns.
    
    Args:
        filepath (str): Path to the CSV file.
        
    Returns:
        pd.DataFrame: DataFrame with columns ['t', 'v', 'price', 'human_time']
                      or None if critical columns are missing.
    """
    try:
        df = pd.read_csv(filepath)
    except Exception as e:
        print(f"Error loading {filepath}: {e}")
        return None

    # Column Normalization
    # Rename 'value' to 'v' if 'v' doesn't exist but 'value' does
    if 'v' not in df.columns and 'value' in df.columns:
        df.rename(columns={'value': 'v'}, inplace=True)
    
    # Check for critical columns
    required_cols = ['t', 'v', 'price']
    if not all(col in df.columns for col in required_cols):
        # Allow case where 'v' might be missing but we just fixed it. 
        # Double check strictly now
        missing = [col for col in required_cols if col not in df.columns]
        if missing:
             # Just in case CSV was really weird, return None
            return None

    # Timestamp handling
    # Ensure 't' is numeric if possible, or parse it
    # But usually 't' is unix epoch in these crypto files.
    
    if 'human_time' not in df.columns:
        # Create human_time from t
        try:
            # Assuming t is seconds or milliseconds. 
            # Heuristics: if t > 3000000000 (year 2065), maybe it's ms. 
            # But typically crypto data is seconds (10 digits) or ms (13 digits).
            # Let's try to convert safely.
            
            # Check first element to guess unit if numeric
            first_t = df['t'].iloc[0]
            unit = 's'
            if isinstance(first_t, (int, float, np.number)):
                if first_t > 1e11: # likely ms
                    unit = 'ms'
            
            df['human_time'] = pd.to_datetime(df['t'], unit=unit, errors='coerce')
        except Exception:
            # Fallback if t is not numeric standard
            df['human_time'] = pd.to_datetime(df['t'], errors='coerce')
    else:
        # consistent type
        df['human_time'] = pd.to_datetime(df['human_time'], errors='coerce')

    return df

def get_csv_files(directory):
    """List all CSV files in a directory."""
    if not os.path.exists(directory):
        return []
    return [f for f in os.listdir(directory) if f.endswith('.csv')]
