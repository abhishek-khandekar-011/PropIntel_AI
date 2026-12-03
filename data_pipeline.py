import os

# MUST be set before importing numpy/pandas/scikit-learn
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import pandas as pd
import numpy as np

def run_pipeline():
    input_file = os.path.join("data", "raw_housing.csv")
    output_file = os.path.join("data", "cleaned_housing.csv")

    if not os.path.exists(input_file):
        print(f"[!] Error: '{input_file}' not found.")
        return

    df = pd.read_csv(input_file)
    print(f"[+] Loaded raw dataset: {df.shape}")

    # Standardize column headers
    df.columns = [str(col).strip().lower() for col in df.columns]

    # Flexible column selection
    price_col = next((c for c in df.columns if 'price' in c or 'amount' in c or 'cost' in c), df.columns[-1])
    sqft_col = next((c for c in df.columns if 'sqft' in c or 'area' in c or 'size' in c), None)
    bhk_col = next((c for c in df.columns if 'bhk' in c or 'room' in c or 'bed' in c), None)

    df['price'] = pd.to_numeric(df[price_col], errors='coerce')
    df['total_sqft'] = pd.to_numeric(df[sqft_col], errors='coerce') if sqft_col else 1000.0
    
    if bhk_col:
        df['bhk'] = pd.to_numeric(df[bhk_col].astype(str).str.extract(r'(\d+)')[0], errors='coerce').fillna(2)
    else:
        df['bhk'] = 2

    cleaned = df.dropna(subset=['price', 'total_sqft'])
    cleaned['price_per_sqft'] = (cleaned['price'] * 100000) / cleaned['total_sqft']

    cleaned.to_csv(output_file, index=False)
    print(f"[+] Cleaned dataset saved to '{output_file}'! Shape: {cleaned.shape}")

if __name__ == "__main__":
    run_pipeline()