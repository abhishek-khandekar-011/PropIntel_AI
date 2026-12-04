import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd

NUM_COLS = ["bhk", "log_carpet", "bathrooms", "balcony", "age_years", "age_missing",
            "floor", "total_floors", "floor_ratio", "parking_count"]
CAT_COLS = ["zone", "locality_grp", "furnishing", "possession_status", "facing"]


def load_clean(path="data/clean/listings_v1.csv"):
    return pd.read_csv(path)


def get_known_localities(df, min_count=30):
    counts = df["locality"].value_counts()
    return set(counts[counts >= min_count].index)


def build_features(df, known_localities):
    """Same function will be reused by the API at prediction time."""
    X = pd.DataFrame(index=df.index)
    X["bhk"] = df["bhk"]
    X["log_carpet"] = np.log(df["carpet_sqft"])
    X["bathrooms"] = df["bathrooms"]
    X["balcony"] = df["balcony"]
    X["age_years"] = df["age_years"]
    X["age_missing"] = df["age_years"].isna().astype(int)
    X["floor"] = df["floor"]
    X["total_floors"] = df["total_floors"]
    X["floor_ratio"] = (df["floor"] / df["total_floors"]).replace([np.inf, -np.inf], np.nan)
    X["parking_count"] = df["parking_count"]
    X["zone"] = df["zone"]
    X["locality_grp"] = df["locality"].where(df["locality"].isin(known_localities), "Rare")
    for c in ["furnishing", "possession_status", "facing"]:
        X[c] = df[c].fillna("Unknown")
    return X[NUM_COLS + CAT_COLS]