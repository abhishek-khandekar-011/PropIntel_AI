import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import joblib
import numpy as np
import pandas as pd

from features import build_features
from clean_data import get_zone

DEFAULTS = {"bathrooms": np.nan, "balcony": 0, "age_years": np.nan,
            "floor": np.nan, "total_floors": np.nan, "parking_count": 0,
            "furnishing": "Unknown", "possession_status": "Unknown",
            "facing": "Unknown"}


def load_bundle(path="models/price_model.pkl"):
    return joblib.load(path)


def predict_range(bundle, listing):
    row = {**DEFAULTS, **listing}
    row["zone"] = row.get("zone") or get_zone(row["locality"], row["locality"])
    X = build_features(pd.DataFrame([row]), bundle["known_localities"])
    p = float(bundle["model"].predict(X)[0])
    group = "rare" if X["locality_grp"].iloc[0] == "Rare" else "known"
    q = bundle["quantiles"][group]
    return {"zone": row["zone"],
            "fair_pps": round(float(np.exp(p))),
            "low_pps": round(float(np.exp(p + q["low"]))),
            "high_pps": round(float(np.exp(p + q["high"]))),
            "confidence": "normal" if group == "known" else "low (rare locality)"}


def check_price(bundle, listing, asking_price):
    r = predict_range(bundle, listing)
    area = float(listing["carpet_sqft"])
    pps = asking_price / area
    delta = round((pps / r["fair_pps"] - 1) * 100)
    fair_cr = r["fair_pps"] * area / 1e7
    low_cr = r["low_pps"] * area / 1e7
    high_cr = r["high_pps"] * area / 1e7
    if pps > r["high_pps"]:
        status = "OVERPRICED"
        advice = (f"Suggest between Rs {fair_cr:.2f} Cr (estimate) "
                  f"and Rs {high_cr:.2f} Cr (upper limit)")
    elif pps < r["low_pps"]:
        status = "REVIEW"
        advice = "Unusually low: possible data error or bait listing; manual check"
    else:
        status = "OK"
        advice = (f"Within range, {delta:+d}% vs the model estimate "
                  f"of Rs {fair_cr:.2f} Cr")
    return {"status": status, "vs_fair_pct": delta, "asking_pps": round(pps), **r,
            "fair_range_cr": (round(low_cr, 2), round(high_cr, 2)),
            "advice": advice}


if __name__ == "__main__":
    bundle = load_bundle()
    sample = {"locality": "Powai", "bhk": 2, "carpet_sqft": 700, "bathrooms": 2,
              "balcony": 1, "age_years": 5, "floor": 8, "total_floors": 20,
              "parking_count": 1}
    for price in (1.9e7, 2.6e7, 4.5e7):
        print(f"\nAsking Rs {price / 1e7:.2f} Cr")
        for k, v in check_price(bundle, sample, price).items():
            print(f"  {k}: {v}")