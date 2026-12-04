import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import json
from datetime import date

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor

from features import load_clean, get_known_localities, build_features
from train_baseline import make_model, metrics

LOW_Q, HIGH_Q = 0.10, 0.90   # fair range = middle 80% of past errors
VERSION = "v1"

CANDIDATES = {
    "Ridge": lambda: Ridge(alpha=1.0),
    "Random Forest": lambda: RandomForestRegressor(
        n_estimators=150, min_samples_leaf=3, n_jobs=1, random_state=42),
    "XGBoost": lambda: XGBRegressor(
        n_estimators=400, learning_rate=0.05, max_depth=5, subsample=0.8,
        colsample_bytree=0.8, n_jobs=1, random_state=42),
}


def oof_predict(factory, X, y, groups, n_splits=5):
    """Out-of-fold predictions: every row is predicted by a model that never saw its project."""
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        m = make_model(factory()).fit(X.iloc[tr], y[tr])
        oof[te] = m.predict(X.iloc[te])
    return oof


def main():
    df = load_clean()
    df["project_name"] = df["project_name"].fillna("unknown")
    known = get_known_localities(df)
    X = build_features(df, known)
    y = np.log(df["price_per_sqft"]).values
    groups = df["project_name"].values
    real = ~df["carpet_estimated"].astype(bool).values
    rare = (X["locality_grp"] == "Rare").values

    # 1. grouped 5-fold cross-validation
    results, oofs = [], {}
    for name, factory in CANDIDATES.items():
        print(f"CV: {name} ...")
        oof = oof_predict(factory, X, y, groups)
        oofs[name] = oof
        results.append({"model": name, "subset": "all", **metrics(y, oof)})
        results.append({"model": name, "subset": "real carpet only",
                        **metrics(y[real], oof[real])})
    res = pd.DataFrame(results)
    print("\n", res.to_string(index=False))
    res.to_csv("docs/cv_metrics_day5.csv", index=False)

    real_rows = res[res.subset == "real carpet only"]
    best = real_rows.loc[real_rows["MAPE_%"].idxmin(), "model"]
    print("\nBest by CV MAPE (real carpet rows):", best)

    # 2. fair range from out-of-fold residuals (log scale)
    resid = y - oofs[best]

    def band(mask):
        r = resid[mask]
        return {"low": float(np.quantile(r, LOW_Q)),
                "high": float(np.quantile(r, HIGH_Q)), "n": int(mask.sum())}

    quant = {"known": band(real & ~rare)}
    rm = real & rare
    if rm.sum() < 100:
        rm = rare
    quant["rare"] = band(rm) if rm.sum() >= 100 else dict(quant["known"])

    print("\nFair range as a multiple of the predicted price:")
    for g, m in {"known": real & ~rare, "rare": real & rare}.items():
        if m.sum() == 0:
            continue
        q = quant[g]
        inside = ((resid[m] >= q["low"]) & (resid[m] <= q["high"])).mean() * 100
        print(f"  {g:5s} locality: n={m.sum():5d}  x{np.exp(q['low']):.2f} to "
              f"x{np.exp(q['high']):.2f}  (in range: {inside:.0f}%)")

    # 3. final model on all data, then save
    final = make_model(CANDIDATES[best]()).fit(X, y)
    bundle = {"model": final, "known_localities": known, "quantiles": quant,
              "q_levels": (LOW_Q, HIGH_Q), "model_name": best, "version": VERSION,
              "trained_on": date.today().isoformat(), "n_train": int(len(y))}
    os.makedirs("models", exist_ok=True)
    joblib.dump(bundle, "models/price_model.pkl")

    card = {"version": VERSION, "model": best, "trained_on": bundle["trained_on"],
            "rows": int(len(y)), "q_levels": [LOW_Q, HIGH_Q], "quantiles": quant,
            "cv_real_carpet": real_rows[real_rows.model == best].iloc[0].to_dict()}
    with open("models/model_card.json", "w") as f:
        json.dump(card, f, indent=2, default=float)
    print("\nSaved models/price_model.pkl and models/model_card.json")


if __name__ == "__main__":
    main()