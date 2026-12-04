import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import NUM_COLS, CAT_COLS, load_clean, get_known_localities, build_features


def metrics(y_log, p_log):
    y_log, p_log = np.asarray(y_log), np.asarray(p_log)
    y, p = np.exp(y_log), np.exp(p_log)
    ape = np.abs(p - y) / y
    return {"MAE_Rs_per_sqft": round(float(np.abs(p - y).mean())),
            "MAPE_%": round(float(ape.mean() * 100), 1),
            "within15_%": round(float((ape <= 0.15).mean() * 100), 1),
            "R2_log": round(float(r2_score(y_log, p_log)), 3)}


def make_model(est):
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
    ])
    return Pipeline([("pre", pre), ("est", est)])


def main():
    df = load_clean()
    df["project_name"] = df["project_name"].fillna("unknown")
    known = get_known_localities(df)
    X = build_features(df, known)
    y = np.log(df["price_per_sqft"]).values

    # split by project so near-identical flats don't leak into the test set
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
                  .split(X, y, groups=df["project_name"]))
    Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y[tr], y[te]
    real = ~df["carpet_estimated"].astype(bool).values[te]   # rows with real carpet area
    print(f"train={len(tr)}  test={len(te)}  test rows with real carpet={real.sum()}")

    preds = {}

    # baseline 1: global median
    preds["1 Global median"] = np.full(len(yte), np.median(ytr))

    # baseline 2: median by locality (Rare -> zone median)
    trn = Xtr.assign(y=ytr)
    loc_med = trn[trn.locality_grp != "Rare"].groupby("locality_grp")["y"].median()
    zone_med = trn.groupby("zone")["y"].median()
    p = Xte["locality_grp"].map(loc_med)
    p = p.fillna(Xte["zone"].map(zone_med)).fillna(np.median(ytr))
    preds["2 Locality median"] = p.values

    # models
    ridge = make_model(Ridge(alpha=1.0)).fit(Xtr, ytr)
    preds["3 Ridge"] = ridge.predict(Xte)

    rf = make_model(RandomForestRegressor(n_estimators=150, min_samples_leaf=3,
                                          n_jobs=1, random_state=42)).fit(Xtr, ytr)
    preds["4 Random Forest"] = rf.predict(Xte)

    rows = []
    for name, p in preds.items():
        rows.append({"model": name, "subset": "all", **metrics(yte, p)})
        rows.append({"model": name, "subset": "real carpet only",
                     **metrics(yte[real], np.asarray(p)[real])})
    res = pd.DataFrame(rows)
    print("\n", res.to_string(index=False))
    res.to_csv("docs/baseline_metrics_day4.csv", index=False)


if __name__ == "__main__":
    main()