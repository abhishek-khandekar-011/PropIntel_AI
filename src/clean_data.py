import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import re
import numpy as np
import pandas as pd

RAW = "data/raw/mumbai_flats.csv"
OUT = "data/clean/listings_v1.csv"
DUPES = "data/clean/duplicates_v1.csv"

AREA_MIN, AREA_MAX = 150, 5000
PPS_MIN, PPS_MAX = 3000, 250000


# ---------- parsers ----------
def first_num(x):
    """First number in a string, e.g. '1,200 sq.ft' -> 1200.0"""
    m = re.search(r"\d[\d,]*\.?\d*", str(x))
    return float(m.group().replace(",", "")) if m else np.nan


def parse_price(x):
    """'3.95 Cr' -> 39500000, '19.0 L' -> 1900000"""
    s = str(x).replace("₹", "").replace(",", "").strip()
    m = re.search(r"([\d.]+)\s*(cr|crore|l|lac|lakh)", s, re.I)
    if not m:
        return np.nan
    val = float(m.group(1))
    return val * (1e7 if m.group(2).lower().startswith("c") else 1e5)


def parse_pps(x):
    """'₹25.48 K/sq.ft' -> 25480"""
    s = str(x).replace("₹", "").replace(",", "")
    m = re.search(r"([\d.]+)\s*(k|l|cr)?", s, re.I)
    if not m:
        return np.nan
    mult = {"k": 1e3, "l": 1e5, "cr": 1e7}.get((m.group(2) or "").lower(), 1)
    return float(m.group(1)) * mult


def parse_age(x):
    """'5 Year Old' -> 5. 'Ready to move' -> NaN. Implausible ages -> NaN."""
    s = str(x).lower()
    nums = [float(n) for n in re.findall(r"\d+\.?\d*", s)]
    if not nums:
        return 0.0 if ("new" in s or "under" in s) else np.nan
    age = float(np.mean(nums))
    return age if age <= 60 else np.nan


def parse_floor(x):
    s = str(x).lower()
    nums = [int(n) for n in re.findall(r"\d+", s)]
    floor = 0 if "ground" in s else (nums[0] if nums else np.nan)
    total = nums[1] if len(nums) > 1 else np.nan
    return pd.Series([floor, total])


def split_address(addr):
    parts = [p.strip() for p in str(addr).split(",") if p.strip()]
    locality = parts[-2] if len(parts) >= 2 else (parts[0] if parts else "")
    city = parts[-1] if parts else ""
    return pd.Series([locality, city])


# ---------- zones ----------
ZONES = [  # checked in this order; first match wins
    ("Extended MMR", ["mira road", "bhayandar", "vasai", "virar", "nalasopara",
                      "naigaon", "dombivli", "kalyan", "ambernath", "badlapur",
                      "palghar", "ulhasnagar", "titwala", "shahad", "boisar",
                      "bhiwandi", "mumbra", "diva", "kasheli", "saphale", "kelva"]),
    ("Navi Mumbai", ["navi mumbai", "vashi", "nerul", "belapur", "kharghar",
                     "panvel", "airoli", "ghansoli", "kopar khairane", "seawoods",
                     "ulwe", "taloja", "kamothe", "sanpada", "juinagar"]),
    ("Thane", ["thane", "ghodbunder", "kolshet", "majiwada", "kasarvadavali",
               "vartak nagar", "naupada", "balkum", "manpada", "hiranandani estate",]),
    ("Western Suburbs", ["bandra", "khar", "santacruz", "vile parle", "andheri",
                         "jogeshwari", "goregaon", "malad", "kandivali", "borivali",
                         "dahisar", "juhu", "versova", "oshiwara", "lokhandwala",
                         "sakinaka", "madh", "marol", "chakala", "poisar",
                         "charkop", "dindoshi", "manori"]),
    ("Central/Harbour", ["kurla", "ghatkopar", "vikhroli", "kanjurmarg", "bhandup",
                         "mulund", "powai", "chembur", "govandi", "mankhurd",
                         "vidyavihar", "tilak nagar", "chunabhatti", "deonar",
                         "trombay", "chandivali", "ramabai ambedkar nagar",
                         "anushakti nagar", "asalpha"]),
    ("Island City", ["colaba", "cuffe parade", "nariman", "worli", "lower parel",
                     "parel", "byculla", "mahalaxmi", "tardeo", "malabar hill",
                     "grant road", "girgaon", "prabhadevi", "dadar", "mahim",
                     "matunga", "wadala", "sion", "mazgaon", "agripada",
                     "jacob circle", "mahalakshmi", "mumbai central", "madanpura",
                     "cumballa hill", "kamathipura", "churchgate", "marine lines",
                     "charni road", "nagpada", "dongri", "breach candy", "sewri",
                     "lalbaug", "currey road", "chinchpokli", "gamdevi", "fort", "kalbadevi",]),
]


def get_zone(locality, address):
    for text in (str(locality).lower(), str(address).lower()):
        for zone, keys in ZONES:
            if any(re.search(rf"\b{re.escape(k)}\b", text) for k in keys):
                return zone
    return "Other"


# ---------- main ----------
def main():
    df = pd.read_csv(RAW)
    df.columns = df.columns.str.strip().str.lower()
    n0 = len(df)

    out = pd.DataFrame()
    out["project_name"] = df["project_name"]
    out[["locality", "city"]] = df["address"].apply(split_address)
    out["zone"] = [get_zone(l, a) for l, a in zip(out["locality"], df["address"])]
    out["bhk"] = df["flat_type"].apply(first_num).fillna(df["bedrooms"].apply(first_num))
    out["bathrooms"] = df["bathrooms"].apply(first_num)
    out["balcony"] = df["balcony"].apply(first_num).fillna(0)
    out["carpet_sqft"] = df["carpet_area"].apply(first_num)
    out["buildup_sqft"] = df["buildup_area"].apply(first_num)
    out["price"] = df["price"].apply(parse_price)
    out["pps_listed"] = df["avg_price_sqft"].apply(parse_pps)
    out["age_years"] = df["age_of_property"].apply(parse_age)
    out[["floor", "total_floors"]] = df["which_floor"].apply(parse_floor)
    out["possession_status"] = df["possesion_status"]
    out["furnishing"] = df["furnicing"].fillna("Unknown")
    out["facing"] = df["facing"].fillna("Unknown")
    out["parking_count"] = df["parking"].apply(first_num).fillna(0)
    out["brokerage"] = df["brokrage"]
    out["about_property"] = df["about_property"]

    # 1. invalid carpet area -> estimate from built-up area (flagged)
    valid = out["carpet_sqft"].between(AREA_MIN, AREA_MAX)
    bu_ok = out["buildup_sqft"].between(AREA_MIN, 6000)
    ratio = (out.loc[valid & bu_ok, "carpet_sqft"]
             / out.loc[valid & bu_ok, "buildup_sqft"]).median()
    out["carpet_estimated"] = False
    if 0.5 < ratio < 1.0:
        est = (~valid) & bu_ok
        out.loc[est, "carpet_sqft"] = (out.loc[est, "buildup_sqft"] * ratio).round(0)
        out["carpet_estimated"] = est
        print(f"carpet/buildup ratio={ratio:.2f} | estimated rows={est.sum()}")
    else:
        print(f"WARNING: carpet/buildup ratio={ratio:.2f} looks wrong; "
              "fallback NOT applied. Inspect raw carpet_area values.")

    # 2. drop rows missing essentials, log duplicates, then drop them
    out = out.dropna(subset=["price", "carpet_sqft", "bhk"])
    print("after dropna:", len(out))
    out["bathrooms"] = out["bathrooms"].fillna(out["bathrooms"].median())

    dup_cols = ["project_name", "locality", "bhk", "carpet_sqft", "price"]
    dup_mask = out.duplicated(subset=dup_cols, keep="first")
    out[dup_mask].drop(columns=["about_property"]).to_csv(DUPES, index=False)
    out = out[~dup_mask]
    print("after dedupe:", len(out), f"(duplicates logged: {dup_mask.sum()})")

    # 3. target: price per CARPET sqft
    out["price_per_sqft"] = (out["price"] / out["carpet_sqft"]).round(0)
    print("median(price_per_sqft / pps_listed):",
          round((out["price_per_sqft"] / out["pps_listed"]).median(), 2))

    # 4. sanity filters (with diagnostics)
    bad_area = ~out["carpet_sqft"].between(AREA_MIN, AREA_MAX)
    bad_pps = ~out["price_per_sqft"].between(PPS_MIN, PPS_MAX)
    print("bad area:", bad_area.sum(), "| bad pps:", bad_pps.sum(),
          "| both:", (bad_area & bad_pps).sum())
    before = len(out)
    out = out[~bad_area & ~bad_pps]
    print(f"Rows: raw={n0}, after cleaning={len(out)}, "
          f"outliers removed={before - len(out)}")

    out.to_csv(OUT, index=False)
    print(f"Saved {OUT}  shape={out.shape}\n")

    # 5. summaries
    print(out[["price", "carpet_sqft", "price_per_sqft", "age_years"]]
          .describe().round(0))
    zc = out["zone"].value_counts()
    print("\nZones:\n", zc)
    print("Low-data zones (<100 rows):", zc[zc < 100].index.tolist())
    print("\nTop localities:\n", out["locality"].value_counts().head(15))
    print("\nUnmapped ('Other') localities:\n",
          out.loc[out["zone"] == "Other", "locality"].value_counts().head(15))
    print("\nEstimated carpet rows kept:", int(out["carpet_estimated"].sum()))


if __name__ == "__main__":
    main()