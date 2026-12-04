from predict import predict_range

# Zones with too little training data (see SPEC.md)
LOW_DATA_ZONES = {"Thane", "Navi Mumbai", "Other"}


def _cr(pps, area):
    return round(pps * area / 1e7, 2)


def fair_range(bundle, listing):
    r = predict_range(bundle, listing)
    if r["zone"] in LOW_DATA_ZONES:
        return {"zone": r["zone"], "status": "INSUFFICIENT_DATA",
                "message": "Not enough listings in this zone for a reliable estimate."}
    area = float(listing["carpet_sqft"])
    return {"zone": r["zone"], "status": "ESTIMATED",
            "fair_pps": r["fair_pps"],
            "fair_price_cr": _cr(r["fair_pps"], area),
            "range_pps": [r["low_pps"], r["high_pps"]],
            "range_cr": [_cr(r["low_pps"], area), _cr(r["high_pps"], area)],
            "confidence": r["confidence"]}


def evaluate(bundle, listing, asking_price):
    est = fair_range(bundle, listing)
    if est["status"] == "INSUFFICIENT_DATA":
        return {**est, "verdict": "INSUFFICIENT_DATA",
                "advice": "Manual review: no reliable price range for this area yet."}
    area = float(listing["carpet_sqft"])
    pps = asking_price / area
    low, high = est["range_pps"]
    delta = round((pps / est["fair_pps"] - 1) * 100)
    if pps > high:
        verdict = "OVERPRICED"
        advice = (f"Suggest between Rs {est['fair_price_cr']:.2f} Cr (estimate) "
                  f"and Rs {est['range_cr'][1]:.2f} Cr (upper limit)")
    elif pps < low:
        verdict = "REVIEW"
        advice = "Unusually low: possible data error or bait listing; manual check"
    else:
        verdict = "OK"
        advice = f"Within range, {delta:+d}% vs the model estimate"
    return {**est, "verdict": verdict, "asking_price_cr": round(asking_price / 1e7, 2),
            "asking_pps": round(pps), "vs_fair_pct": delta, "advice": advice}

def decide_status(gate, duplicate_id=None):
    """Returns (status, reason). Statuses: live, rejected, pending_review."""
    verdict = gate["verdict"]
    if verdict == "OVERPRICED":
        return "rejected", gate["advice"]
    if duplicate_id:
        return "pending_review", f"Possible duplicate of listing #{duplicate_id}"
    if verdict == "OK":
        return "live", gate["advice"]
    return "pending_review", gate["advice"]   # REVIEW or INSUFFICIENT_DATA