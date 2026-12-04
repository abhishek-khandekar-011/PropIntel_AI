## Day 5: Cross-validation and fair range

- 5-fold CV grouped by project; candidates: Ridge, Random Forest, XGBoost.
- Best model: XGBoost (MAPE 14.0% on real-carpet rows, 64.5% within +/-15%,
  R2 0.884). Random Forest was close (14.4%), Ridge 15.8%. XGBoost's edge is
  under half a point, so the two are roughly equal.
- Day 4's single-split result (RF 14.5%) matched the CV result (14.4%), so
  the estimate is stable.
- Rows with estimated carpet area have higher error (XGBoost 15.5% on all
  rows vs 14.0% on real-carpet rows).
- Fair range = middle 80% of out-of-fold errors: x0.81 to x1.24 for known
  localities (n = 5,825), x0.72 to x1.31 for rare localities (n = 205, so
  this band is less certain).
