# Model Notes: Day 4 Baseline

## Method

- Features from location (zone, locality) and property details (BHK, carpet
  area, bathrooms, balcony, age, floor, parking, furnishing, possession
  status, facing).
- Target: log of price per carpet sqft.
- Split 80/20 by project (6,915 train, 1,794 test) to avoid near-duplicate
  flats appearing in both sets.
- Compared 4 models: global median, locality median, Ridge, Random Forest.

## Observations

1. Location explains most of the price. Predicting the median of the flat's
   locality cut the error from 55.9% to 17.4% MAPE (real carpet rows).
2. Random Forest was the best model but only slightly: 14.5% MAPE, 62.9% of
   flats within +/-15%, R2 = 0.87, against 15.2% for Ridge and 17.4% for the
   locality median. The extra property features add modest value.
3. Rows with real carpet area are predicted better than rows with estimated
   area (MAPE 14.5% vs 15.9% overall), so estimated carpet areas add noise.

## Limitations / next step

- About 37% of flats fall outside +/-15%, so the fair range must come from
  measured error, not a fixed percentage.
- The data lacks station distance and amenities, which are likely the next
  gain. Prices are asking prices, not sale prices.
