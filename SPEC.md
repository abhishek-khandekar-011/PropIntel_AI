# PropIntel_AI: Spec

## Goal

AI PropTech platform for Mumbai & MMR that (1) verifies listing
authenticity, (2) validates price vs. fair market range, (3) advises
buyers/renters on areas via chatbot.

## Modules

1. Fair Price Engine: ML model, predicts price/sqft + fair range
2. Price Gate: API that accepts/rejects a listing price, suggests fix
3. Listing Verifier: duplicate-image hash, blur/watermark, EXIF
4. Area Advisor: RAG chatbot with area pros/cons, commute info
5. UI: Streamlit (seller flow + buyer flow)

## Stack

Python, pandas, scikit-learn, XGBoost, FastAPI, SQLite, Streamlit,
OpenCV, imagehash, Folium

## Zones

## Zones (v1 data coverage)

Well covered: Western Suburbs, Central/Harbour, Extended MMR, Island City
Low data: Thane (about 65 rows). Show "insufficient data" instead of a price range.
Out of scope until a second dataset is added: Navi Mumbai (1 row)

## Core schema (listings)

id, locality, zone, city, bhk, carpet_sqft, price, price_type
(rent/sale), floor, total_floors, age_years, furnishing, amenities,
dist_station_km, lat, lng, posted_date

## Rules

- Normalise all areas to carpet sqft
- Target = price per carpet sqft
- Never commit raw data or API keys
- One module per session; write tests for each endpoint
