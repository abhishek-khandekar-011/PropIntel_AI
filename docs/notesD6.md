## API

Run: `python -m uvicorn api.main:app --port 8000`, then open `/docs`.

| Endpoint             | Purpose                                                                   |
| -------------------- | ------------------------------------------------------------------------- |
| GET /health          | Model name, version, training date                                        |
| POST /predict        | Fair price and range for a flat                                           |
| POST /validate-price | Verdict on an asking price (OK / OVERPRICED / REVIEW / INSUFFICIENT_DATA) |

Test: `python -m pytest -q`
