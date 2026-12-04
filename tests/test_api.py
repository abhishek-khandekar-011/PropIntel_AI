import pytest
from fastapi.testclient import TestClient

from api.main import app

LISTING = {"locality": "Powai", "bhk": 2, "carpet_sqft": 700, "bathrooms": 2,
           "balcony": 1, "age_years": 5, "floor": 8, "total_floors": 20,
           "parking_count": 1}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:   # the 'with' loads the model
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_range_is_ordered(client):
    d = client.post("/predict", json=LISTING).json()
    assert d["status"] == "ESTIMATED"
    low, high = d["range_cr"]
    assert low < d["fair_price_cr"] < high


def test_locality_case_insensitive(client):
    a = client.post("/predict", json=LISTING).json()
    b = client.post("/predict", json={**LISTING, "locality": "powai"}).json()
    assert a["fair_price_cr"] == b["fair_price_cr"]


def test_verdicts(client):
    fair = client.post("/predict", json=LISTING).json()["fair_price_cr"]

    def verdict(price):
        body = {"listing": LISTING, "asking_price": price}
        return client.post("/validate-price", json=body).json()["verdict"]

    assert verdict(fair * 1e7) == "OK"
    assert verdict(fair * 3e7) == "OVERPRICED"
    assert verdict(fair * 0.3e7) == "REVIEW"


def test_low_data_zone(client):
    d = client.post("/predict", json={**LISTING, "locality": "Vashi"}).json()
    assert d["status"] == "INSUFFICIENT_DATA"


@pytest.mark.parametrize("bad", [
    {"carpet_sqft": 50},
    {"floor": 30, "total_floors": 20},
    {"bhk": 0},
])
def test_invalid_input_rejected(client, bad):
    assert client.post("/predict", json={**LISTING, **bad}).status_code == 422