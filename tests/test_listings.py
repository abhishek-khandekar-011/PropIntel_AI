import pytest
from fastapi.testclient import TestClient

from api.main import app

LISTING = {"locality": "Powai", "bhk": 2, "carpet_sqft": 700, "bathrooms": 2,
           "balcony": 1, "age_years": 5, "floor": 8, "total_floors": 20,
           "parking_count": 1}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("PROPINTEL_DB", str(tmp_path / "test.db"))   # fresh DB per test
    with TestClient(app) as c:
        yield c


def fair_cr(client, listing=LISTING):
    return client.post("/predict", json=listing).json()["fair_price_cr"]


def submit(client, price, listing=LISTING, **extra):
    return client.post("/listings",
                       json={"listing": listing, "asking_price": price, **extra})


def test_fair_price_goes_live(client):
    r = submit(client, fair_cr(client) * 1e7)
    assert r.status_code == 201
    assert r.json()["status"] == "live" and r.json()["edit_token"]
    assert client.get("/listings").json()["count"] == 1


def test_overpriced_is_rejected_and_hidden(client):
    r = submit(client, fair_cr(client) * 3e7).json()
    assert r["status"] == "rejected"
    assert client.get("/listings").json()["count"] == 0
    assert client.get(f"/listings/{r['id']}").status_code == 404
    owner = client.get(f"/listings/{r['id']}", headers={"x-edit-token": r["edit_token"]})
    assert owner.status_code == 200 and owner.json()["status"] == "rejected"


def test_resubmit_with_fair_price_goes_live(client):
    r = submit(client, fair_cr(client) * 3e7).json()
    u = client.put(f"/listings/{r['id']}/price",
                   json={"asking_price": fair_cr(client) * 1e7},
                   headers={"x-edit-token": r["edit_token"]})
    assert u.status_code == 200 and u.json()["status"] == "live"
    assert client.get(f"/listings/{r['id']}").status_code == 200


def test_wrong_or_missing_token_is_forbidden(client):
    r = submit(client, fair_cr(client) * 1e7).json()
    body = {"asking_price": fair_cr(client) * 1e7}
    bad = client.put(f"/listings/{r['id']}/price", json=body,
                     headers={"x-edit-token": "wrong"})
    none = client.put(f"/listings/{r['id']}/price", json=body)
    assert bad.status_code == 403 and none.status_code == 403


def test_duplicate_goes_to_review(client):
    price = fair_cr(client) * 1e7
    first = submit(client, price, project_name="Test Heights").json()
    second = submit(client, price, project_name="Test Heights").json()
    assert first["status"] == "live"
    assert second["status"] == "pending_review"
    assert "duplicate" in second["status_reason"].lower()


def test_low_data_zone_goes_to_review(client):
    r = submit(client, 1.5e7, listing={**LISTING, "locality": "Vashi"}).json()
    assert r["status"] == "pending_review"


def test_filters(client):
    submit(client, fair_cr(client) * 1e7)
    assert client.get("/listings?locality=powai").json()["count"] == 1
    assert client.get("/listings?bhk=3").json()["count"] == 0
    assert client.get("/listings?locality=Andheri West").json()["count"] == 0