import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import hashlib
import hmac
import json
import secrets
import sys
from contextlib import asynccontextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field, model_validator

from api import db
from predict import load_bundle
from price_gate import fair_range, evaluate, decide_status

DATA_NOTE = ("Estimates come from a historical listings snapshot, not live "
             "prices, and reflect asking prices, not registered sale values.")
state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["bundle"] = load_bundle(ROOT / "models" / "price_model.pkl")
    state["db_path"] = (os.environ.get("PROPINTEL_DB")
                        or str(ROOT / "data" / "propintel.db"))
    db.init_db(state["db_path"])
    yield
    state.clear()


app = FastAPI(title="PropIntel_AI API", version="0.2.0", lifespan=lifespan)


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")


# ---------- request models ----------
class Listing(BaseModel):
    locality: str = Field(..., min_length=2, max_length=60, examples=["Powai"])
    bhk: int = Field(..., ge=1, le=10)
    carpet_sqft: float = Field(..., ge=150, le=5000)
    bathrooms: float | None = Field(None, ge=0, le=10)
    balcony: float | None = Field(0, ge=0, le=10)
    age_years: float | None = Field(None, ge=0, le=60)
    floor: int | None = Field(None, ge=0, le=100)
    total_floors: int | None = Field(None, ge=1, le=100)
    parking_count: int | None = Field(0, ge=0, le=10)
    furnishing: str | None = None
    possession_status: str | None = None
    facing: str | None = None

    @model_validator(mode="after")
    def floor_within_building(self):
        if (self.floor is not None and self.total_floors is not None
                and self.floor > self.total_floors):
            raise ValueError("floor cannot be higher than total_floors")
        return self


class ValidateRequest(BaseModel):
    listing: Listing
    asking_price: float = Field(..., ge=5e5, le=1e10, description="Total price in rupees")


class SubmitRequest(ValidateRequest):
    project_name: str | None = Field(None, max_length=80)


class PriceUpdate(BaseModel):
    asking_price: float = Field(..., ge=5e5, le=1e10)


# ---------- helpers ----------
def _prepare(listing: Listing) -> dict:
    """Drop empty fields (so defaults apply) and match locality names ignoring case."""
    data = {k: v for k, v in listing.model_dump().items() if v is not None}
    canon = {l.lower(): l for l in state["bundle"]["known_localities"]}
    name = data["locality"].strip()
    data["locality"] = canon.get(name.lower(), name)
    return data


def _model_version():
    b = state["bundle"]
    return f"{b['model_name']} {b['version']}"


def _meta():
    return {"model_version": _model_version(), "note": DATA_NOTE}


def _hash(token):
    return hashlib.sha256(token.encode()).hexdigest()


def _token_ok(row, token):
    return bool(token) and hmac.compare_digest(row["token_hash"], _hash(token))


def _public(row):
    gate = json.loads(row["gate_json"])
    return {"id": row["id"], "locality": row["locality"], "zone": row["zone"],
            "project_name": row["project_name"], "bhk": row["bhk"],
            "carpet_sqft": row["carpet_sqft"], "floor": row["floor"],
            "total_floors": row["total_floors"],
            "asking_price_cr": round(row["asking_price"] / 1e7, 2),
            "asking_pps": gate.get("asking_pps"),
            "vs_fair_pct": gate.get("vs_fair_pct"),
            "fair_range_cr": gate.get("range_cr"),
            "listed_on": row["created_at"]}


def _owner(row):
    return {**_public(row), "status": row["status"],
            "status_reason": row["status_reason"],
            "gate": json.loads(row["gate_json"])}


def _decide(con, data, asking_price, exclude_id=0):
    gate = evaluate(state["bundle"], data, asking_price)
    dup = db.find_duplicate(con, data, exclude_id)
    status, reason = decide_status(gate, dup)
    return gate, status, reason


# ---------- pricing endpoints (Day 6) ----------
@app.get("/health")
def health():
    b = state["bundle"]
    return {"status": "ok", "model": b["model_name"], "version": b["version"],
            "trained_on": b["trained_on"], "rows": b["n_train"]}


@app.post("/predict")
def predict(listing: Listing):
    return {**fair_range(state["bundle"], _prepare(listing)), **_meta()}


@app.post("/validate-price")
def validate_price(req: ValidateRequest):
    return {**evaluate(state["bundle"], _prepare(req.listing), req.asking_price),
            **_meta()}


# ---------- listing endpoints (Day 7) ----------
@app.post("/listings", status_code=201)
def submit_listing(req: SubmitRequest):
    data = _prepare(req.listing)
    data["project_name"] = req.project_name.strip() if req.project_name else None
    token = secrets.token_urlsafe(16)
    with db.connect(state["db_path"]) as con:
        gate, status, reason = _decide(con, data, req.asking_price)
        ts = db.now()
        listing_id = db.insert_listing(con, {
            "created_at": ts, "updated_at": ts, "status": status,
            "status_reason": reason, "locality": data["locality"],
            "zone": gate["zone"], "project_name": data["project_name"],
            "bhk": data["bhk"], "carpet_sqft": data["carpet_sqft"],
            "floor": data.get("floor"), "total_floors": data.get("total_floors"),
            "asking_price": req.asking_price, "listing_json": json.dumps(data),
            "gate_json": json.dumps(gate), "model_version": _model_version(),
            "token_hash": _hash(token)})
    return {"id": listing_id, "status": status, "status_reason": reason,
            "gate": gate, "edit_token": token,
            "token_note": "Save this token: it is shown once and is needed to change the price.",
            **_meta()}


@app.get("/listings")
def list_listings(locality: str | None = None, zone: str | None = None,
                  bhk: int | None = Query(None, ge=1, le=10),
                  max_price_cr: float | None = Query(None, gt=0),
                  limit: int = Query(20, ge=1, le=100),
                  offset: int = Query(0, ge=0)):
    max_price = max_price_cr * 1e7 if max_price_cr is not None else None
    with db.connect(state["db_path"]) as con:
        rows = db.list_live(con, locality, zone, bhk, max_price, limit, offset)
    return {"count": len(rows), "listings": [_public(r) for r in rows], **_meta()}


@app.get("/listings/{listing_id}")
def get_listing(listing_id: int, x_edit_token: str | None = Header(None)):
    with db.connect(state["db_path"]) as con:
        row = db.get_listing(con, listing_id)
    if row is None:
        raise HTTPException(404, "Listing not found")
    owner = _token_ok(row, x_edit_token)
    if row["status"] != "live" and not owner:
        raise HTTPException(404, "Listing not found")
    return _owner(row) if owner else _public(row)


@app.put("/listings/{listing_id}/price")
def update_price(listing_id: int, body: PriceUpdate,
                 x_edit_token: str | None = Header(None)):
    with db.connect(state["db_path"]) as con:
        row = db.get_listing(con, listing_id)
        if row is None:
            raise HTTPException(404, "Listing not found")
        if not _token_ok(row, x_edit_token):
            raise HTTPException(403, "Invalid or missing edit token")
        data = json.loads(row["listing_json"])
        gate, status, reason = _decide(con, data, body.asking_price, listing_id)
        db.update_decision(con, listing_id, status, reason, body.asking_price,
                           json.dumps(gate), _model_version(), db.now())
        row = db.get_listing(con, listing_id)
    return {**_owner(row), **_meta()}