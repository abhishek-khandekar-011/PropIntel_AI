import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import sys
from contextlib import asynccontextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from fastapi import FastAPI
from pydantic import BaseModel, Field, model_validator

from predict import load_bundle
from price_gate import fair_range, evaluate

DATA_NOTE = ("Estimates come from a historical listings snapshot, not live "
             "prices, and reflect asking prices, not registered sale values.")
state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["bundle"] = load_bundle(ROOT / "models" / "price_model.pkl")
    yield
    state.clear()


app = FastAPI(title="PropIntel_AI API", version="0.1.0", lifespan=lifespan)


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


def _prepare(listing: Listing) -> dict:
    """Drop empty fields (so defaults apply) and match locality names ignoring case."""
    data = {k: v for k, v in listing.model_dump().items() if v is not None}
    canon = {l.lower(): l for l in state["bundle"]["known_localities"]}
    name = data["locality"].strip()
    data["locality"] = canon.get(name.lower(), name)
    return data


def _meta():
    b = state["bundle"]
    return {"model_version": f"{b['model_name']} {b['version']}", "note": DATA_NOTE}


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