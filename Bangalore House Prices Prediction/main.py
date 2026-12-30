import pickle
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

BASE = Path(__file__).parent
with open(BASE / "RidgeModel.pkl", "rb") as f:
    model = pickle.load(f)

locations = model[0].named_transformers_["onehotencoder"].categories_[0].tolist()

app = FastAPI(title="Bangalore House Price Predictor")


class House(BaseModel):
    location: str
    total_sqft: float = Field(ge=300, le=30000)
    bath: int = Field(ge=1, le=16)
    bhk: int = Field(ge=1, le=16)


@app.get("/")
def home():
    return FileResponse(BASE / "static" / "index.html")


@app.get("/locations")
def get_locations():
    return locations


@app.post("/predict")
def predict(house: House):
    if house.location not in locations:
        raise HTTPException(422, "Choose a location from the list")
    # Training data kept only homes with at least 300 sq ft per bedroom
    if house.total_sqft / house.bhk < 300:
        raise HTTPException(422, "Allow at least 300 sq ft per bedroom")
    price = float(model.predict(pd.DataFrame([house.model_dump()]))[0])  # in lakh
    return {"price_lakh": round(price, 2) if price > 0 else None}
