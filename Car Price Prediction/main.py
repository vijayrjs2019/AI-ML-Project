import pickle
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

BASE = Path(__file__).parent
with open(BASE / "LinearRegressionModel.pkl", "rb") as f:
    model = pickle.load(f)

# Dropdown values come from the fitted encoder, so they always match the model
names, companies, fuels = (
    c.tolist() for c in model[0].named_transformers_["onehotencoder"].categories_
)

# The model was trained with a leftover "index" column (row number, about 0-815).
# A user has no such value, so a middle one is used.
INDEX_VALUE = 408

app = FastAPI(title="Car Price Predictor")


class Car(BaseModel):
    company: str
    name: str
    year: int = Field(ge=1995, le=2019)
    kms_driven: int = Field(ge=0, le=500_000)
    fuel_type: str


@app.get("/")
def home():
    return FileResponse(BASE / "static" / "index.html")


@app.get("/options")
def options():
    models = {c: [n for n in names if n.split()[0] == c] for c in companies}
    return {"models": models, "fuels": fuels}


@app.post("/predict")
def predict(car: Car):
    if car.company not in companies or car.name not in names or car.fuel_type not in fuels:
        raise HTTPException(422, "Unknown company, model or fuel type")
    if car.name.split()[0] != car.company:
        raise HTTPException(422, "That model does not belong to this company")
    row = pd.DataFrame([{"index": INDEX_VALUE, **car.model_dump()}])
    price = float(model.predict(row[list(model.feature_names_in_)])[0])
    # A linear model can go below zero for old, high-mileage cars
    return {"price": round(price) if price > 0 else None}
