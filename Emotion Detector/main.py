from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from preprocess import clean_text

BASE = Path(__file__).parent
MODEL_PATH = BASE / "model_new.joblib"

if not MODEL_PATH.exists():
    raise SystemExit("model.joblib not found. Run `python train.py` first.")

artifact = joblib.load(MODEL_PATH)
vectorizer = artifact["vectorizer"]
model = artifact["model"]
labels = artifact["labels"]

app = FastAPI(title="Emotion Detector")


class PredictIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)


@app.post("/predict")
def predict(body: PredictIn):
    cleaned = clean_text(body.text)
    if not cleaned:
        raise HTTPException(400, "Text has no usable words after cleaning.")
    probs = model.predict_proba(vectorizer.transform([cleaned]))[0]
    scores = {labels[int(c)]: float(p) for c, p in zip(model.classes_, probs)}
    top = max(scores, key=scores.get)
    return {"emotion": top, "confidence": scores[top], "scores": scores}


@app.get("/health")
def health():
    return {"status": "ok"}


app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")


@app.get("/")
def index():
    return FileResponse(BASE / "static" / "index.html")
