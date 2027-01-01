"""FastAPI service: predict remaining useful life from raw sensor readings."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

OUT = Path(__file__).resolve().parent.parent / "artifacts"
WINDOW = 30
RUL_CAP = 125

prep = joblib.load(OUT / "preprocess.joblib")
model = tf.keras.models.load_model(OUT / "lstm.keras")
FEATURES = prep["features"]

app = FastAPI(title="Engine RUL API")


class EngineHistory(BaseModel):
    # one dict per cycle, oldest first, e.g. {"s2": 642.1, "s3": 1589.7, ...}
    cycles: list[dict[str, float]] = Field(min_length=1)


@app.get("/health")
def health():
    return {"status": "ok", "sensors": FEATURES, "window": WINDOW}


@app.post("/predict")
def predict(history: EngineHistory):
    df = pd.DataFrame(history.cycles[-WINDOW:])
    missing = [s for s in FEATURES if s not in df or df[s].isna().any()]
    if missing:
        raise HTTPException(422, f"Missing sensor values: {missing}")

    values = prep["scaler"].transform(df[FEATURES])
    if len(values) < WINDOW:  # same padding as in training
        pad = np.repeat(values[:1], WINDOW - len(values), axis=0)
        values = np.vstack([pad, values])

    pred = model.predict(values[None].astype(np.float32), verbose=0)[0, 0]
    return {"predicted_rul": round(float(np.clip(pred * RUL_CAP, 0, RUL_CAP)), 1)}