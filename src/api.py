from typing import Literal

import json
import logging
import time
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("api")
app = FastAPI(title="Term deposit targeting service")
model = joblib.load("models/model.joblib")


class Client(BaseModel):
    age: int = Field(ge=18, le=100)
    job: Literal[
        "admin.", "blue-collar", "entrepreneur", "housemaid", "management",
        "retired", "self-employed", "services", "student", "technician",
        "unemployed", "unknown",
    ]
    marital: Literal["divorced", "married", "single", "unknown"]
    education: Literal[
        "basic.4y", "basic.6y", "basic.9y", "high.school", "illiterate",
        "professional.course", "university.degree", "unknown",
    ]
    default: Literal["no", "yes", "unknown"]
    housing: Literal["no", "yes", "unknown"]
    loan: Literal["no", "yes", "unknown"]
    contact: Literal["cellular", "telephone"]
    month: Literal["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
    day_of_week: Literal["mon", "tue", "wed", "thu", "fri"]
    campaign: int = Field(ge=1, le=100)
    pdays: int = Field(ge=0, le=999)
    previous: int = Field(ge=0, le=50)
    poutcome: Literal["failure", "nonexistent", "success"]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(client: Client):
    start = time.time()
    row = pd.DataFrame([client.model_dump()])
    score = model.predict_proba(row)[:, 1][0]
    ms = round((time.time() - start) * 1000, 1)
    log.info(json.dumps({"event": "predict", "score": round(float(score), 4), "month": client.month, "ms": ms}))
    return {"score": float(score)}