from __future__ import annotations

import logging
from typing import Dict

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .model import iris_model_service
from .schemas import PredictRequest, PredictResponse, TrainResponse


logging.basicConfig(level=logging.INFO)
LOGGER = logging.getLogger(__name__)

app = FastAPI(title="Simple Iris ML API", version="0.1.0")


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def load_model() -> None:
    iris_model_service.load_or_train()


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "hello vivek"}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    if not iris_model_service.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    label, probabilities = iris_model_service.predict(
        [
            request.sepal_length,
            request.sepal_width,
            request.petal_length,
            request.petal_width,
        ]
    )
    return PredictResponse(label=label, probabilities=probabilities)


@app.post("/retrain", response_model=TrainResponse)
def retrain() -> TrainResponse:
    classes = iris_model_service.retrain()
    return TrainResponse(message="Model retrained", classes=classes)


@app.get("/")
def root() -> Dict[str, str]:
    return {"message": "Vaa da bunda"}


