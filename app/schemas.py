from __future__ import annotations

from typing import Dict, List

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    """Schema for Iris feature inputs."""

    sepal_length: float = Field(..., description="Sepal length in cm")
    sepal_width: float = Field(..., description="Sepal width in cm")
    petal_length: float = Field(..., description="Petal length in cm")
    petal_width: float = Field(..., description="Petal width in cm")


class PredictResponse(BaseModel):
    """Prediction result with class and probabilities."""

    label: str
    probabilities: Dict[str, float]


class TrainResponse(BaseModel):
    """Response after training/retraining the model."""

    message: str
    classes: List[str]

