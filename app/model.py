from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


LOGGER = logging.getLogger(__name__)


MODEL_DIR = Path("app_data")
MODEL_PATH = MODEL_DIR / "iris_rf.joblib"


@dataclass
class TrainedModel:
    classifier: RandomForestClassifier
    class_names: List[str]

    def predict(self, features: np.ndarray) -> Tuple[int, np.ndarray]:
        probabilities = self.classifier.predict_proba(features)[0]
        label_index = int(np.argmax(probabilities))
        return label_index, probabilities


class IrisModelService:
    def __init__(self) -> None:
        self._model: Optional[TrainedModel] = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def class_names(self) -> List[str]:
        if not self._model:
            return []
        return self._model.class_names

    def load_or_train(self) -> None:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        if MODEL_PATH.exists():
            LOGGER.info("Loading model from %s", MODEL_PATH)
            bundle = joblib.load(MODEL_PATH)
            self._model = TrainedModel(
                classifier=bundle["classifier"], class_names=bundle["class_names"]
            )
            return

        LOGGER.info("Training new RandomForest on Iris dataset")
        iris = load_iris()
        X = iris.data
        y = iris.target
        class_names = iris.target_names.tolist()

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        clf = RandomForestClassifier(n_estimators=200, random_state=42)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        LOGGER.info("Validation accuracy: %.3f", acc)

        joblib.dump({"classifier": clf, "class_names": class_names}, MODEL_PATH)
        LOGGER.info("Saved model to %s", MODEL_PATH)

        self._model = TrainedModel(classifier=clf, class_names=class_names)
#[6.0, 2.2, 4.0, 1.0]
    def predict(self, features: List[float]) -> Tuple[str, Dict[str, float]]:
        if not self._model:
            raise RuntimeError("Model not loaded")

        feature_array = np.array(features, dtype=float).reshape(1, -1)
        label_index, probabilities = self._model.predict(feature_array)
        label_name = self._model.class_names[label_index]
        probs_by_class: Dict[str, float] = {
            name: float(prob) for name, prob in zip(self._model.class_names, probabilities)
        }
        return label_name, probs_by_class

    def retrain(self) -> List[str]:
        # For demo, just retrain from scratch on iris again
        LOGGER.info("Retraining model from scratch")
        MODEL_PATH.unlink(missing_ok=True)
        self._model = None
        self.load_or_train()
        return self.class_names


# Singleton service
iris_model_service = IrisModelService()

