from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
from tensorflow import keras

from model.utils import format_prediction, extract_image_features, extract_text_features


class DecisionSupportModel:
    def __init__(self, model_path: Path) -> None:
        self.model_path = model_path
        self.model = self._load_model()

    @property
    def is_model_loaded(self) -> bool:
        return self.model is not None

    def _load_model(self):
        if self.model_path.exists():
            return keras.models.load_model(self.model_path)
        return None

    def _fallback_inference(self, features: list[float]) -> np.ndarray:
        score = (
            0.45 * features[0]
            + 0.15 * features[1]
            + 0.1 * features[2]
            + 0.2 * features[3]
            + 0.1 * (1.0 - features[4])
        )

        if score < 0.32:
            return np.array([0.84, 0.12, 0.04], dtype=np.float32)
        if score < 0.56:
            return np.array([0.18, 0.69, 0.13], dtype=np.float32)
        return np.array([0.05, 0.16, 0.79], dtype=np.float32)

    def predict(self, text: str, image=None) -> Dict[str, object]:
        text_features = extract_text_features(text)
        image_features = extract_image_features(image)
        features = text_features + image_features

        x = np.array([features], dtype=np.float32)
        if self.model is not None:
            probs = self.model.predict(x, verbose=0)[0]
        else:
            probs = self._fallback_inference(features)

        class_idx = int(np.argmax(probs))
        confidence = float(probs[class_idx])
        response = format_prediction(class_idx, confidence, features)
        response["model_type"] = "keras_trained" if self.model is not None else "rule_based_fallback"
        return response
