from __future__ import annotations

from typing import Dict, List

import cv2
import numpy as np


CLASS_NAMES = {0: "LOW", 1: "MEDIUM", 2: "HIGH"}
RECOMMENDATIONS = {
    0: "Log the incident and schedule routine patrol follow-up.",
    1: "Alert nearby unit and request supervisor review.",
    2: "Dispatch emergency response immediately and lock nearby perimeter.",
}


def extract_text_features(text: str) -> List[float]:
    cleaned = (text or "").strip()
    lower_text = cleaned.lower()

    high_risk_words = [
        "gun",
        "weapon",
        "attack",
        "explosion",
        "fire",
        "hostage",
        "blood",
        "help",
    ]
    medium_risk_words = ["fight", "theft", "robbery", "suspicious", "threat", "panic"]

    high_hits = sum(1 for word in high_risk_words if word in lower_text)
    medium_hits = sum(1 for word in medium_risk_words if word in lower_text)

    urgency_score = min((high_hits * 2 + medium_hits) / 8.0, 1.0)
    length_score = min(len(cleaned) / 300.0, 1.0)
    capital_ratio = min(sum(ch.isupper() for ch in cleaned) / max(len(cleaned), 1), 1.0)

    return [urgency_score, length_score, capital_ratio]


def extract_image_features(image: np.ndarray | None) -> List[float]:
    if image is None:
        return [0.0, 0.5, 0.0]

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 80, 180)

    edge_density = float(np.mean(edges > 0))
    brightness = float(np.mean(gray) / 255.0)
    contrast = float(min(np.std(gray) / 128.0, 1.0))

    return [edge_density, brightness, contrast]


def format_prediction(class_idx: int, confidence: float, features: List[float]) -> Dict[str, object]:
    return {
        "priority": CLASS_NAMES[class_idx],
        "confidence": round(confidence, 4),
        "recommendation": RECOMMENDATIONS[class_idx],
        "features": {
            "text_urgency": round(features[0], 4),
            "text_length": round(features[1], 4),
            "text_capital_ratio": round(features[2], 4),
            "image_edge_density": round(features[3], 4),
            "image_brightness": round(features[4], 4),
            "image_contrast": round(features[5], 4),
        },
    }
