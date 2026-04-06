from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

from model.utils import extract_text_features


ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT_DIR / "dataset" / "incidents.csv"
MODEL_PATH = ROOT_DIR / "model" / "smart_police_model.keras"


def load_dataset(path: Path) -> tuple[np.ndarray, np.ndarray]:
    features = []
    labels = []

    with path.open("r", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            text_vec = extract_text_features(row["incident_text"])
            edge_density = float(row["image_edge_density"])
            brightness = float(row["image_brightness"])
            contrast = abs(0.5 - brightness) * 2.0

            feature_row = text_vec + [edge_density, brightness, contrast]
            features.append(feature_row)
            labels.append(int(row["label"]))

    return np.array(features, dtype=np.float32), np.array(labels, dtype=np.int32)


def build_model() -> keras.Model:
    model = keras.Sequential(
        [
            keras.layers.Input(shape=(6,)),
            keras.layers.Dense(16, activation="relu"),
            keras.layers.Dense(12, activation="relu"),
            keras.layers.Dense(3, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.01),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main() -> None:
    tf.random.set_seed(42)
    np.random.seed(42)

    x, y = load_dataset(DATASET_PATH)
    model = build_model()

    model.fit(x, y, epochs=120, batch_size=4, verbose=0)
    loss, accuracy = model.evaluate(x, y, verbose=0)
    model.save(MODEL_PATH)

    print(f"Training complete. Loss: {loss:.4f}, Accuracy: {accuracy:.4f}")
    print(f"Saved model to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
