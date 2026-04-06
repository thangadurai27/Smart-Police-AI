from __future__ import annotations

import csv
import pickle
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.layers import Dense, Embedding, LSTM
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer


ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT_DIR / "dataset" / "fir_texts.csv"
MODEL_PATH = ROOT_DIR / "model" / "fir_lstm_model.h5"
TOKENIZER_PATH = ROOT_DIR / "model" / "tokenizer.pkl"
ENCODER_PATH = ROOT_DIR / "model" / "encoder.pkl"

VOCAB_SIZE = 5000
MAX_LEN = 40
EMBEDDING_DIM = 64
LSTM_UNITS = 64
TEST_SIZE = 0.2
EPOCHS = 15
BATCH_SIZE = 8


def load_dataset(csv_path: Path) -> tuple[list[str], list[str]]:
    texts: list[str] = []
    labels: list[str] = []

    with csv_path.open("r", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            text = row.get("text", "").strip()
            label = row.get("crime_type", "").strip()
            if text and label:
                texts.append(text)
                labels.append(label)

    if not texts:
        raise ValueError("Dataset is empty. Check dataset/fir_texts.csv")

    return texts, labels


def tokenize_and_pad(texts: list[str], vocab_size: int, max_len: int) -> tuple[np.ndarray, Tokenizer]:
    tokenizer = Tokenizer(num_words=vocab_size, oov_token="<OOV>")
    tokenizer.fit_on_texts(texts)
    sequences = tokenizer.texts_to_sequences(texts)
    padded_sequences = pad_sequences(sequences, maxlen=max_len, padding="post", truncating="post")
    return padded_sequences, tokenizer


def encode_labels(labels: list[str]) -> tuple[np.ndarray, LabelEncoder]:
    label_encoder = LabelEncoder()
    encoded_labels = label_encoder.fit_transform(labels)
    return encoded_labels, label_encoder


def build_model(vocab_size: int, max_len: int, num_classes: int) -> Sequential:
    model = Sequential(
        [
            Embedding(input_dim=vocab_size, output_dim=EMBEDDING_DIM, input_length=max_len),
            LSTM(LSTM_UNITS),
            Dense(32, activation="relu"),
            Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def print_model_parameters(model: Sequential) -> None:
    total_params = model.count_params()
    trainable_params = int(np.sum([tf.keras.backend.count_params(w) for w in model.trainable_weights]))
    non_trainable_params = int(np.sum([tf.keras.backend.count_params(w) for w in model.non_trainable_weights]))

    print("Model Parameters:")
    print(f"Total params: {total_params}")
    print(f"Trainable params: {trainable_params}")
    print(f"Non-trainable params: {non_trainable_params}")


def predict_crime_type(
    model: Sequential,
    tokenizer: Tokenizer,
    label_encoder: LabelEncoder,
    fir_text: str,
    max_len: int = MAX_LEN,
) -> tuple[str, float]:
    sequence = tokenizer.texts_to_sequences([fir_text])
    padded = pad_sequences(sequence, maxlen=max_len, padding="post", truncating="post")
    probabilities = model.predict(padded, verbose=0)[0]
    predicted_index = int(np.argmax(probabilities))
    predicted_label = label_encoder.inverse_transform([predicted_index])[0]
    confidence = float(probabilities[predicted_index])
    return predicted_label, confidence


def main() -> None:
    np.random.seed(42)
    tf.random.set_seed(42)

    texts, labels = load_dataset(DATASET_PATH)
    x, tokenizer = tokenize_and_pad(texts, VOCAB_SIZE, MAX_LEN)
    y, label_encoder = encode_labels(labels)
    n_samples = len(y)
    n_classes = len(label_encoder.classes_)

    # Ensure test split has at least one sample per class for stratified split.
    min_test_count = n_classes
    computed_test_count = max(int(round(n_samples * TEST_SIZE)), min_test_count)
    if computed_test_count >= n_samples:
        computed_test_count = n_classes
    effective_test_size = max(computed_test_count / n_samples, TEST_SIZE)
    effective_test_size = min(effective_test_size, 0.4)

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=effective_test_size,
        random_state=42,
        stratify=y,
    )

    model = build_model(VOCAB_SIZE, MAX_LEN, len(label_encoder.classes_))
    model.fit(x_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE, validation_split=0.2, verbose=1)

    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    model.save(MODEL_PATH)
    with TOKENIZER_PATH.open("wb") as f:
        pickle.dump(tokenizer, f)
    with ENCODER_PATH.open("wb") as f:
        pickle.dump(label_encoder, f)

    print("\nTraining Complete")
    print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
    print(f"Test Loss: {test_loss:.4f}")
    print_model_parameters(model)
    print(f"Saved model to: {MODEL_PATH}")
    print(f"Saved tokenizer to: {TOKENIZER_PATH}")
    print(f"Saved label encoder to: {ENCODER_PATH}")

    print("\nSample Predictions:")
    samples = [
        "Accused attacked victim with a knife and victim died on spot",
        "Unknown men robbed the cashier at gunpoint and escaped",
        "Bike slipped on road and rider got serious injuries",
        "Gold necklace was stolen in the crowded marketplace",
    ]
    for sample in samples:
        label, confidence = predict_crime_type(model, tokenizer, label_encoder, sample)
        print(f"- Text: {sample}")
        print(f"  Predicted: {label} (confidence: {confidence:.4f})")


if __name__ == "__main__":
    main()
