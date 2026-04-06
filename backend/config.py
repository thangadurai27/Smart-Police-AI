from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except Exception:
    load_dotenv = None


if load_dotenv is not None:
    load_dotenv(Path(__file__).resolve().parent / ".env")


class Config:
    ROOT_DIR = Path(__file__).resolve().parent.parent
    DATASET_PATH = ROOT_DIR / "dataset" / "fir_texts.csv"
    FACE_DB_DIR = ROOT_DIR / "dataset" / "face_db"
    CASE_DB_PATH = ROOT_DIR / "backend" / "data" / "case_history.db"
    MODEL_PATH = ROOT_DIR / "model" / "fir_lstm_model.h5"
    MODEL_PATH_FALLBACK = ROOT_DIR / "model" / "fir_lstm_model.keras"
    TOKENIZER_PATH = ROOT_DIR / "model" / "tokenizer.pkl"
    ENCODER_PATH = ROOT_DIR / "model" / "encoder.pkl"
    FRONTEND_DIR = ROOT_DIR / "frontend"

    VOCAB_SIZE = int(os.getenv("VOCAB_SIZE", "5000"))
    MAX_LEN = int(os.getenv("MAX_LEN", "40"))

    OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
    GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
    FACE_MATCH_THRESHOLD = float(os.getenv("FACE_MATCH_THRESHOLD", "0.6"))
    YOLO_MODEL_PATH = os.getenv("YOLO_MODEL_PATH", "yolov8n.pt").strip()
    WEAPON_CONFIDENCE_THRESHOLD = float(os.getenv("WEAPON_CONFIDENCE_THRESHOLD", "0.25"))

    HOST = os.getenv("HOST", "0.0.0.0")
    PORT = int(os.getenv("PORT", "5000"))
    DEBUG = os.getenv("DEBUG", "true").lower() == "true"
