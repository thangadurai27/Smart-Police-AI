from __future__ import annotations

import base64
import csv
import json
import os
import pickle
import re
import sqlite3
from pathlib import Path

import numpy as np
import requests

try:
    from sklearn.preprocessing import LabelEncoder
except Exception:
    LabelEncoder = None

try:
    import cv2

    CV2_AVAILABLE = True
except Exception:
    cv2 = None
    CV2_AVAILABLE = False

try:
    import face_recognition

    FACE_RECOGNITION_AVAILABLE = True
except Exception:
    face_recognition = None
    FACE_RECOGNITION_AVAILABLE = False

try:
    from ultralytics import YOLO

    YOLO_AVAILABLE = True
except Exception:
    YOLO = None
    YOLO_AVAILABLE = False

try:
    from tensorflow import keras
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from tensorflow.keras.preprocessing.text import Tokenizer

    TF_AVAILABLE = True
except Exception:
    keras = None
    pad_sequences = None
    Tokenizer = None
    TF_AVAILABLE = False

try:
    from openai import OpenAI

    OPENAI_SDK_AVAILABLE = True
except Exception:
    OpenAI = None
    OPENAI_SDK_AVAILABLE = False

try:
    import google.generativeai as genai

    GEMINI_SDK_AVAILABLE = True
except Exception:
    genai = None
    GEMINI_SDK_AVAILABLE = False


class SimpleLabelEncoder:
    def __init__(self) -> None:
        self.classes_: np.ndarray = np.array([])

    def fit(self, labels: list[str]) -> "SimpleLabelEncoder":
        self.classes_ = np.array(sorted(set(labels)))
        return self

    def inverse_transform(self, indices: list[int]) -> np.ndarray:
        return np.array([self.classes_[index] for index in indices])


class SmartPoliceService:
    LOCATION_COORDS = {
        "delhi": (28.6139, 77.2090),
        "new delhi": (28.6139, 77.2090),
        "mumbai": (19.0760, 72.8777),
        "pune": (18.5204, 73.8567),
        "nagpur": (21.1458, 79.0882),
        "nashik": (19.9975, 73.7898),
        "kolkata": (22.5726, 88.3639),
        "howrah": (22.5958, 88.2636),
        "chennai": (13.0827, 80.2707),
        "coimbatore": (11.0168, 76.9558),
        "bengaluru": (12.9716, 77.5946),
        "bangalore": (12.9716, 77.5946),
        "mysuru": (12.2958, 76.6394),
        "hyderabad": (17.3850, 78.4867),
        "secunderabad": (17.4399, 78.4983),
        "ahmedabad": (23.0225, 72.5714),
        "surat": (21.1702, 72.8311),
        "jaipur": (26.9124, 75.7873),
        "lucknow": (26.8467, 80.9462),
        "kanpur": (26.4499, 80.3319),
        "bhopal": (23.2599, 77.4126),
        "indore": (22.7196, 75.8577),
        "patna": (25.5941, 85.1376),
        "ranchi": (23.3441, 85.3096),
        "noida": (28.5355, 77.3910),
        "gurugram": (28.4595, 77.0266),
        "chandigarh": (30.7333, 76.7794),
    }
    WEAPON_LABEL_KEYWORDS = {
        "gun",
        "pistol",
        "handgun",
        "rifle",
        "shotgun",
        "revolver",
        "firearm",
        "weapon",
        "knife",
        "dagger",
        "machete",
        "sword",
        "scissors",
        "baseball bat",
    }

    def __init__(
        self,
        dataset_path: Path,
        face_db_dir: Path,
        case_db_path: Path,
        model_path: Path,
        model_path_fallback: Path,
        tokenizer_path: Path,
        encoder_path: Path,
        vocab_size: int,
        max_len: int,
        face_match_threshold: float,
        yolo_model_path: str,
        weapon_confidence_threshold: float,
        openai_api_key: str,
        openai_model: str,
        gemini_api_key: str,
        gemini_model: str,
    ) -> None:
        self.dataset_path = dataset_path
        self.face_db_dir = face_db_dir
        self.case_db_path = case_db_path
        self.model_path = model_path
        self.model_path_fallback = model_path_fallback
        self.tokenizer_path = tokenizer_path
        self.encoder_path = encoder_path
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.face_match_threshold = face_match_threshold
        self.yolo_model_path = yolo_model_path
        self.weapon_confidence_threshold = weapon_confidence_threshold
        self.openai_model = openai_model
        self.gemini_model_name = gemini_model
        self.gemini_api_key = gemini_api_key
        self.gemini_enabled = bool(gemini_api_key)

        # Avoid inherited proxy settings causing external API connection issues.
        os.environ.pop("http_proxy", None)
        os.environ.pop("https_proxy", None)
        os.environ.pop("HTTP_PROXY", None)
        os.environ.pop("HTTPS_PROXY", None)
        self.http = requests.Session()
        self.http.trust_env = False

        self.tokenizer, self.label_encoder, self.preprocessing_source = self._initialize_preprocessing()
        self.model, self.model_source_loaded = self._load_model()
        self.openai_client = (
            OpenAI(api_key=openai_api_key)
            if OPENAI_SDK_AVAILABLE and openai_api_key
            else None
        )
        self.face_cascade = None
        if CV2_AVAILABLE:
            self.face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
        self.known_face_encodings: list[np.ndarray] = []
        self.known_face_names: list[str] = []
        self.known_faces_count = 0
        self.face_db_source = "not_loaded"
        self._load_known_faces()
        self.yolo_model, self.yolo_source = self._load_yolo_model()
        self._initialize_case_database()

    def _load_training_texts_and_labels(self) -> tuple[list[str], list[str]]:
        texts: list[str] = []
        labels: list[str] = []

        with self.dataset_path.open("r", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            for row in reader:
                text = row.get("text", "").strip()
                label = row.get("crime_type", "").strip()
                if text and label:
                    texts.append(text)
                    labels.append(label)
        if not labels:
            raise ValueError(f"Dataset is empty or invalid: {self.dataset_path}")
        return texts, labels

    def _load_saved_preprocessing(self):
        if not self.tokenizer_path.exists() or not self.encoder_path.exists():
            return None, None
        try:
            with self.tokenizer_path.open("rb") as f:
                tokenizer = pickle.load(f)
            with self.encoder_path.open("rb") as f:
                label_encoder = pickle.load(f)
            return tokenizer, label_encoder
        except Exception:
            return None, None

    def _initialize_preprocessing(self):
        saved_tokenizer, saved_encoder = self._load_saved_preprocessing()
        if saved_encoder is not None:
            return saved_tokenizer, saved_encoder, "saved_pickle_files"

        texts, labels = self._load_training_texts_and_labels()
        tokenizer = None
        if TF_AVAILABLE and Tokenizer is not None:
            tokenizer = Tokenizer(num_words=self.vocab_size, oov_token="<OOV>")
            tokenizer.fit_on_texts(texts)
        label_encoder = (LabelEncoder() if LabelEncoder is not None else SimpleLabelEncoder())
        label_encoder.fit(labels)
        return tokenizer, label_encoder, "dataset_fallback_fit"

    def _load_model(self):
        if not TF_AVAILABLE:
            return None, "tensorflow_not_available"
        if self.model_path.exists():
            return keras.models.load_model(self.model_path), str(self.model_path.name)
        if self.model_path_fallback.exists():
            return keras.models.load_model(self.model_path_fallback), str(self.model_path_fallback.name)
        return None, "model_not_found"

    def _load_yolo_model(self):
        if not YOLO_AVAILABLE:
            return None, "ultralytics_not_available"
        try:
            model = YOLO(self.yolo_model_path)
            return model, self.yolo_model_path
        except Exception as exc:
            return None, f"yolo_load_failed:{exc}"

    def _get_case_db_connection(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.case_db_path, timeout=5)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize_case_database(self) -> None:
        self.case_db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._get_case_db_connection() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS case_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    fir_text TEXT NOT NULL,
                    predicted_crime_type TEXT,
                    confidence REAL,
                    confidence_percent REAL,
                    risk_level TEXT,
                    model_source TEXT,
                    ai_short_summary TEXT,
                    ai_key_points TEXT,
                    ai_provider TEXT
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_case_history_created_at ON case_history(created_at DESC)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_case_history_crime_risk ON case_history(predicted_crime_type, risk_level)"
            )

    @staticmethod
    def _normalize_label(label: str) -> str:
        return re.sub(r"\s+", " ", (label or "").strip().lower())

    def _is_weapon_label(self, label: str) -> bool:
        normalized = self._normalize_label(label)
        return any(keyword in normalized for keyword in self.WEAPON_LABEL_KEYWORDS)

    @staticmethod
    def _safe_int_box(x1: float, y1: float, x2: float, y2: float, width: int, height: int) -> tuple[int, int, int, int]:
        left = max(0, min(int(round(x1)), width - 1))
        top = max(0, min(int(round(y1)), height - 1))
        right = max(left + 1, min(int(round(x2)), width - 1))
        bottom = max(top + 1, min(int(round(y2)), height - 1))
        return left, top, right, bottom

    def _detect_weapons_with_yolo(self, image: np.ndarray) -> list[dict[str, object]]:
        if self.yolo_model is None:
            return []

        detections: list[dict[str, object]] = []
        results = self.yolo_model.predict(
            source=image,
            conf=self.weapon_confidence_threshold,
            verbose=False,
        )

        if not results:
            return detections

        names = getattr(self.yolo_model, "names", {})
        frame = results[0]
        if frame.boxes is None:
            return detections

        height, width = image.shape[:2]
        for box in frame.boxes:
            class_id = int(box.cls[0].item())
            raw_label = names.get(class_id, str(class_id)) if isinstance(names, dict) else str(class_id)
            label = str(raw_label).strip()
            if not self._is_weapon_label(label):
                continue

            confidence = float(box.conf[0].item())
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
            left, top, right, bottom = self._safe_int_box(x1, y1, x2, y2, width, height)
            detections.append(
                {
                    "object_name": label.title(),
                    "confidence_percent": round(confidence * 100, 2),
                    "bbox": [left, top, right, bottom],
                }
            )

        return detections

    @staticmethod
    def _is_image_file(path: Path) -> bool:
        return path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def _person_name_from_path(self, image_path: Path) -> str:
        parent = image_path.parent
        if parent == self.face_db_dir:
            raw_name = image_path.stem
        else:
            raw_name = parent.name
        return raw_name.replace("_", " ").strip().title() or "Unknown"

    def _distance_to_confidence(self, distance: float) -> float:
        threshold = max(self.face_match_threshold, 0.0001)
        confidence = max(0.0, (threshold - distance) / threshold) * 100
        return round(confidence, 2)

    def _load_known_faces(self) -> None:
        if not CV2_AVAILABLE:
            self.face_db_source = "opencv_not_available"
            return
        if not FACE_RECOGNITION_AVAILABLE:
            self.face_db_source = "face_recognition_not_available"
            return
        if not self.face_db_dir.exists():
            self.face_db_source = "face_db_missing"
            return

        image_paths = [p for p in self.face_db_dir.rglob("*") if p.is_file() and self._is_image_file(p)]
        if not image_paths:
            self.face_db_source = "face_db_empty"
            return

        loaded = 0
        for image_path in image_paths:
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            encodings = face_recognition.face_encodings(rgb)
            if not encodings:
                continue

            self.known_face_encodings.append(encodings[0])
            self.known_face_names.append(self._person_name_from_path(image_path))
            loaded += 1

        self.known_faces_count = loaded
        self.face_db_source = "face_db_loaded" if loaded > 0 else "face_db_no_encodings"

    @staticmethod
    def risk_from_crime(crime_type: str) -> str:
        return {
            "Murder": "High",
            "Robbery": "High",
            "Accident": "Medium",
            "Theft": "Medium",
        }.get(crime_type, "Low")

    def health(self) -> dict[str, object]:
        return {
            "status": "ok",
            "model_loaded": self.model is not None,
            "model_file": self.model_source_loaded,
            "tensorflow_available": TF_AVAILABLE,
            "opencv_available": CV2_AVAILABLE,
            "face_recognition_available": FACE_RECOGNITION_AVAILABLE,
            "face_db_source": self.face_db_source,
            "known_faces_count": self.known_faces_count,
            "case_db_path": str(self.case_db_path),
            "yolo_available": YOLO_AVAILABLE,
            "yolo_model_loaded": self.yolo_model is not None,
            "yolo_source": self.yolo_source,
            "openai_sdk_available": OPENAI_SDK_AVAILABLE,
            "openai_configured": self.openai_client is not None,
            "gemini_sdk_available": GEMINI_SDK_AVAILABLE,
            "gemini_configured": self.gemini_enabled,
            "preprocessing_source": self.preprocessing_source,
            "classes": list(self.label_encoder.classes_),
        }

    def _store_case(
        self,
        fir_text: str,
        predicted_crime_type: str | None,
        confidence: float | None,
        confidence_percent: float | None,
        risk_level: str | None,
        model_source: str | None,
        ai_short_summary: str | None = None,
        ai_key_points: list[str] | None = None,
        ai_provider: str | None = None,
    ) -> int | None:
        try:
            with self._get_case_db_connection() as connection:
                cursor = connection.execute(
                    """
                    INSERT INTO case_history (
                        fir_text,
                        predicted_crime_type,
                        confidence,
                        confidence_percent,
                        risk_level,
                        model_source,
                        ai_short_summary,
                        ai_key_points,
                        ai_provider
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        fir_text,
                        predicted_crime_type,
                        confidence,
                        confidence_percent,
                        risk_level,
                        model_source,
                        ai_short_summary,
                        json.dumps(ai_key_points or []),
                        ai_provider,
                    ),
                )
                return int(cursor.lastrowid)
        except Exception:
            return None

    def _update_case_ai_fields(
        self,
        case_id: int,
        ai_short_summary: str | None,
        ai_key_points: list[str] | None,
        ai_provider: str | None,
    ) -> bool:
        try:
            with self._get_case_db_connection() as connection:
                cursor = connection.execute(
                    """
                    UPDATE case_history
                    SET ai_short_summary = ?,
                        ai_key_points = ?,
                        ai_provider = ?
                    WHERE id = ?
                    """,
                    (
                        ai_short_summary,
                        json.dumps(ai_key_points or []),
                        ai_provider,
                        case_id,
                    ),
                )
                return cursor.rowcount > 0
        except Exception:
            return False

    def list_cases(
        self,
        query: str | None = None,
        crime_type: str | None = None,
        risk_level: str | None = None,
        limit: int = 100,
    ) -> dict[str, object]:
        where_clauses: list[str] = []
        values: list[object] = []

        if query:
            where_clauses.append("(fir_text LIKE ? OR predicted_crime_type LIKE ? OR ai_short_summary LIKE ?)")
            token = f"%{query}%"
            values.extend([token, token, token])

        if crime_type:
            where_clauses.append("predicted_crime_type = ?")
            values.append(crime_type)

        if risk_level:
            where_clauses.append("risk_level = ?")
            values.append(risk_level)

        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
        values.append(limit)

        query_sql = (
            "SELECT id, created_at, fir_text, predicted_crime_type, confidence, confidence_percent, "
            "risk_level, model_source, ai_short_summary, ai_key_points, ai_provider "
            "FROM case_history "
            f"{where_sql} "
            "ORDER BY id DESC LIMIT ?"
        )

        with self._get_case_db_connection() as connection:
            rows = connection.execute(query_sql, values).fetchall()

        cases: list[dict[str, object]] = []
        risk_counts = {"High": 0, "Medium": 0, "Low": 0}
        for row in rows:
            key_points: list[str] = []
            try:
                key_points = self._normalize_key_points(json.loads(row["ai_key_points"] or "[]"))
            except Exception:
                key_points = []

            normalized_risk = self._normalize_risk_level(str(row["risk_level"] or ""))
            if normalized_risk in risk_counts:
                risk_counts[normalized_risk] += 1

            cases.append(
                {
                    "case_id": int(row["id"]),
                    "created_at": str(row["created_at"]),
                    "fir_text": str(row["fir_text"] or ""),
                    "predicted_crime_type": str(row["predicted_crime_type"] or ""),
                    "confidence": float(row["confidence"]) if row["confidence"] is not None else None,
                    "confidence_percent": float(row["confidence_percent"]) if row["confidence_percent"] is not None else None,
                    "risk_level": normalized_risk,
                    "model_source": str(row["model_source"] or ""),
                    "short_summary": str(row["ai_short_summary"] or ""),
                    "key_points": key_points,
                    "ai_provider": str(row["ai_provider"] or ""),
                }
            )

        return {
            "total_cases": len(cases),
            "risk_counts": risk_counts,
            "cases": cases,
        }

    def save_case_legacy(
        self,
        text: str,
        crime: str | None = None,
        risk: str | None = None,
        summary: str | None = None,
    ) -> dict[str, object]:
        clean_text = (text or "").strip()
        if not clean_text:
            raise ValueError("Missing case text.")

        crime_clean = (crime or "").strip() or None
        normalized_risk = self._normalize_risk_level(risk or (self.risk_from_crime(crime_clean or "") if crime_clean else "Medium"))
        summary_clean = (summary or "").strip() or None
        key_points = self._fallback_key_points(summary_clean or clean_text)

        case_id = self._store_case(
            fir_text=clean_text,
            predicted_crime_type=crime_clean,
            confidence=None,
            confidence_percent=None,
            risk_level=normalized_risk,
            model_source="legacy_manual_save",
            ai_short_summary=summary_clean,
            ai_key_points=key_points,
            ai_provider="legacy_client",
        )
        if case_id is None:
            raise RuntimeError("Could not save case.")
        return {"message": "Saved successfully", "case_id": case_id}

    def rule_based_predict(self, text: str) -> tuple[str, float]:
        lowered = text.lower()
        rules = {
            "Murder": ["murder", "killed", "killing", "dead", "stab", "shot", "homicide"],
            "Robbery": ["robbery", "robbed", "gunpoint", "loot", "armed", "snatched", "threatened"],
            "Accident": ["accident", "collision", "crash", "skidded", "injury", "overturned", "brake"],
            "Theft": ["theft", "stole", "stolen", "missing", "snatched", "burglary", "steal"],
        }

        scores = {crime_type: 0 for crime_type in rules}
        for crime_type, keywords in rules.items():
            scores[crime_type] = sum(1 for word in keywords if word in lowered)

        best_type = max(scores, key=scores.get)
        best_score = scores[best_type]
        confidence = 0.55 if best_score == 0 else min(0.55 + 0.1 * best_score, 0.95)
        return best_type, round(confidence, 4)

    def predict_crime(self, text: str) -> dict[str, object]:
        if self.model is not None and self.tokenizer is not None and pad_sequences is not None:
            sequence = self.tokenizer.texts_to_sequences([text])
            padded = pad_sequences(sequence, maxlen=self.max_len, padding="post", truncating="post")
            probs = self.model.predict(padded, verbose=0)[0]
            pred_index = int(np.argmax(probs))
            predicted_crime = self.label_encoder.inverse_transform([pred_index])[0]
            model_confidence = round(float(probs[pred_index]), 4)
            model_source = f"keras_lstm_model:{self.model_source_loaded}"

            # Hybrid safety: if LSTM confidence is very low, use keyword rule inference.
            rule_predicted_crime, rule_confidence = self.rule_based_predict(text)
            if model_confidence < 0.6 and rule_confidence >= 0.65:
                predicted_crime = rule_predicted_crime
                confidence = rule_confidence
                model_source = "rule_override_low_model_confidence"
            else:
                confidence = model_confidence
        else:
            predicted_crime, confidence = self.rule_based_predict(text)
            model_source = "rule_based_fallback"

        risk_level = self.risk_from_crime(predicted_crime)
        location_data = self.crime_location(text, crime_type=predicted_crime)
        result = {
            "input_text": text,
            "predicted_crime_type": predicted_crime,
            "crime": predicted_crime,
            "confidence": confidence,
            "confidence_percent": round(confidence * 100, 2),
            "risk_level": risk_level,
            "risk": risk_level,
            "model_source": model_source,
            "location": location_data.get("location_name"),
            "coords": [
                location_data.get("latitude"),
                location_data.get("longitude"),
            ],
            "location_source": location_data.get("source"),
        }
        case_id = self._store_case(
            fir_text=text,
            predicted_crime_type=predicted_crime,
            confidence=confidence,
            confidence_percent=result["confidence_percent"],
            risk_level=risk_level,
            model_source=model_source,
        )
        if case_id is not None:
            result["case_id"] = case_id
        return result

    def detect_faces(self, image_bytes: bytes, filename: str) -> dict[str, object]:
        if not CV2_AVAILABLE:
            raise RuntimeError("OpenCV is not available. Install opencv-python to use /image.")

        image_array = np.frombuffer(image_bytes, dtype=np.uint8)
        image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Invalid image file.")

        annotated = image.copy()
        warnings: list[str] = []
        matches: list[dict[str, object]] = []

        if not FACE_RECOGNITION_AVAILABLE:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            detections = (
                self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
                if self.face_cascade is not None
                else []
            )
            faces_detected = int(len(detections))
            for index, (x, y, w, h) in enumerate(detections, start=1):
                left, top, right, bottom = int(x), int(y), int(x + w), int(y + h)
                matches.append(
                    {
                        "face_index": index,
                        "match_found": False,
                        "matched_person": "Unknown",
                        "confidence_percent": 0.0,
                        "bbox": [left, top, right, bottom],
                    }
                )
                cv2.rectangle(annotated, (left, top), (right, bottom), (86, 180, 255), 2)
                cv2.putText(
                    annotated,
                    "Face (Unknown)",
                    (left, max(20, top - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (86, 180, 255),
                    2,
                )
            warnings.append("face_recognition not installed. Install face-recognition for identity matching.")
        else:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            face_locations = face_recognition.face_locations(rgb, model="hog")
            face_encodings = face_recognition.face_encodings(rgb, known_face_locations=face_locations)
            faces_detected = int(len(face_locations))

            for index, (location, encoding) in enumerate(zip(face_locations, face_encodings), start=1):
                top, right, bottom, left = [int(v) for v in location]
                if not self.known_face_encodings:
                    is_match = False
                    name = "Unknown"
                    confidence_percent = 0.0
                else:
                    distances = face_recognition.face_distance(self.known_face_encodings, encoding)
                    best_match_index = int(np.argmin(distances))
                    best_distance = float(distances[best_match_index])
                    is_match = best_distance <= self.face_match_threshold
                    name = self.known_face_names[best_match_index] if is_match else "Unknown"
                    confidence_percent = self._distance_to_confidence(best_distance) if is_match else 0.0

                matches.append(
                    {
                        "face_index": index,
                        "match_found": bool(is_match),
                        "matched_person": name,
                        "confidence_percent": round(confidence_percent, 2),
                        "bbox": [left, top, right, bottom],
                    }
                )
                cv2.rectangle(annotated, (left, top), (right, bottom), (86, 180, 255), 2)
                face_label = f"{name} {round(confidence_percent, 1)}%"
                cv2.putText(
                    annotated,
                    face_label,
                    (left, max(20, top - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (86, 180, 255),
                    2,
                )

        weapon_detections: list[dict[str, object]] = []
        if self.yolo_model is None:
            warnings.append(
                "YOLO model not available. Install ultralytics and verify model path for weapon detection."
            )
        else:
            try:
                weapon_detections = self._detect_weapons_with_yolo(image)
            except Exception as exc:
                warnings.append(f"YOLO inference failed: {exc}")
                weapon_detections = []

        for item in weapon_detections:
            left, top, right, bottom = [int(v) for v in item["bbox"]]
            cv2.rectangle(annotated, (left, top), (right, bottom), (64, 88, 255), 2)
            weapon_label = f"{item['object_name']} {item['confidence_percent']:.1f}%"
            cv2.putText(
                annotated,
                weapon_label,
                (left, max(20, top - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (64, 88, 255),
                2,
            )

        image_base64 = None
        encoded, buffer = cv2.imencode(".jpg", annotated)
        if encoded:
            image_base64 = base64.b64encode(buffer.tobytes()).decode("utf-8")

        return {
            "filename": filename,
            "faces_detected": faces_detected,
            "known_faces_count": self.known_faces_count,
            "match_found": any(item["match_found"] for item in matches),
            "matches": matches,
            "weapons_detected": len(weapon_detections),
            "weapons_found": len(weapon_detections) > 0,
            "weapon_detections": weapon_detections,
            "detected_weapon_names": [item["object_name"] for item in weapon_detections],
            "annotated_image": image_base64,
            "annotated_image_mime": "image/jpeg" if image_base64 else None,
            "warning": " | ".join(warnings) if warnings else None,
        }

    @staticmethod
    def _normalize_risk_level(value: str) -> str:
        normalized = (value or "").strip().lower()
        mapping = {"low": "Low", "medium": "Medium", "high": "High"}
        return mapping.get(normalized, "Medium")

    @staticmethod
    def _parse_openai_json(content: str) -> dict[str, object]:
        try:
            return json.loads(content)
        except Exception:
            match = re.search(r"\{.*\}", content, re.DOTALL)
            if not match:
                raise ValueError("AI response did not contain JSON output.")
            return json.loads(match.group(0))

    @staticmethod
    def _normalize_key_points(value: object) -> list[str]:
        if isinstance(value, list):
            points = [str(item).strip() for item in value if str(item).strip()]
        elif isinstance(value, str):
            candidates = re.split(r"[\n;]+", value)
            points = [item.strip(" -\t") for item in candidates if item.strip()]
        else:
            points = []
        return points[:5]

    @staticmethod
    def _fallback_key_points(text: str) -> list[str]:
        chunks = [chunk.strip() for chunk in re.split(r"[.!?]\s*", text) if chunk.strip()]
        if not chunks:
            compact = re.sub(r"\s+", " ", text).strip()
            return [compact[:140]] if compact else []
        return chunks[:4]

    def local_ai_analysis(self, text: str) -> dict[str, object]:
        predicted_crime, confidence = self.rule_based_predict(text)

        action_by_type = {
            "Murder": "Dispatch nearest patrol unit immediately, secure scene, and alert homicide investigation team.",
            "Robbery": "Dispatch response team quickly, collect CCTV evidence, and alert nearby checkpoints.",
            "Accident": "Send emergency medical support, control traffic, and document accident location.",
            "Theft": "Register FIR details, collect witness statements, and review nearby CCTV footage.",
        }

        compact_text = re.sub(r"\s+", " ", text).strip()
        summary = compact_text[:180]
        if len(compact_text) > 220:
            summary += "..."
        key_points = self._fallback_key_points(compact_text)

        return {
            "short_summary": summary or "No clear summary available.",
            "key_points": key_points,
            "crime_summary": f"FIR indicates a likely {predicted_crime.lower()} case. Summary: {summary}",
            "suggested_police_action": action_by_type[predicted_crime],
            "risk_level": self.risk_from_crime(predicted_crime),
            "predicted_crime_type": predicted_crime,
            "confidence": confidence,
            "confidence_percent": round(confidence * 100, 2),
            "provider": "local_rule_based_ai",
        }

    def openai_ai_analysis(self, text: str) -> dict[str, object]:
        if self.openai_client is None:
            raise RuntimeError("OpenAI client is not configured.")

        response = self.openai_client.chat.completions.create(
            model=self.openai_model,
            temperature=0.2,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a police decision-support assistant. "
                        "Given FIR text, respond with JSON only using keys: "
                        "short_summary, key_points, crime_summary, suggested_police_action, risk_level. "
                        "short_summary must be 1-2 lines. "
                        "key_points must be an array with 3 to 5 brief bullet points. "
                        "risk_level must be one of: Low, Medium, High."
                    ),
                },
                {"role": "user", "content": f"FIR Text:\n{text}"},
            ],
        )

        content = response.choices[0].message.content if response.choices else ""
        parsed = self._parse_openai_json(content or "{}")

        short_summary = str(parsed.get("short_summary", "")).strip()
        key_points = self._normalize_key_points(parsed.get("key_points"))
        crime_summary = str(parsed.get("crime_summary", "")).strip()
        suggested_action = str(parsed.get("suggested_police_action", "")).strip()
        risk_level = self._normalize_risk_level(str(parsed.get("risk_level", "Medium")))

        if not short_summary:
            short_summary = crime_summary or "AI could not generate a short summary."
        if not key_points:
            key_points = self._fallback_key_points(text)
        if not crime_summary:
            crime_summary = short_summary
        if not suggested_action:
            suggested_action = "Review FIR manually and dispatch nearest patrol for verification."

        return {
            "short_summary": short_summary,
            "key_points": key_points,
            "crime_summary": crime_summary,
            "suggested_police_action": suggested_action,
            "risk_level": risk_level,
            "provider": f"openai:{self.openai_model}",
        }

    def gemini_ai_analysis(self, text: str) -> dict[str, object]:
        if not self.gemini_enabled:
            raise RuntimeError("Gemini client is not configured.")

        prompt = (
            "You are a police decision-support assistant.\n"
            "Return ONLY valid JSON with keys: short_summary, key_points, crime_summary, suggested_police_action, risk_level.\n"
            "short_summary must be 1-2 lines.\n"
            "key_points must be a JSON array with 3 to 5 short points.\n"
            "risk_level must be exactly one of: Low, Medium, High.\n\n"
            f"FIR Text:\n{text}"
        )
        endpoint = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.gemini_model_name}:generateContent?key={self.gemini_api_key}"
        )

        response = self.http.post(
            endpoint,
            headers={"Content-Type": "application/json"},
            json={
                "contents": [
                    {
                        "parts": [{"text": prompt}],
                    }
                ]
            },
            timeout=20,
        )
        response.raise_for_status()
        data = response.json()
        content = ""
        candidates = data.get("candidates", [])
        if candidates:
            parts = candidates[0].get("content", {}).get("parts", [])
            if parts:
                content = str(parts[0].get("text", ""))
        parsed = self._parse_openai_json(content or "{}")

        short_summary = str(parsed.get("short_summary", "")).strip()
        key_points = self._normalize_key_points(parsed.get("key_points"))
        crime_summary = str(parsed.get("crime_summary", "")).strip()
        suggested_action = str(parsed.get("suggested_police_action", "")).strip()
        risk_level = self._normalize_risk_level(str(parsed.get("risk_level", "Medium")))

        if not short_summary:
            short_summary = crime_summary or "AI could not generate a short summary."
        if not key_points:
            key_points = self._fallback_key_points(text)
        if not crime_summary:
            crime_summary = short_summary
        if not suggested_action:
            suggested_action = "Review FIR manually and dispatch nearest patrol for verification."

        return {
            "short_summary": short_summary,
            "key_points": key_points,
            "crime_summary": crime_summary,
            "suggested_police_action": suggested_action,
            "risk_level": risk_level,
            "provider": f"gemini:{self.gemini_model_name}",
        }

    def ai_analysis(self, text: str) -> dict[str, object]:
        support_prediction = self.predict_crime(text)
        try:
            if self.gemini_enabled:
                result = self.gemini_ai_analysis(text)
            elif self.openai_client is not None:
                result = self.openai_ai_analysis(text)
            else:
                result = self.local_ai_analysis(text)
        except Exception as exc:
            result = self.local_ai_analysis(text)
            err = str(exc)
            if self.gemini_api_key:
                err = err.replace(self.gemini_api_key, "***")
            result["warning"] = f"External AI unavailable, fallback used: {err}"

        result.setdefault("short_summary", result.get("crime_summary", "AI summary unavailable."))
        result.setdefault("key_points", self._fallback_key_points(text))
        result["key_points"] = self._normalize_key_points(result.get("key_points")) or self._fallback_key_points(text)
        result.setdefault("predicted_crime_type", support_prediction["predicted_crime_type"])
        result.setdefault("confidence", support_prediction["confidence"])
        result.setdefault("confidence_percent", support_prediction["confidence_percent"])
        result.setdefault("risk_level", support_prediction["risk_level"])
        case_id = support_prediction.get("case_id")
        if isinstance(case_id, int):
            updated = self._update_case_ai_fields(
                case_id=case_id,
                ai_short_summary=str(result.get("short_summary", "")).strip() or None,
                ai_key_points=self._normalize_key_points(result.get("key_points")),
                ai_provider=str(result.get("provider", "")).strip() or None,
            )
            if updated:
                result["case_id"] = case_id
        elif case_id is not None:
            try:
                case_id_int = int(case_id)
            except Exception:
                case_id_int = None
            if case_id_int is not None:
                updated = self._update_case_ai_fields(
                    case_id=case_id_int,
                    ai_short_summary=str(result.get("short_summary", "")).strip() or None,
                    ai_key_points=self._normalize_key_points(result.get("key_points")),
                    ai_provider=str(result.get("provider", "")).strip() or None,
                )
                if updated:
                    result["case_id"] = case_id_int
        result["input_text"] = text
        return result

    def _extract_location_phrase(self, text: str) -> str | None:
        lowered = text.lower()

        # 1) Direct dictionary hit
        for key in sorted(self.LOCATION_COORDS.keys(), key=len, reverse=True):
            if re.search(rf"\b{re.escape(key)}\b", lowered):
                return key

        # 2) Heuristic phrase after location prepositions
        pattern = re.search(r"\b(?:in|at|near|from)\s+([a-zA-Z][a-zA-Z\s]{2,45})", text, re.IGNORECASE)
        if not pattern:
            return None

        phrase = pattern.group(1).strip()
        phrase = re.split(r"\b(with|by|and|where|who|that|which)\b", phrase, maxsplit=1, flags=re.IGNORECASE)[0]
        phrase = re.sub(r"[^a-zA-Z\s]", "", phrase).strip().lower()
        if not phrase:
            return None

        # Keep location phrase reasonably short for geocoding quality.
        words = phrase.split()
        return " ".join(words[:4]) if words else None

    def _geocode_location(self, phrase: str) -> tuple[float, float] | None:
        try:
            response = self.http.get(
                "https://nominatim.openstreetmap.org/search",
                params={
                    "q": f"{phrase}, India",
                    "format": "json",
                    "limit": 1,
                },
                headers={"User-Agent": "smart-police-ai/1.0"},
                timeout=8,
            )
            response.raise_for_status()
            payload = response.json()
            if not payload:
                return None
            return float(payload[0]["lat"]), float(payload[0]["lon"])
        except Exception:
            return None

    def crime_location(self, text: str, crime_type: str | None = None) -> dict[str, object]:
        predicted = crime_type or self.predict_crime(text)["predicted_crime_type"]
        risk_level = self.risk_from_crime(predicted)

        phrase = self._extract_location_phrase(text)
        source = "fallback_center"
        location_name = "Unknown Location"
        coords: tuple[float, float] | None = None

        if phrase:
            location_name = phrase.title()
            if phrase in self.LOCATION_COORDS:
                coords = self.LOCATION_COORDS[phrase]
                source = "dictionary"
            else:
                geocoded = self._geocode_location(phrase)
                if geocoded is not None:
                    coords = geocoded
                    source = "geocoded"

        if coords is None:
            # India center fallback keeps map usable even without location.
            coords = (22.9734, 78.6569)
            location_name = "India (Approximate)"

        return {
            "location_name": location_name,
            "latitude": round(coords[0], 6),
            "longitude": round(coords[1], 6),
            "crime_type": predicted,
            "risk_level": risk_level,
            "source": source,
            "fir_excerpt": text[:220],
        }
