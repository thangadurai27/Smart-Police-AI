from __future__ import annotations

from flask import Flask, jsonify, request, send_from_directory
try:
    from flask_cors import CORS
except Exception:
    CORS = None

try:
    from .config import Config
    from .services import SmartPoliceService
except ImportError:
    from config import Config
    from services import SmartPoliceService


def create_app() -> Flask:
    app = Flask(__name__)
    if CORS is not None:
        CORS(app)

    cfg = Config()
    service = SmartPoliceService(
        dataset_path=cfg.DATASET_PATH,
        face_db_dir=cfg.FACE_DB_DIR,
        case_db_path=cfg.CASE_DB_PATH,
        model_path=cfg.MODEL_PATH,
        model_path_fallback=cfg.MODEL_PATH_FALLBACK,
        tokenizer_path=cfg.TOKENIZER_PATH,
        encoder_path=cfg.ENCODER_PATH,
        vocab_size=cfg.VOCAB_SIZE,
        max_len=cfg.MAX_LEN,
        face_match_threshold=cfg.FACE_MATCH_THRESHOLD,
        yolo_model_path=cfg.YOLO_MODEL_PATH,
        weapon_confidence_threshold=cfg.WEAPON_CONFIDENCE_THRESHOLD,
        openai_api_key=cfg.OPENAI_API_KEY,
        openai_model=cfg.OPENAI_MODEL,
        gemini_api_key=cfg.GEMINI_API_KEY,
        gemini_model=cfg.GEMINI_MODEL,
    )

    @app.get("/")
    def index() -> object:
        return send_from_directory(cfg.FRONTEND_DIR, "index.html")

    @app.get("/<path:path>")
    def static_files(path: str) -> object:
        return send_from_directory(cfg.FRONTEND_DIR, path)

    @app.get("/health")
    def health() -> object:
        return jsonify(service.health())

    @app.post("/predict")
    def predict() -> object:
        payload = request.get_json(silent=True) or {}
        text = (payload.get("text") or request.form.get("text") or "").strip()
        if not text:
            return jsonify({"error": "Missing input text. Send JSON: {'text': '...'}"}), 400
        return jsonify(service.predict_crime(text))

    @app.post("/image")
    def image_face_detection() -> object:
        image_file = request.files.get("image")
        if image_file is None or not image_file.filename:
            return jsonify({"error": "Upload an image file using key 'image'."}), 400
        try:
            result = service.detect_faces(image_file.read(), image_file.filename)
            return jsonify(result)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except RuntimeError as exc:
            return jsonify({"error": str(exc)}), 500

    @app.post("/ai-analysis")
    def ai_analysis() -> object:
        payload = request.get_json(silent=True) or {}
        text = (payload.get("text") or request.form.get("text") or "").strip()
        if not text:
            return jsonify({"error": "Missing FIR text. Send JSON: {'text': '...'}"}), 400
        return jsonify(service.ai_analysis(text))

    @app.post("/crime-location")
    def crime_location() -> object:
        payload = request.get_json(silent=True) or {}
        text = (payload.get("text") or request.form.get("text") or "").strip()
        crime_type = (payload.get("crime_type") or request.form.get("crime_type") or "").strip() or None
        if not text:
            return jsonify({"error": "Missing FIR text. Send JSON: {'text': '...'}"}), 400
        return jsonify(service.crime_location(text, crime_type=crime_type))

    @app.get("/cases")
    def list_cases() -> object:
        query = (request.args.get("q") or "").strip()
        crime_type = (request.args.get("crime_type") or "").strip()
        risk_level = (request.args.get("risk_level") or "").strip()
        try:
            limit = int(request.args.get("limit", "100"))
        except ValueError:
            limit = 100
        limit = max(1, min(limit, 500))
        return jsonify(
            service.list_cases(
                query=query or None,
                crime_type=crime_type or None,
                risk_level=risk_level or None,
                limit=limit,
            )
        )

    # Backward-compatible alias for legacy frontend code.
    @app.get("/history")
    def history_alias() -> object:
        query = (request.args.get("q") or "").strip()
        crime_type = (request.args.get("crime_type") or "").strip()
        risk_level = (request.args.get("risk_level") or "").strip()
        try:
            limit = int(request.args.get("limit", "100"))
        except ValueError:
            limit = 100
        limit = max(1, min(limit, 500))
        return jsonify(
            service.list_cases(
                query=query or None,
                crime_type=crime_type or None,
                risk_level=risk_level or None,
                limit=limit,
            )
        )

    # Backward-compatible endpoint for manual save requests from older UI snippets.
    @app.post("/save_case")
    def save_case_legacy() -> object:
        payload = request.get_json(silent=True) or {}
        text = (payload.get("text") or "").strip()
        crime = (payload.get("crime") or "").strip() or None
        risk = (payload.get("risk") or "").strip() or None
        summary = (payload.get("summary") or "").strip() or None
        if not text:
            return jsonify({"error": "Missing case text. Send JSON: {'text': '...'}"}), 400
        try:
            return jsonify(service.save_case_legacy(text=text, crime=crime, risk=risk, summary=summary))
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except RuntimeError as exc:
            return jsonify({"error": str(exc)}), 500

    @app.errorhandler(404)
    def not_found(_error) -> tuple[object, int]:
        return jsonify({"error": "Route not found"}), 404

    @app.errorhandler(500)
    def internal_error(_error) -> tuple[object, int]:
        return jsonify({"error": "Internal server error"}), 500

    return app
