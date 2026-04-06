# SMART POLICE AI - Multi Modal Agentic Decision Support System

A beginner-friendly full-stack starter project for incident triage using:

- Flask API (`backend/`)
- HTML/CSS/JavaScript frontend (`frontend/`)
- TensorFlow/Keras model code (`model/`)
- CSV dataset (`dataset/`)
- OpenCV image feature extraction

## Project Structure

```text
backend/
  app.py
  app_factory.py
  services.py
  config.py
  wsgi.py
  run_production.py
  smoke_test.py
frontend/
model/
dataset/
```

## 1) Install Dependencies

From project root:

```bash
pip install -r backend/requirements.txt
```

## 2) Train Model (Optional but Recommended)

```bash
python model/fir_lstm_classifier.py
```

This creates FIR classifier artifacts:

```text
model/fir_lstm_model.h5
model/tokenizer.pkl
model/encoder.pkl
```

If you skip training, the backend still works using a simple fallback rule-based model.

## 3) Run Backend + Frontend

```bash
python backend/app.py
```

or from project root:

```bash
python app.py
```

Open in browser:

```text
http://127.0.0.1:5000
```

## Production Run

Use Waitress (production WSGI server):

```bash
python backend/run_production.py
```

## Quick Smoke Test

After installing dependencies:

```bash
python backend/smoke_test.py
```

## API Endpoints

- `GET /health` - service health + model/dependency status
- `POST /predict` - FIR text crime classification
- `POST /image` - face recognition + weapon detection (OpenCV + face_recognition + YOLO)
- `POST /ai-analysis` - Gemini FIR short summary, key points, suggested action, and risk level
- `GET /cases` - SQLite-powered case history with search/filter query params (`q`, `crime_type`, `risk_level`)
- `GET /history` - compatibility alias for case history (same data as `/cases`)
- `POST /save_case` - compatibility endpoint to manually save case data from older frontend code

`/ai-analysis` key outputs:

- `short_summary`
- `key_points` (array)
- `crime_summary`
- `suggested_police_action`
- `risk_level`

### OpenAI Setup (Optional)

Set your API key as environment variable (recommended):

```bash
set OPENAI_API_KEY=your_api_key_here
```

PowerShell:

```powershell
$env:OPENAI_API_KEY="your_api_key_here"
```

If OpenAI is not configured, `/ai-analysis` automatically uses a local rule-based fallback.

Copy `backend/.env.example` values to your environment before starting server in production.

### Gemini Setup (Optional)

Set in `backend/.env`:

```text
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-1.5-flash
```

If Gemini is configured, `/ai-analysis` uses Gemini first.

## UI Improvements

- Loading indicators on all analysis actions
- Prediction confidence shown in percentage
- High-risk alert banner (`High Risk \u26A0\uFE0F`) for critical outputs
- Responsive dashboard layout with improved styling

## Face Recognition Setup

Add known face images inside `dataset/face_db/`.

Supported layouts:

- `dataset/face_db/person_name/image1.jpg`
- `dataset/face_db/person_name/image2.jpg`
- `dataset/face_db/person_name.jpg`

After adding images, restart backend and call `/image` with an uploaded photo.

If installation fails on Windows while installing `face-recognition`/`dlib`, install:

- Visual Studio Build Tools (C++ workload)
- CMake (already listed in `backend/requirements.txt`)

## Weapon Detection (YOLO) Setup

The backend uses a pretrained YOLO model through Ultralytics.

- Default model: `yolov8n.pt`
- Configure in `backend/.env` if needed:

```text
YOLO_MODEL_PATH=yolov8n.pt
WEAPON_CONFIDENCE_THRESHOLD=0.25
```

On first run, YOLO may download weights automatically.

Note: default `yolov8n.pt` can detect common sharp/blunt objects (like knife/scissors/baseball bat).  
For reliable gun detection, use a custom weapon-trained YOLO weights file and set `YOLO_MODEL_PATH` to that `.pt` file.

## Notes for Beginners

- Start with text-only inputs first.
- Then upload images to see how OpenCV features affect output.
- You can add more rows in `dataset/incidents.csv` and retrain.

## Case History Database

- Case history is stored automatically in SQLite at `backend/data/case_history.db`.
- Each FIR analysis saves input text, prediction, confidence, risk, and AI summary metadata.
- Use the Case History Dashboard in UI to search and filter past cases.
