# SignAI — Real-Time Sign Language Recognition Platform

Production-style full-stack web application for **Real-Time American Sign Language (ASL) Recognition** powered by **OpenCV**, **MediaPipe Hand Landmarker**, **PyTorch (`HandsCNN50`)**, **FastAPI**, and **React + TypeScript + Tailwind CSS**.

---

## Overview

SignAI connects directly to your existing trained PyTorch checkpoint (`hands_cnn_top50_best.pt`) and MediaPipe Hand Landmarker (`hand_landmarker.task`), translating live webcam video and uploaded sign recordings across **50 mapped WLASL gloss classes** using the exact preprocessing pipeline from your training notebooks:

- **16 consecutive frames** per inference sequence
- **128 features per frame**: `2 hands × 21 landmarks × 3 coordinates (X, Y, Z) + 2 presence indicators`
- **Spatial hand sorting**: left-to-right by wrist X-coordinate (`landmark[0].x`)
- **Coordinate normalization**: wrist-relative translation (`hand - hand[0]`) and palm-scale normalization (`max(||hand[9]||, 0.01)`)
- **Z-score standardization**: using exact training-split statistics (`hands_mean.npy` and `hands_std.npy`)
- **Missing-hand handling**: zero-filled landmark slots with presence indicator `0.0`

---

## Project Structure

```
Final real time object detection /
├── backend/
│   ├── __init__.py
│   ├── config.py              # Path resolution, env config, model constants, MPS/CPU selection
│   ├── model_loader.py        # HandsCNN50 architecture, checkpoint & notebook metrics loader
│   ├── preprocessing.py       # Wrist-relative normalization, palm scaling & 128-feature builder
│   ├── hand_detector.py       # MediaPipe HandLandmarker wrapper (IMAGE & VIDEO modes)
│   ├── analytics_store.py     # Thread-safe JSON analytics persistence for live & uploaded runs
│   ├── inference.py           # 16-frame sequence inference, smoothing & uploaded video processor
│   └── main.py                # FastAPI REST endpoints & WebSocket live streaming (/ws/live)
├── frontend/
│   ├── src/
│   │   ├── components/        # Navbar, Footer, HandLandmarkOverlay, HeroHandIllustration, shadcn/ui
│   │   ├── pages/             # Home, LiveRecognition, VideoUpload, ModelInfo, Analytics, About
│   │   ├── lib/               # Typed API client & utilities
│   │   └── types/             # TypeScript API & WebSocket schemas
│   ├── package.json
│   └── vite.config.ts
├── models/
│   ├── hands_cnn_top50_best.pt    # Symlink to ~/models/trained/hands_cnn_top50_best.pt
│   ├── hands_mean.npy             # Training-only X/Y/Z mean
│   ├── hands_std.npy              # Training-only X/Y/Z std
│   ├── mediapipe/
│   │   └── hand_landmarker.task   # Symlink to ~/models/mediapipe/hand_landmarker.task
│   └── metadata/                  # idx_to_class.json, dataset_config.json, quality/training configs
├── archive/                       # Original WLASL dataset & video files (preserved)
├── 01_dataprocessor.ipynb ... 07_realtimewebcaminference.ipynb  # Original notebooks (preserved)
├── requirements.txt
├── .env.example
├── .gitignore
└── start.sh                       # One-command macOS Apple Silicon launcher
```

---

## Quick Start (One Command on macOS Apple Silicon)

```bash
cd "/Users/atharvsambare/Final real time object detection "
./start.sh
```

Then open **http://localhost:5173** in your browser (Chrome or Safari).

---

## Manual Setup Instructions

### 1. Environment Configuration (Optional)

Copy `.env.example` to `.env` if you want to customize model paths, compute device (`auto`, `mps`, `cpu`), or confidence thresholds:

```bash
cp .env.example .env
```

By default, `backend/config.py` resolves artifacts inside `models/` first and falls back to `~/models/` and `~/Downloads/archive/processed/`.

### 2. Backend Setup (Reuses Existing Anaconda Environment)

A lightweight `.venv` configured with `--system-site-packages` reuses your existing `/opt/anaconda3` installation (`torch`, `mediapipe`, `opencv-contrib-python`, `numpy`, `pandas`, `uvicorn`, `websockets`) without mutating your base Conda environment:

```bash
cd "/Users/atharvsambare/Final real time object detection "
/opt/anaconda3/bin/python3 -m venv --system-site-packages .venv
./.venv/bin/pip install fastapi
```

Run the backend manually:

```bash
PYTHONPATH="." ./.venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Verify health endpoint:

```bash
curl http://127.0.0.1:8000/api/health
```

### 3. Frontend Setup

Requires Node.js (`brew install node` on macOS ARM64):

```bash
cd "/Users/atharvsambare/Final real time object detection /frontend"
npm install
npm run dev
```

Vite dev server runs on **http://localhost:5173** and proxies `/api/*` and `/ws/*` to `http://127.0.0.1:8000`.

---

## Pages & Capabilities

1. **Home (`/`)**: SignAI branding, hero illustration, workflow breakdown, tech stack, and verified model metrics.
2. **Live Recognition (`/live`)**:
   - **Browser Webcam** (`getUserMedia` → WebSocket `/ws/live`) or **Local OpenCV Camera** (`/ws/local-camera` via `cv2.CAP_AVFOUNDATION`).
   - Real-time 21-point hand skeleton canvas overlay, 16-frame sequence buffer progress, Top-5 softmax probabilities, configurable confidence threshold & temporal smoothing window, debounced prediction history, and Clear History button.
3. **Video Upload (`/upload`)**: Drag-and-drop MP4/MOV/AVI/MKV/WEBM upload, live video preview, 16-frame landmark extraction inspector, sliding-window timeline breakdown, and Top-5 probabilities.
4. **Model Architecture (`/model`)**: Interactive pipeline diagram, normalization vectors (`hands_mean.npy` / `hands_std.npy`), `HandsCNN50` layer breakdown, and searchable 50-class ASL vocabulary directory.
5. **Analytics (`/analytics`)**: Live & uploaded runtime charts (most frequent signs, confidence histogram, activity over time, recent predictions) plus authentic recorded checkpoint evaluation metrics and 50-epoch training curves from `06_modeldevelopment.ipynb`.
6. **About (`/about`)**: Project objective, problem statement, solution design, dataset breakdown, and future roadmap.

---

## API Reference

- `GET /api/health` — Model readiness, compute device, and artifact verification
- `GET /api/model/info` — Architecture, preprocessing parameters, dataset configs, and notebook evaluation metrics
- `GET /api/model/vocabulary` — Ordered 50-class ASL gloss mapping
- `GET /api/analytics` — Runtime inference statistics + model evaluation metrics
- `DELETE /api/analytics` — Clear runtime inference logs
- `GET /api/camera/check` — Probe local macOS OpenCV camera availability
- `POST /api/predict/video` — Multipart video upload recognition
- `WS /ws/live` — Real-time browser webcam frame inference
- `WS /ws/local-camera` — Real-time local OpenCV AVFoundation stream
