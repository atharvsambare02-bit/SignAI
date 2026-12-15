"""FastAPI server exposing SignAI inference, video upload, WebSocket live streams, and analytics."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import tempfile
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.analytics_store import AnalyticsStore
from backend.config import settings
from backend.inference import InferenceError, SignRecognizer
from backend.model_loader import (
    LoadedModelBundle,
    ModelLoadError,
    load_model_bundle,
    load_project_metadata,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("signai.api")


class AppState:
    bundle: Optional[LoadedModelBundle] = None
    recognizer: Optional[SignRecognizer] = None
    analytics: Optional[AnalyticsStore] = None
    project_metadata: Dict[str, Any] = {}
    startup_error: Optional[str] = None


state = AppState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load trained PyTorch checkpoint, normalization stats, and MediaPipe model once at startup."""
    state.analytics = AnalyticsStore(settings.analytics_file)
    try:
        bundle = load_model_bundle(settings)
        recognizer = SignRecognizer(settings=settings, bundle=bundle, analytics=state.analytics)
        state.bundle = bundle
        state.recognizer = recognizer
        state.project_metadata = load_project_metadata(settings, bundle)
        state.startup_error = None
        logger.info("SignAI backend ready. %d ASL classes loaded.", len(bundle.top50_glosses))
    except ModelLoadError as exc:
        state.startup_error = str(exc)
        state.project_metadata = load_project_metadata(settings, None)
        logger.error("SignAI model initialization failed: %s", exc)
    except Exception as exc:
        state.startup_error = f"Unexpected startup failure: {exc}"
        state.project_metadata = load_project_metadata(settings, None)
        logger.exception("Unexpected startup failure")

    try:
        yield
    finally:
        if state.recognizer is not None:
            state.recognizer.close()
        logger.info("SignAI backend shut down cleanly.")


app = FastAPI(
    title="SignAI — Real-Time Sign Language Recognition API",
    version="1.0.0",
    description="Real-time ASL gesture recognition powered by MediaPipe Hand Landmarker and PyTorch HandsCNN50.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _require_recognizer() -> SignRecognizer:
    if state.recognizer is None or state.bundle is None:
        raise HTTPException(
            status_code=503,
            detail=state.startup_error or "Model inference engine is not initialized.",
        )
    return state.recognizer


def _decode_image_payload(payload: bytes | str) -> np.ndarray:
    """Decode raw JPEG bytes or base64 data URL into an OpenCV BGR image."""
    if isinstance(payload, str):
        encoded = payload.split(",", 1)[1] if "," in payload else payload
        try:
            raw_bytes = base64.b64decode(encoded, validate=False)
        except Exception as exc:
            raise ValueError(f"Invalid base64 frame payload: {exc}") from exc
    else:
        raw_bytes = payload

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Could not decode image bytes into a valid frame.")
    return frame


@app.get("/api/health")
async def health_check() -> Dict[str, Any]:
    """Return service health, device, and verification of all required model artifacts."""
    ready = state.recognizer is not None and state.bundle is not None
    return {
        "status": "ready" if ready else "degraded",
        "model_ready": ready,
        "error": state.startup_error,
        "device": str(state.bundle.device) if state.bundle else None,
        "num_classes": len(state.bundle.top50_glosses) if state.bundle else 0,
        "sequence_length": settings.sequence_length,
        "input_features": settings.input_features,
        "artifacts": {
            "checkpoint": {
                "path": str(settings.checkpoint_path),
                "exists": settings.checkpoint_path.is_file(),
            },
            "hands_mean": {
                "path": str(settings.hands_mean_path),
                "exists": settings.hands_mean_path.is_file(),
            },
            "hands_std": {
                "path": str(settings.hands_std_path),
                "exists": settings.hands_std_path.is_file(),
            },
            "mediapipe_hand_landmarker": {
                "path": str(settings.mediapipe_model_path),
                "exists": settings.mediapipe_model_path.is_file(),
            },
            "idx_to_class": {
                "path": str(settings.idx_to_class_path),
                "exists": settings.idx_to_class_path.is_file(),
            },
        },
    }


@app.get("/api/model/info")
async def get_model_info() -> Dict[str, Any]:
    """Return authentic architecture, preprocessing, dataset, and recorded evaluation metadata."""
    return {
        "model_ready": state.recognizer is not None,
        "error": state.startup_error,
        "defaults": {
            "confidence_threshold": settings.default_confidence_threshold,
            "smoothing_window": settings.default_smoothing_window,
            "sequence_length": settings.sequence_length,
            "input_features": settings.input_features,
        },
        **state.project_metadata,
    }


@app.get("/api/model/vocabulary")
async def get_vocabulary() -> Dict[str, Any]:
    """Return the exact ordered 50 Top-50 WLASL gloss classes loaded from the checkpoint."""
    recognizer = _require_recognizer()
    return {
        "count": len(recognizer.bundle.top50_glosses),
        "classes": [
            {
                "output_index": idx,
                "original_wlasl_index": recognizer.bundle.top_classes[idx],
                "gloss": gloss,
            }
            for idx, gloss in enumerate(recognizer.bundle.top50_glosses)
        ],
    }


@app.get("/api/analytics")
async def get_analytics() -> Dict[str, Any]:
    """Return live + uploaded video analytics alongside authentic project evaluation metrics."""
    if state.analytics is None:
        state.analytics = AnalyticsStore(settings.analytics_file)
    return {
        "runtime_analytics": state.analytics.get_summary(),
        "model_evaluation": state.project_metadata.get("evaluation", {}),
        "model_architecture": state.project_metadata.get("model_architecture", {}),
        "dataset": state.project_metadata.get("dataset", {}),
    }


@app.delete("/api/analytics")
async def clear_analytics() -> Dict[str, Any]:
    """Clear recorded runtime inference events."""
    if state.analytics is None:
        state.analytics = AnalyticsStore(settings.analytics_file)
    state.analytics.clear()
    return {"cleared": True, "runtime_analytics": state.analytics.get_summary()}


@app.post("/api/predict/video")
async def predict_video(
    file: UploadFile = File(...),
    confidence_threshold: float = Form(default=settings.default_confidence_threshold),
    include_sliding_windows: bool = Form(default=True),
) -> Dict[str, Any]:
    """Process an uploaded video (MP4, MOV, AVI, MKV, WEBM) and return real HandsCNN50 predictions."""
    recognizer = _require_recognizer()

    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided in upload.")

    ext = Path(file.filename).suffix.lower()
    if ext not in settings.allowed_video_extensions:
        raise HTTPException(
            status_code=415,
            detail=(
                f"Unsupported video format '{ext or 'unknown'}'. "
                f"Supported formats: {', '.join(settings.allowed_video_extensions)}."
            ),
        )

    if not (0.05 <= confidence_threshold <= 0.99):
        raise HTTPException(status_code=422, detail="confidence_threshold must be between 0.05 and 0.99.")

    max_bytes = settings.max_upload_mb * 1024 * 1024
    temp_path: Optional[Path] = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext, prefix="signai_upload_") as tmp:
            temp_path = Path(tmp.name)
            total_written = 0
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_written += len(chunk)
                if total_written > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Video exceeds maximum allowed size of {settings.max_upload_mb} MB.",
                    )
                tmp.write(chunk)

        if total_written == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        result = await asyncio.to_thread(
            recognizer.process_uploaded_video,
            temp_path,
            confidence_threshold,
            include_sliding_windows,
        )
        result["filename"] = file.filename
        result["file_size_bytes"] = total_written
        return result

    except HTTPException:
        raise
    except InferenceError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected error processing uploaded video %s", file.filename)
        raise HTTPException(status_code=500, detail=f"Video processing failed: {exc}") from exc
    finally:
        await file.close()
        if temp_path is not None and temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass


@app.get("/api/camera/check")
async def check_local_camera() -> Dict[str, Any]:
    """Probe whether the Mac backend can open local webcam device 0 via OpenCV AVFoundation."""
    def _probe() -> Dict[str, Any]:
        backend = getattr(cv2, "CAP_AVFOUNDATION", cv2.CAP_ANY)
        cap = cv2.VideoCapture(0, backend)
        try:
            opened = cap.isOpened()
            if not opened:
                return {"available": False, "message": "Could not open local camera device 0 via OpenCV."}
            ok, frame = cap.read()
            if not ok or frame is None:
                return {"available": False, "message": "Camera opened but failed to return a frame."}
            h, w = frame.shape[:2]
            return {"available": True, "width": w, "height": h, "backend": "CAP_AVFOUNDATION"}
        finally:
            cap.release()

    return await asyncio.to_thread(_probe)


@app.websocket("/ws/live")
async def websocket_live_recognition(websocket: WebSocket) -> None:
    """
    Real-time browser webcam recognition WebSocket.

    Accepts:
      - JSON text frames: {"type": "frame", "image": "<base64>", "mirror": false}
      - JSON control frames: {"type": "config", "confidence_threshold": 0.6, "smoothing_window": 5}
      - JSON reset frames: {"type": "reset"} | {"type": "clear_history"}
      - Binary JPEG bytes
    """
    await websocket.accept()
    if state.recognizer is None or state.bundle is None:
        await websocket.send_json(
            {
                "type": "error",
                "message": state.startup_error or "Model inference engine is not ready.",
            }
        )
        await websocket.close(code=1011)
        return

    session = state.recognizer.create_live_session(source="live_webcam")
    processing_lock = asyncio.Lock()

    try:
        await websocket.send_json(
            {
                "type": "ready",
                "device": str(state.bundle.device),
                "sequence_length": settings.sequence_length,
                "confidence_threshold": session.confidence_threshold,
                "smoothing_window": session.smoothing_window_size,
            }
        )

        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break

            if "bytes" in message and message["bytes"] is not None:
                raw_bytes = message["bytes"]
                mirror = False
                async with processing_lock:
                    try:
                        frame = _decode_image_payload(raw_bytes)
                        result = await asyncio.to_thread(session.process_bgr_frame, frame, mirror)
                        await websocket.send_json(result)
                    except ValueError as exc:
                        await websocket.send_json({"type": "error", "message": str(exc)})
                    except Exception as exc:
                        logger.exception("Live frame inference failed")
                        await websocket.send_json({"type": "error", "message": f"Inference failed: {exc}"})
                continue

            text_data = message.get("text")
            if text_data is None:
                continue

            try:
                data = json.loads(text_data)
            except json.JSONDecodeError:
                await websocket.send_json({"type": "error", "message": "Invalid JSON message."})
                continue

            msg_type = data.get("type", "frame")
            if msg_type == "config":
                session.update_config(
                    confidence_threshold=data.get("confidence_threshold"),
                    smoothing_window=data.get("smoothing_window"),
                    window_seconds=data.get("window_seconds"),
                )
                await websocket.send_json(
                    {
                        "type": "config_ack",
                        "confidence_threshold": session.confidence_threshold,
                        "smoothing_window": session.smoothing_window_size,
                        "window_seconds": session.window_seconds,
                    }
                )
            elif msg_type == "reset":
                session.reset_buffer()
                await websocket.send_json({"type": "reset_ack", "buffer_count": 0})
            elif msg_type == "clear_history":
                session.clear_history()
                await websocket.send_json({"type": "history_cleared", "history": []})
            elif msg_type == "frame":
                image_data = data.get("image")
                if not image_data:
                    await websocket.send_json({"type": "error", "message": "Frame message missing 'image' field."})
                    continue
                mirror = bool(data.get("mirror", False))
                async with processing_lock:
                    try:
                        frame = _decode_image_payload(image_data)
                        result = await asyncio.to_thread(session.process_bgr_frame, frame, mirror)
                        await websocket.send_json(result)
                    except ValueError as exc:
                        await websocket.send_json({"type": "error", "message": str(exc)})
                    except Exception as exc:
                        logger.exception("Live frame inference failed")
                        await websocket.send_json({"type": "error", "message": f"Inference failed: {exc}"})
            else:
                await websocket.send_json({"type": "error", "message": f"Unknown message type '{msg_type}'."})

    except WebSocketDisconnect:
        logger.debug("Live webcam WebSocket client disconnected.")
    finally:
        session.close()


@app.websocket("/ws/local-camera")
async def websocket_local_camera(websocket: WebSocket) -> None:
    """
    Optional local Python OpenCV webcam stream (cv2.VideoCapture(0, CAP_AVFOUNDATION)),
    mirroring 07_realtimewebcaminference.ipynb Cell 15 for environments where direct
    OpenCV capture is preferred over browser WebRTC getUserMedia.
    """
    await websocket.accept()
    if state.recognizer is None or state.bundle is None:
        await websocket.send_json({"type": "error", "message": state.startup_error or "Model not ready."})
        await websocket.close(code=1011)
        return

    backend = getattr(cv2, "CAP_AVFOUNDATION", cv2.CAP_ANY)
    cap = await asyncio.to_thread(cv2.VideoCapture, 0, backend)
    if not cap.isOpened():
        cap.release()
        await websocket.send_json(
            {
                "type": "error",
                "message": "Could not open local macOS camera via OpenCV. Check macOS Camera permissions or use Browser Webcam mode.",
            }
        )
        await websocket.close(code=1011)
        return

    session = state.recognizer.create_live_session(source="local_camera")
    stop_event = asyncio.Event()

    async def _listen_controls() -> None:
        try:
            while not stop_event.is_set():
                msg = await websocket.receive_text()
                data = json.loads(msg)
                msg_type = data.get("type")
                if msg_type == "config":
                    session.update_config(
                        confidence_threshold=data.get("confidence_threshold"),
                        smoothing_window=data.get("smoothing_window"),
                        window_seconds=data.get("window_seconds"),
                    )
                elif msg_type == "reset":
                    session.reset_buffer()
                elif msg_type == "clear_history":
                    session.clear_history()
                elif msg_type == "stop":
                    stop_event.set()
        except Exception:
            stop_event.set()

    control_task = asyncio.create_task(_listen_controls())

    try:
        while not stop_event.is_set():
            ok, frame = await asyncio.to_thread(cap.read)
            if not ok or frame is None:
                await websocket.send_json({"type": "error", "message": "Failed to capture frame from local camera."})
                break

            # Detect on unmirrored frame (matching WLASL training & webcam_inference.py),
            # then mirror display preview and flip returned landmarks horizontally.
            result = await asyncio.to_thread(session.process_bgr_frame, frame, False)
            if result.get("hands"):
                result["hands"] = [
                    [{"x": 1.0 - lm["x"], "y": lm["y"], "z": lm["z"]} for lm in hand]
                    for hand in result["hands"]
                ]

            mirrored = cv2.flip(frame, 1)
            preview = cv2.resize(mirrored, (640, int(640 * mirrored.shape[0] / max(1, mirrored.shape[1]))))
            ok_enc, buf = cv2.imencode(".jpg", preview, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            if ok_enc:
                result["frame_jpeg_b64"] = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

            await websocket.send_json(result)
            await asyncio.sleep(0.05)  # ~20 FPS cap
    except WebSocketDisconnect:
        logger.debug("Local OpenCV camera WebSocket disconnected.")
    finally:
        stop_event.set()
        control_task.cancel()
        cap.release()
        session.close()


@app.exception_handler(Exception)
async def global_exception_handler(_request, exc: Exception):
    logger.exception("Unhandled API exception: %s", exc)
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})
