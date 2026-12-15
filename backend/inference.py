"""Real-time sequence inference, smoothing, and uploaded video processing for SignAI."""

from __future__ import annotations

import logging
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

import cv2
import numpy as np
import torch

from backend.analytics_store import AnalyticsStore
from backend.config import Settings
from backend.hand_detector import HandDetector, create_image_detector, create_video_detector
from backend.model_loader import LoadedModelBundle
from backend.preprocessing import extract_frame_features, resize_preserving_aspect

logger = logging.getLogger(__name__)


class InferenceError(RuntimeError):
    """Raised when model inference or video processing fails."""


class SignRecognizer:
    """Encapsulates PyTorch sequence inference and video/live frame pipelines."""

    def __init__(
        self,
        settings: Settings,
        bundle: LoadedModelBundle,
        analytics: AnalyticsStore,
    ) -> None:
        self.settings = settings
        self.bundle = bundle
        self.analytics = analytics
        self._image_detector: Optional[HandDetector] = create_image_detector(settings)

    def close(self) -> None:
        if self._image_detector is not None:
            self._image_detector.close()
            self._image_detector = None

    def predict_sequence(
        self,
        sequence: np.ndarray,
        confidence_threshold: float | None = None,
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """Run PyTorch HandsCNN50 inference on a (16, 128) float32 sequence."""
        expected_shape = (self.settings.sequence_length, self.settings.input_features)
        seq = np.asarray(sequence, dtype=np.float32)
        if seq.shape != expected_shape:
            raise InferenceError(f"Expected sequence shape {expected_shape}, got {seq.shape}.")
        if not np.isfinite(seq).all():
            raise InferenceError("Sequence contains NaN or Inf values.")

        threshold = (
            self.settings.default_confidence_threshold
            if confidence_threshold is None
            else float(confidence_threshold)
        )

        start = time.perf_counter()
        tensor = torch.from_numpy(seq).unsqueeze(0).to(self.bundle.device)
        with torch.inference_mode():
            logits = self.bundle.model(tensor)
            probabilities = torch.softmax(logits, dim=1)[0]
            top_probs, top_indices = torch.topk(probabilities, k=min(top_k, len(self.bundle.top50_glosses)))

        latency_ms = (time.perf_counter() - start) * 1000.0
        top_probs_list = top_probs.detach().cpu().tolist()
        top_idx_list = top_indices.detach().cpu().tolist()

        candidates = [
            {
                "gloss": self.bundle.top50_glosses[idx],
                "class_index": int(idx),
                "confidence": round(float(prob), 4),
            }
            for idx, prob in zip(top_idx_list, top_probs_list)
        ]

        best = candidates[0]
        accepted = best["confidence"] >= threshold

        return {
            "gloss": best["gloss"] if accepted else "Uncertain",
            "raw_gloss": best["gloss"],
            "confidence": best["confidence"],
            "accepted": accepted,
            "threshold": threshold,
            "latency_ms": round(latency_ms, 2),
            "top_candidates": candidates,
        }

    def process_uploaded_video(
        self,
        video_path: Path,
        confidence_threshold: float | None = None,
        include_sliding_windows: bool = True,
    ) -> Dict[str, Any]:
        """
        Process an uploaded video file using the exact training-time 16-frame uniform sampling
        pipeline (03B_handlandmark.ipynb + HandsCNN50) plus optional temporal window scan.
        """
        if self._image_detector is None:
            raise InferenceError("MediaPipe image detector is not initialized.")

        threshold = (
            self.settings.default_confidence_threshold
            if confidence_threshold is None
            else float(confidence_threshold)
        )

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise InferenceError("Could not open uploaded video. Verify file format and codec.")

        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            reported_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

            frames: List[np.ndarray] = []
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(frame)
        finally:
            cap.release()

        total_frames = len(frames)
        if total_frames == 0:
            raise InferenceError("Uploaded video contains zero readable frames.")

        duration_sec = round(total_frames / fps, 2) if fps > 0 else None

        # Sample 16 uniformly spaced frames exactly as in 03B_handlandmark.ipynb
        sample_indices = np.linspace(0, total_frames - 1, self.settings.sequence_length, dtype=int)
        sequence_features = np.zeros(
            (self.settings.sequence_length, self.settings.input_features),
            dtype=np.float32,
        )

        frames_with_hands = 0
        total_hand_slots_detected = 0
        sampled_frame_summaries: List[Dict[str, Any]] = []

        t0 = time.perf_counter()
        for seq_pos, frame_idx in enumerate(sample_indices):
            resized = resize_preserving_aspect(frames[int(frame_idx)], self.settings.max_image_dimension)
            detection = self._image_detector.detect_bgr(resized)
            features, hands_count, serialized_hands = extract_frame_features(
                detection["hand_landmarks"],
                self.bundle.hands_mean,
                self.bundle.hands_std,
            )
            sequence_features[seq_pos] = features
            if hands_count > 0:
                frames_with_hands += 1
            total_hand_slots_detected += min(hands_count, self.settings.num_hands)
            sampled_frame_summaries.append(
                {
                    "sequence_index": seq_pos,
                    "frame_index": int(frame_idx),
                    "hands_detected": hands_count,
                    "handedness": detection["handedness"],
                    "landmarks": serialized_hands,
                }
            )

        if frames_with_hands == 0:
            return {
                "status": "no_hands_detected",
                "message": "No hands were detected in the sampled frames of this video.",
                "video_metadata": {
                    "total_frames": total_frames,
                    "reported_frames": reported_frame_count,
                    "fps": round(fps, 2) if fps > 0 else None,
                    "duration_seconds": duration_sec,
                    "resolution": f"{width}x{height}" if width and height else None,
                    "sampled_frames": self.settings.sequence_length,
                    "frames_with_hands": 0,
                    "insufficient_frames": total_frames < self.settings.sequence_length,
                },
                "prediction": None,
                "timeline_segments": [],
                "sampled_frames": sampled_frame_summaries,
            }

        primary_prediction = self.predict_sequence(sequence_features, confidence_threshold=threshold, top_k=5)

        # Optional temporal window scan for longer videos (> 24 frames)
        timeline_segments: List[Dict[str, Any]] = []
        if include_sliding_windows and total_frames > 24:
            stride = max(4, (total_frames - self.settings.sequence_length) // 6)
            starts = list(range(0, max(1, total_frames - self.settings.sequence_length + 1), stride))[:8]
            for start_idx in starts:
                win_feats = []
                win_hands = 0
                for offset in range(self.settings.sequence_length):
                    idx = min(start_idx + offset, total_frames - 1)
                    resized = resize_preserving_aspect(frames[idx], self.settings.max_image_dimension)
                    det = self._image_detector.detect_bgr(resized)
                    feat, h_count, _ = extract_frame_features(
                        det["hand_landmarks"],
                        self.bundle.hands_mean,
                        self.bundle.hands_std,
                    )
                    if h_count > 0:
                        win_hands += 1
                    win_feats.append(feat)
                if win_hands >= 4:
                    seg_pred = self.predict_sequence(np.stack(win_feats), confidence_threshold=threshold, top_k=3)
                    timeline_segments.append(
                        {
                            "start_frame": int(start_idx),
                            "end_frame": int(min(start_idx + self.settings.sequence_length - 1, total_frames - 1)),
                            "start_seconds": round(start_idx / fps, 2) if fps > 0 else None,
                            "end_seconds": round(min(start_idx + self.settings.sequence_length - 1, total_frames - 1) / fps, 2) if fps > 0 else None,
                            "frames_with_hands": win_hands,
                            "gloss": seg_pred["gloss"],
                            "raw_gloss": seg_pred["raw_gloss"],
                            "confidence": seg_pred["confidence"],
                            "accepted": seg_pred["accepted"],
                        }
                    )

        processing_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # Record genuine prediction event in analytics when above threshold
        if primary_prediction["accepted"]:
            self.analytics.record_prediction(
                gloss=primary_prediction["raw_gloss"],
                confidence=primary_prediction["confidence"],
                source="video_upload",
                hands_detected=max(1, round(total_hand_slots_detected / max(1, frames_with_hands))),
                latency_ms=primary_prediction["latency_ms"],
                metadata={
                    "filename": video_path.name,
                    "total_frames": total_frames,
                    "frames_with_hands": frames_with_hands,
                },
            )

        return {
            "status": "completed",
            "message": (
                f"Predicted '{primary_prediction['raw_gloss']}' ({primary_prediction['confidence']:.1%})"
                if primary_prediction["accepted"]
                else f"Low confidence ({primary_prediction['confidence']:.1%}) below threshold ({threshold:.0%}); top candidate was '{primary_prediction['raw_gloss']}'."
            ),
            "processing_time_ms": processing_ms,
            "video_metadata": {
                "total_frames": total_frames,
                "reported_frames": reported_frame_count,
                "fps": round(fps, 2) if fps > 0 else None,
                "duration_seconds": duration_sec,
                "resolution": f"{width}x{height}" if width and height else None,
                "sampled_frames": self.settings.sequence_length,
                "frames_with_hands": frames_with_hands,
                "hand_slot_coverage": round(total_hand_slots_detected / (self.settings.sequence_length * 2), 4),
                "insufficient_frames": total_frames < self.settings.sequence_length,
            },
            "prediction": primary_prediction,
            "timeline_segments": timeline_segments,
            "sampled_frames": sampled_frame_summaries,
        }

    def create_live_session(
        self,
        source: str = "live_webcam",
        confidence_threshold: float | None = None,
        smoothing_window: int | None = None,
        window_seconds: float = 2.5,
    ) -> "LiveRecognitionSession":
        return LiveRecognitionSession(
            recognizer=self,
            source=source,
            confidence_threshold=confidence_threshold,
            smoothing_window=smoothing_window,
            window_seconds=window_seconds,
        )


class LiveRecognitionSession:
    """Stateful per-connection live frame buffer, MediaPipe VIDEO detector, and debounced predictor."""

    def __init__(
        self,
        recognizer: SignRecognizer,
        source: str = "live_webcam",
        confidence_threshold: float | None = None,
        smoothing_window: int | None = None,
        window_seconds: float = 2.5,
    ) -> None:
        self.recognizer = recognizer
        self.settings = recognizer.settings
        self.source = source
        self.confidence_threshold = (
            self.settings.default_confidence_threshold
            if confidence_threshold is None
            else float(confidence_threshold)
        )
        self.smoothing_window_size = max(
            1,
            min(15, int(smoothing_window or 3)),
        )
        self.window_seconds = max(0.0, min(10.0, float(window_seconds)))

        self.detector: HandDetector = create_video_detector(self.settings)
        # Stores (monotonic_timestamp, 128-dim float32 feature vector)
        self.sequence_buffer: Deque[tuple[float, np.ndarray]] = deque()
        self.prob_history: Deque[np.ndarray] = deque(maxlen=self.smoothing_window_size)
        self.history: List[Dict[str, Any]] = []

        self._no_hand_streak = 0
        self._last_committed_gloss: Optional[str] = None
        self._last_committed_time: float = 0.0
        self._start_monotonic = time.monotonic()

    def update_config(
        self,
        confidence_threshold: float | None = None,
        smoothing_window: int | None = None,
        window_seconds: float | None = None,
    ) -> None:
        if confidence_threshold is not None:
            self.confidence_threshold = float(max(0.05, min(0.99, confidence_threshold)))
        if smoothing_window is not None:
            new_size = max(1, min(15, int(smoothing_window)))
            if new_size != self.smoothing_window_size:
                self.smoothing_window_size = new_size
                self.prob_history = deque(self.prob_history, maxlen=new_size)
        if window_seconds is not None:
            self.window_seconds = max(0.0, min(10.0, float(window_seconds)))

    def reset_buffer(self) -> None:
        self.sequence_buffer.clear()
        self.prob_history.clear()
        self._no_hand_streak = 0

    def clear_history(self) -> None:
        self.history.clear()
        self._last_committed_gloss = None
        self._last_committed_time = 0.0

    def close(self) -> None:
        self.detector.close()

    def _sample_sequence(self) -> np.ndarray:
        """Sample 16 evenly spaced frames across the active temporal buffer (matching webcam_inference.py)."""
        feats = [item[1] for item in self.sequence_buffer]
        indices = np.linspace(0, len(feats) - 1, self.settings.sequence_length).round().astype(int)
        return np.asarray([feats[idx] for idx in indices], dtype=np.float32)

    def process_bgr_frame(self, bgr_frame: np.ndarray, mirror: bool = False) -> Dict[str, Any]:
        """Process one live BGR frame through OpenCV, MediaPipe, temporal buffer, and HandsCNN50."""
        frame_start = time.perf_counter()
        frame = cv2.flip(bgr_frame, 1) if mirror else bgr_frame
        resized = resize_preserving_aspect(frame, self.settings.max_image_dimension)

        now_mono = time.monotonic()
        timestamp_ms = max(1, int((now_mono - self._start_monotonic) * 1000))
        detection = self.detector.detect_bgr(resized, timestamp_ms=timestamp_ms)
        hand_landmarks = detection["hand_landmarks"]

        features, hands_detected, serialized_hands = extract_frame_features(
            hand_landmarks,
            self.recognizer.bundle.hands_mean,
            self.recognizer.bundle.hands_std,
        )

        committed_event: Optional[Dict[str, Any]] = None
        prediction_payload: Optional[Dict[str, Any]] = None
        window_duration = 0.0

        if hands_detected == 0:
            self._no_hand_streak += 1
            if self._no_hand_streak >= self.settings.no_hand_reset_frames:
                self.sequence_buffer.clear()
                self.prob_history.clear()
                self._last_committed_gloss = None
                status = "no_hands"
                status_message = "No hands detected — place one or both hands clearly in view."
            else:
                status = "no_hands"
                status_message = "Hand temporarily lost — keep hand steady in frame."
        else:
            self._no_hand_streak = 0
            self.sequence_buffer.append((now_mono, features))

            if self.window_seconds > 0.0:
                while (
                    self.sequence_buffer
                    and (now_mono - self.sequence_buffer[0][0]) > self.window_seconds
                ):
                    self.sequence_buffer.popleft()
                if len(self.sequence_buffer) > 1:
                    window_duration = now_mono - self.sequence_buffer[0][0]
                window_ready = (
                    len(self.sequence_buffer) >= self.settings.sequence_length
                    and window_duration >= (self.window_seconds - 0.05)
                )
            else:
                while len(self.sequence_buffer) > self.settings.sequence_length:
                    self.sequence_buffer.popleft()
                if len(self.sequence_buffer) > 1:
                    window_duration = now_mono - self.sequence_buffer[0][0]
                window_ready = len(self.sequence_buffer) >= self.settings.sequence_length

            if not window_ready:
                status = "collecting_frames"
                if self.window_seconds > 0.0:
                    status_message = (
                        f"Collecting {self.window_seconds:.1f}s signing sequence "
                        f"({window_duration:.1f}/{self.window_seconds:.1f}s · {len(self.sequence_buffer)} frames)..."
                    )
                else:
                    status_message = (
                        f"Collecting motion sequence ({len(self.sequence_buffer)}/{self.settings.sequence_length} frames)..."
                    )
            else:
                seq_array = self._sample_sequence()
                t_inf = time.perf_counter()
                tensor = torch.from_numpy(seq_array).unsqueeze(0).to(self.recognizer.bundle.device)
                with torch.inference_mode():
                    logits = self.recognizer.bundle.model(tensor)
                    raw_probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
                latency_ms = round((time.perf_counter() - t_inf) * 1000.0, 2)

                # Smooth probabilities across recent inference steps (matching webcam_inference.py)
                self.prob_history.append(raw_probs)
                avg_probs = np.mean(np.stack(self.prob_history, axis=0), axis=0)
                top_indices = np.argsort(avg_probs)[-5:][::-1]

                candidates = [
                    {
                        "gloss": self.recognizer.bundle.top50_glosses[int(idx)],
                        "class_index": int(idx),
                        "confidence": round(float(avg_probs[int(idx)]), 4),
                    }
                    for idx in top_indices
                ]
                best = candidates[0]
                accepted = best["confidence"] >= self.confidence_threshold

                prediction_payload = {
                    "gloss": best["gloss"] if accepted else "Uncertain",
                    "raw_gloss": best["gloss"],
                    "smoothed_gloss": best["gloss"] if accepted else "Uncertain",
                    "smoothing_votes": len(self.prob_history),
                    "smoothing_window": self.smoothing_window_size,
                    "confidence": best["confidence"],
                    "accepted": accepted,
                    "threshold": self.confidence_threshold,
                    "latency_ms": latency_ms,
                    "top_candidates": candidates,
                }

                if accepted:
                    status = "recognized"
                    status_message = f"Recognized '{best['gloss']}' ({best['confidence']:.1%})"

                    # Commit to history & persistent analytics with duplicate suppression
                    is_new_sign = best["gloss"] != self._last_committed_gloss
                    cooldown_elapsed = (
                        now_mono - self._last_committed_time
                    ) >= self.settings.duplicate_cooldown_seconds

                    if is_new_sign or cooldown_elapsed:
                        self._last_committed_gloss = best["gloss"]
                        self._last_committed_time = now_mono
                        recorded = self.recognizer.analytics.record_prediction(
                            gloss=best["gloss"],
                            confidence=best["confidence"],
                            source=self.source,
                            hands_detected=hands_detected,
                            latency_ms=latency_ms,
                        )
                        history_item = {
                            "id": recorded["id"],
                            "gloss": best["gloss"],
                            "confidence": best["confidence"],
                            "hands_detected": hands_detected,
                            "timestamp": recorded["timestamp"],
                        }
                        self.history.insert(0, history_item)
                        self.history = self.history[:50]
                        committed_event = history_item
                else:
                    status = "uncertain"
                    status_message = (
                        f"Low confidence ({best['confidence']:.1%} < {self.confidence_threshold:.0%}) — hold sign steadily."
                    )

        total_ms = round((time.perf_counter() - frame_start) * 1000.0, 2)

        if self.window_seconds > 0.0:
            buffer_pct = min(
                100,
                round(
                    min(
                        window_duration / max(0.1, self.window_seconds),
                        len(self.sequence_buffer) / max(1, self.settings.sequence_length),
                    )
                    * 100
                ),
            )
        else:
            buffer_pct = min(100, round((len(self.sequence_buffer) / max(1, self.settings.sequence_length)) * 100))

        return {
            "type": "prediction",
            "status": status,
            "status_message": status_message,
            "hands_detected": hands_detected,
            "handedness": detection["handedness"],
            "hands": serialized_hands,
            "buffer_count": len(self.sequence_buffer),
            "buffer_target": self.settings.sequence_length,
            "window_duration": round(window_duration, 2),
            "window_seconds": self.window_seconds,
            "buffer_progress": buffer_pct,
            "confidence_threshold": self.confidence_threshold,
            "smoothing_window": self.smoothing_window_size,
            "prediction": prediction_payload,
            "committed_event": committed_event,
            "history": self.history[:20],
            "processing_ms": total_ms,
        }
