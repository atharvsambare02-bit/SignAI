"""MediaPipe Hand Landmarker wrapper supporting IMAGE mode (uploads) and VIDEO mode (live streams)."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any, Dict, List

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from backend.config import Settings

logger = logging.getLogger(__name__)


class HandDetectorError(RuntimeError):
    """Raised when MediaPipe HandLandmarker cannot be initialized or fails detection."""


class HandDetector:
    """Thread-safe MediaPipe HandLandmarker wrapper for single-frame or video-stream detection."""

    def __init__(
        self,
        model_asset_path: Path,
        running_mode: str = "IMAGE",
        num_hands: int = 2,
        min_detection_confidence: float = 0.35,
        min_presence_confidence: float = 0.35,
        min_tracking_confidence: float = 0.35,
    ) -> None:
        if not model_asset_path.is_file():
            raise HandDetectorError(f"MediaPipe hand_landmarker.task not found at {model_asset_path}")

        self._mode = running_mode.upper()
        self._lock = threading.Lock()
        self._last_timestamp_ms = 0

        mode_enum = (
            mp_vision.RunningMode.VIDEO
            if self._mode == "VIDEO"
            else mp_vision.RunningMode.IMAGE
        )

        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_asset_path)),
            running_mode=mode_enum,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

        try:
            self._landmarker = mp_vision.HandLandmarker.create_from_options(options)
        except Exception as exc:
            raise HandDetectorError(f"Failed to initialize MediaPipe HandLandmarker: {exc}") from exc

        logger.debug("Initialized MediaPipe HandLandmarker in %s mode", self._mode)

    def detect_bgr(self, bgr_frame: np.ndarray, timestamp_ms: int | None = None) -> Dict[str, Any]:
        """Run MediaPipe hand landmark detection on a BGR OpenCV frame."""
        if bgr_frame is None or bgr_frame.size == 0:
            raise HandDetectorError("Empty image frame provided to hand detector.")

        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        with self._lock:
            if self._landmarker is None:
                raise HandDetectorError("HandDetector has already been closed.")

            if self._mode == "VIDEO":
                if timestamp_ms is None or timestamp_ms <= self._last_timestamp_ms:
                    timestamp_ms = self._last_timestamp_ms + 33
                self._last_timestamp_ms = int(timestamp_ms)
                result = self._landmarker.detect_for_video(mp_image, self._last_timestamp_ms)
            else:
                result = self._landmarker.detect(mp_image)

        handedness: List[str] = []
        if getattr(result, "handedness", None):
            for hand_cats in result.handedness:
                if hand_cats:
                    handedness.append(str(hand_cats[0].category_name))

        return {
            "hand_landmarks": result.hand_landmarks or [],
            "handedness": handedness,
        }

    def close(self) -> None:
        with self._lock:
            if self._landmarker is not None:
                try:
                    self._landmarker.close()
                except Exception:
                    pass
                self._landmarker = None


def create_image_detector(settings: Settings) -> HandDetector:
    """Create a stateless IMAGE-mode detector for uploaded videos and individual snapshots."""
    return HandDetector(
        model_asset_path=settings.mediapipe_model_path,
        running_mode="IMAGE",
        num_hands=settings.num_hands,
        min_detection_confidence=settings.min_hand_detection_confidence,
        min_presence_confidence=settings.min_hand_presence_confidence,
        min_tracking_confidence=settings.min_tracking_confidence,
    )


def create_video_detector(settings: Settings) -> HandDetector:
    """Create a stateful VIDEO-mode detector for a live webcam recognition session."""
    return HandDetector(
        model_asset_path=settings.mediapipe_model_path,
        running_mode="VIDEO",
        num_hands=settings.num_hands,
        min_detection_confidence=settings.min_hand_detection_confidence,
        min_presence_confidence=settings.min_hand_presence_confidence,
        min_tracking_confidence=settings.min_tracking_confidence,
    )
