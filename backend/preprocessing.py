"""Exact landmark preprocessing and 128-feature vector construction matching training & inference notebooks."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np

from backend.config import settings

# Standard MediaPipe 21-landmark hand skeleton connections
HAND_CONNECTIONS: List[Tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def resize_preserving_aspect(frame: np.ndarray, max_dimension: int = settings.max_image_dimension) -> np.ndarray:
    """Resize BGR frame preserving aspect ratio so max(width, height) <= max_dimension."""
    height, width = frame.shape[:2]
    if height == 0 or width == 0:
        return frame
    scale = min(max_dimension / max(height, width), 1.0)
    if scale >= 1.0:
        return frame
    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))
    return cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_AREA)


def preprocess_hand(
    hand: np.ndarray,
    hands_mean: np.ndarray,
    hands_std: np.ndarray,
    min_scale: float = settings.min_hand_scale,
) -> np.ndarray:
    """Apply wrist-relative translation, palm-scale normalization, and training Z-score standardization."""
    coords = np.asarray(hand, dtype=np.float32).copy()
    if coords.shape != (settings.num_landmarks, settings.coords_per_landmark):
        raise ValueError(f"Expected hand landmark array of shape (21, 3), got {coords.shape}.")

    # Wrist-relative translation (landmark 0 is wrist)
    wrist = coords[0].copy()
    coords = coords - wrist

    # Palm scale normalization (wrist to middle finger MCP landmark 9)
    scale = float(np.linalg.norm(coords[9]))
    if scale < min_scale:
        scale = min_scale
    coords = coords / scale

    # Training-statistics standardization
    coords = (coords - hands_mean) / hands_std
    return coords.astype(np.float32)


def extract_frame_features(
    hand_landmarks: Sequence[Sequence[Any]],
    hands_mean: np.ndarray,
    hands_std: np.ndarray,
) -> Tuple[np.ndarray, int, List[List[Dict[str, float]]]]:
    """
    Build the exact 128-feature vector (2 * 21 * 3 + 2) for one frame.

    Missing hands remain zero-filled with presence indicator 0.0.
    Detected hands are sorted left-to-right by wrist X-coordinate (landmark 0).
    Returns:
        features: np.ndarray of shape (128,), dtype float32
        hands_detected: int count of detected hands (capped at 2 slots for model input)
        serialized_hands: raw normalized [0..1] image-space landmarks for UI skeleton overlay
    """
    frame_tensor = np.zeros((settings.num_hands, settings.num_landmarks, settings.coords_per_landmark), dtype=np.float32)
    presence = np.zeros(settings.num_hands, dtype=np.float32)

    detected_hands = sorted(hand_landmarks or [], key=lambda hand: hand[0].x)

    serialized_hands: List[List[Dict[str, float]]] = []
    for slot_idx, landmarks in enumerate(detected_hands[: settings.num_hands]):
        raw = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)
        frame_tensor[slot_idx] = preprocess_hand(raw, hands_mean, hands_std)
        presence[slot_idx] = 1.0

        serialized_hands.append(
            [{"x": float(lm.x), "y": float(lm.y), "z": float(lm.z)} for lm in landmarks]
        )

    features = np.concatenate([frame_tensor.flatten(), presence]).astype(np.float32)
    return features, len(detected_hands), serialized_hands
