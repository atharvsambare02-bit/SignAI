"""Configuration settings and artifact path resolution for the SignAI backend."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import torch


PROJECT_ROOT = Path(__file__).resolve().parent.parent
HOME_DIR = Path.home()


def _load_dotenv(env_path: Path) -> None:
    """Load simple KEY=VALUE pairs from a .env file if present without overriding existing env vars."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv(PROJECT_ROOT / ".env")


def _resolve_path(env_key: str, candidates: List[Path]) -> Path:
    """Return explicit env var path if set, otherwise first existing candidate or primary candidate."""
    override = os.environ.get(env_key)
    if override:
        return Path(override).expanduser()
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def select_torch_device() -> torch.device:
    """Select preferred compute device (MPS on Apple Silicon, CUDA, or CPU)."""
    preferred = os.environ.get("SIGNAI_DEVICE", "auto").strip().lower()
    if preferred in {"cpu", "mps", "cuda"}:
        if preferred == "mps" and torch.backends.mps.is_available():
            return torch.device("mps")
        if preferred == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        if preferred == "cpu":
            return torch.device("cpu")

    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings for SignAI model inference and API server."""

    project_root: Path = PROJECT_ROOT
    backend_dir: Path = PROJECT_ROOT / "backend"
    models_dir: Path = PROJECT_ROOT / "models"
    data_dir: Path = PROJECT_ROOT / "backend" / "data"

    checkpoint_path: Path = field(
        default_factory=lambda: _resolve_path(
            "SIGNAI_CHECKPOINT_PATH",
            [
                PROJECT_ROOT / "models" / "hands_cnn_top50_best.pt",
                HOME_DIR / "models" / "trained" / "hands_cnn_top50_best.pt",
            ],
        )
    )
    hands_mean_path: Path = field(
        default_factory=lambda: _resolve_path(
            "SIGNAI_HANDS_MEAN_PATH",
            [
                PROJECT_ROOT / "models" / "hands_mean.npy",
                HOME_DIR / "Downloads" / "archive" / "processed" / "multimodal" / "normalization" / "hands_mean.npy",
            ],
        )
    )
    hands_std_path: Path = field(
        default_factory=lambda: _resolve_path(
            "SIGNAI_HANDS_STD_PATH",
            [
                PROJECT_ROOT / "models" / "hands_std.npy",
                HOME_DIR / "Downloads" / "archive" / "processed" / "multimodal" / "normalization" / "hands_std.npy",
            ],
        )
    )
    mediapipe_model_path: Path = field(
        default_factory=lambda: _resolve_path(
            "SIGNAI_MEDIAPIPE_MODEL_PATH",
            [
                PROJECT_ROOT / "models" / "mediapipe" / "hand_landmarker.task",
                HOME_DIR / "models" / "mediapipe" / "hand_landmarker.task",
                HOME_DIR / "Downloads" / "archive" / "processed" / "hand_landmarker.task",
            ],
        )
    )
    idx_to_class_path: Path = field(
        default_factory=lambda: _resolve_path(
            "SIGNAI_IDX_TO_CLASS_PATH",
            [
                PROJECT_ROOT / "models" / "metadata" / "idx_to_class.json",
                HOME_DIR / "Downloads" / "archive" / "processed" / "idx_to_class.json",
            ],
        )
    )
    dataset_config_path: Path = field(
        default_factory=lambda: _resolve_path(
            "SIGNAI_DATASET_CONFIG_PATH",
            [
                PROJECT_ROOT / "models" / "metadata" / "dataset_config.json",
                HOME_DIR / "Downloads" / "archive" / "processed" / "dataset_config.json",
            ],
        )
    )
    dataset_quality_report_path: Path = field(
        default_factory=lambda: _resolve_path(
            "SIGNAI_DATASET_QUALITY_REPORT_PATH",
            [
                PROJECT_ROOT / "models" / "metadata" / "dataset_quality_report.json",
                HOME_DIR / "Downloads" / "archive" / "processed" / "dataset_quality_report.json",
            ],
        )
    )
    preprocessing_config_path: Path = field(
        default_factory=lambda: _resolve_path(
            "SIGNAI_PREPROCESSING_CONFIG_PATH",
            [
                PROJECT_ROOT / "models" / "metadata" / "preprocessing_config.json",
                HOME_DIR / "Downloads" / "archive" / "processed" / "multimodal" / "preprocessing_config.json",
            ],
        )
    )
    training_config_path: Path = field(
        default_factory=lambda: _resolve_path(
            "SIGNAI_TRAINING_CONFIG_PATH",
            [
                PROJECT_ROOT / "models" / "metadata" / "training_config.json",
                HOME_DIR / "Downloads" / "archive" / "processed" / "multimodal" / "training_config.json",
            ],
        )
    )
    model_notebook_path: Path = field(
        default_factory=lambda: _resolve_path(
            "SIGNAI_MODEL_NOTEBOOK_PATH",
            [PROJECT_ROOT / "06_modeldevelopment.ipynb"],
        )
    )

    # Exact model & preprocessing constants from training / inference notebooks
    sequence_length: int = 16
    num_hands: int = 2
    num_landmarks: int = 21
    coords_per_landmark: int = 3
    input_features: int = 128  # 2 * 21 * 3 + 2
    num_classes: int = 50
    min_hand_scale: float = 0.01  # From 04_multimodal_processing.ipynb Cell 17
    max_image_dimension: int = 512  # From 03B_handlandmark.ipynb Cell 15
    min_hand_detection_confidence: float = 0.35
    min_hand_presence_confidence: float = 0.35
    min_tracking_confidence: float = 0.35

    # Runtime inference defaults
    default_confidence_threshold: float = float(os.environ.get("SIGNAI_CONFIDENCE_THRESHOLD", "0.60"))
    default_smoothing_window: int = int(os.environ.get("SIGNAI_SMOOTHING_WINDOW", "5"))
    duplicate_cooldown_seconds: float = float(os.environ.get("SIGNAI_DUPLICATE_COOLDOWN_SEC", "2.5"))
    no_hand_reset_frames: int = int(os.environ.get("SIGNAI_NO_HAND_RESET_FRAMES", "5"))

    # Video upload limits
    max_upload_mb: int = int(os.environ.get("SIGNAI_MAX_UPLOAD_MB", "100"))
    allowed_video_extensions: tuple[str, ...] = (".mp4", ".mov", ".avi", ".mkv", ".webm")

    # Server configuration
    host: str = os.environ.get("SIGNAI_HOST", "0.0.0.0")
    port: int = int(os.environ.get("SIGNAI_PORT", "8000"))
    cors_origins: List[str] = field(
        default_factory=lambda: [
            origin.strip()
            for origin in os.environ.get(
                "SIGNAI_CORS_ORIGINS",
                "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173",
            ).split(",")
            if origin.strip()
        ]
    )

    @property
    def analytics_file(self) -> Path:
        return self.data_dir / "analytics_events.json"


settings = Settings()
