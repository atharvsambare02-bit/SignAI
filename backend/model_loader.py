"""PyTorch model definition, checkpoint validation, and project evaluation metadata loader."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

from backend.config import Settings, select_torch_device

logger = logging.getLogger(__name__)


class ModelLoadError(RuntimeError):
    """Raised when a required model checkpoint, normalization statistic, or mapping is missing or invalid."""


class HandsCNN50(nn.Module):
    """Temporal 1D-CNN classifier trained in 06_modeldevelopment.ipynb for Top-50 WLASL signs."""

    def __init__(self, num_classes: int = 50) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Conv1d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input shape: (batch, sequence_length=16, features=128) -> (batch, 128, 16)
        x = x.transpose(1, 2)
        x = self.features(x)
        return self.classifier(x)


@dataclass
class LoadedModelBundle:
    """Container for the loaded PyTorch model, normalization vectors, and Top-50 vocabulary."""

    model: HandsCNN50
    device: torch.device
    top50_glosses: List[str]
    top_classes: List[int]
    class_mapping: Dict[int, int]
    checkpoint_epoch: Optional[int]
    val_macro_f1: Optional[float]
    parameter_count: int
    checkpoint_path: Path
    hands_mean: np.ndarray
    hands_std: np.ndarray


def _load_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Could not parse JSON file %s: %s", path, exc)
        return None


def load_model_bundle(settings: Settings) -> LoadedModelBundle:
    """Load and validate the trained HandsCNN50 checkpoint, normalization stats, and class mapping."""
    missing_items: List[str] = []
    required_files = {
        "Trained PyTorch checkpoint (hands_cnn_top50_best.pt)": settings.checkpoint_path,
        "Hand mean statistics (hands_mean.npy)": settings.hands_mean_path,
        "Hand std statistics (hands_std.npy)": settings.hands_std_path,
        "Class index mapping (idx_to_class.json)": settings.idx_to_class_path,
        "MediaPipe hand landmarker model (hand_landmarker.task)": settings.mediapipe_model_path,
    }
    for label, path in required_files.items():
        if not path.is_file():
            missing_items.append(f"{label} expected at {path}")

    if missing_items:
        raise ModelLoadError("Missing required model artifacts: " + "; ".join(missing_items))

    # Load and validate normalization statistics
    try:
        hands_mean = np.load(settings.hands_mean_path).astype(np.float32)
        hands_std = np.load(settings.hands_std_path).astype(np.float32)
    except Exception as exc:
        raise ModelLoadError(f"Failed to load normalization arrays: {exc}") from exc

    if hands_mean.shape != (3,) or hands_std.shape != (3,):
        raise ModelLoadError(
            f"Invalid normalization array shapes: mean={hands_mean.shape}, std={hands_std.shape}; expected (3,)."
        )
    if not np.isfinite(hands_mean).all() or not np.isfinite(hands_std).all():
        raise ModelLoadError("Normalization arrays contain NaN or Inf values.")
    if np.any(hands_std <= 1e-6):
        raise ModelLoadError("hands_std contains near-zero values that would cause division instability.")

    # Load idx_to_class mapping
    try:
        idx_to_class: Dict[str, str] = json.loads(settings.idx_to_class_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ModelLoadError(f"Failed to read idx_to_class.json: {exc}") from exc

    # Load PyTorch checkpoint onto compute device
    device = select_torch_device()
    try:
        checkpoint = torch.load(settings.checkpoint_path, map_location=device, weights_only=False)
    except Exception as exc:
        raise ModelLoadError(f"Failed to load PyTorch checkpoint at {settings.checkpoint_path}: {exc}") from exc

    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ModelLoadError("Checkpoint does not contain 'model_state_dict'.")
    if "top_classes" not in checkpoint:
        raise ModelLoadError("Checkpoint does not contain 'top_classes' ordering.")

    top_classes_raw = checkpoint["top_classes"]
    top_classes = [int(x) for x in list(top_classes_raw)]
    if len(top_classes) != settings.num_classes:
        raise ModelLoadError(
            f"Expected {settings.num_classes} classes in checkpoint 'top_classes', got {len(top_classes)}."
        )

    top50_glosses: List[str] = []
    missing_gloss_ids: List[int] = []
    for orig_idx in top_classes:
        gloss = idx_to_class.get(str(orig_idx))
        if gloss is None:
            missing_gloss_ids.append(orig_idx)
        else:
            top50_glosses.append(str(gloss))

    if missing_gloss_ids:
        raise ModelLoadError(
            f"idx_to_class.json is missing mappings for original class IDs: {missing_gloss_ids[:10]}"
        )

    raw_mapping = checkpoint.get("class_mapping", {})
    class_mapping = {int(k): int(v) for k, v in raw_mapping.items()} if isinstance(raw_mapping, dict) else {}

    model = HandsCNN50(num_classes=settings.num_classes).to(device)
    try:
        model.load_state_dict(checkpoint["model_state_dict"])
    except Exception as exc:
        raise ModelLoadError(f"Checkpoint weights do not match HandsCNN50 architecture: {exc}") from exc

    model.eval()

    # Warmup inference pass to ensure MPS/CPU kernels compile before live frames arrive
    with torch.inference_mode():
        dummy = torch.zeros((1, settings.sequence_length, settings.input_features), dtype=torch.float32, device=device)
        out = model(dummy)
        if tuple(out.shape) != (1, settings.num_classes):
            raise ModelLoadError(f"Unexpected warmup output shape {tuple(out.shape)}, expected (1, {settings.num_classes}).")

    parameter_count = sum(p.numel() for p in model.parameters())
    epoch = checkpoint.get("epoch")
    val_macro_f1 = checkpoint.get("val_macro_f1")

    logger.info(
        "Loaded HandsCNN50 on %s (epoch=%s, val_macro_f1=%s, params=%d, classes=%d)",
        device,
        epoch,
        f"{val_macro_f1:.4f}" if isinstance(val_macro_f1, (int, float)) else "N/A",
        parameter_count,
        len(top50_glosses),
    )

    return LoadedModelBundle(
        model=model,
        device=device,
        top50_glosses=top50_glosses,
        top_classes=top_classes,
        class_mapping=class_mapping,
        checkpoint_epoch=int(epoch) if epoch is not None else None,
        val_macro_f1=float(val_macro_f1) if val_macro_f1 is not None else None,
        parameter_count=parameter_count,
        checkpoint_path=settings.checkpoint_path,
        hands_mean=hands_mean,
        hands_std=hands_std,
    )


def _extract_notebook_metrics(notebook_path: Path) -> Dict[str, Any]:
    """Parse authentic recorded Top-50 training & test evaluation outputs from 06_modeldevelopment.ipynb."""
    if not notebook_path.is_file():
        return {"available": False, "source": None, "test_metrics": None, "training_history": []}

    try:
        nb = json.loads(notebook_path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Could not read notebook %s for evaluation metrics: %s", notebook_path, exc)
        return {"available": False, "source": None, "test_metrics": None, "training_history": []}

    training_history: List[Dict[str, Any]] = []
    test_metrics: Optional[Dict[str, Any]] = None
    split_summary: Optional[Dict[str, Any]] = None

    epoch_pattern = re.compile(
        r"Epoch\s+(\d+)/(\d+)\s+\|\s+Train Loss:\s+([\d.]+)\s+\|\s+Train Acc:\s+([\d.]+)\s+\|\s+"
        r"Val Loss:\s+([\d.]+)\s+\|\s+Val Acc:\s+([\d.]+)\s+\|\s+Val Macro-F1:\s+([\d.]+)"
    )

    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        outputs_text = "\n".join(
            "".join(out.get("text", []))
            for out in cell.get("outputs", [])
            if out.get("output_type") == "stream"
        )
        if not outputs_text:
            continue

        if "STRATIFIED TOP-50 SPLIT" in outputs_text:
            split_data: Dict[str, int] = {}
            for line in outputs_text.splitlines():
                m = re.match(r"^(Train|Validation|Test):\s+(\d+)\s+videos", line.strip())
                if m:
                    split_data[m.group(1).lower()] = int(m.group(2))
            if split_data:
                split_summary = split_data

        if "CHECKPOINT_50 = MODEL_DIR" in source and "Epoch 01/" in outputs_text:
            parsed_epochs: List[Dict[str, Any]] = []
            for line in outputs_text.splitlines():
                m = epoch_pattern.search(line)
                if m:
                    parsed_epochs.append(
                        {
                            "epoch": int(m.group(1)),
                            "train_loss": float(m.group(3)),
                            "train_accuracy": float(m.group(4)),
                            "val_loss": float(m.group(5)),
                            "val_accuracy": float(m.group(6)),
                            "val_macro_f1": float(m.group(7)),
                        }
                    )
            if parsed_epochs:
                training_history = parsed_epochs

        if "TOP-50 CNN TEST RESULTS" in outputs_text:
            metrics: Dict[str, Any] = {}
            patterns = {
                "best_epoch": r"Best epoch:\s+(\d+)",
                "test_accuracy": r"Test accuracy:\s+([\d.]+)",
                "macro_precision": r"Macro precision:\s+([\d.]+)",
                "macro_recall": r"Macro recall:\s+([\d.]+)",
                "macro_f1": r"Macro F1:\s+([\d.]+)",
                "weighted_f1": r"Weighted F1:\s+([\d.]+)",
            }
            for key, pat in patterns.items():
                m = re.search(pat, outputs_text)
                if m:
                    metrics[key] = int(m.group(1)) if key == "best_epoch" else float(m.group(1))
            if metrics:
                test_metrics = metrics

    return {
        "available": bool(test_metrics or training_history),
        "source": notebook_path.name if (test_metrics or training_history) else None,
        "test_metrics": test_metrics,
        "training_history": training_history,
        "top50_split": split_summary,
    }


def load_project_metadata(settings: Settings, bundle: Optional[LoadedModelBundle]) -> Dict[str, Any]:
    """Assemble verified metadata about the model, preprocessing, dataset, and recorded metrics."""
    dataset_config = _load_json_if_exists(settings.dataset_config_path)
    dataset_quality = _load_json_if_exists(settings.dataset_quality_report_path)
    preprocessing_config = _load_json_if_exists(settings.preprocessing_config_path)
    training_config = _load_json_if_exists(settings.training_config_path)
    notebook_eval = _extract_notebook_metrics(settings.model_notebook_path)

    best_epoch_metrics = None
    test_metrics = notebook_eval.get("test_metrics")
    training_history = notebook_eval.get("training_history", [])
    source_notebook = notebook_eval.get("source")

    # Ensure recorded notebook evaluation logs match the currently loaded checkpoint epoch
    if bundle and bundle.checkpoint_epoch is not None and test_metrics:
        nb_epoch = test_metrics.get("best_epoch")
        if nb_epoch is not None and int(nb_epoch) != int(bundle.checkpoint_epoch):
            test_metrics = None
            training_history = []
            source_notebook = None

    if bundle and bundle.checkpoint_epoch and training_history:
        for entry in training_history:
            if entry["epoch"] == bundle.checkpoint_epoch:
                best_epoch_metrics = entry
                break

    return {
        "model_architecture": {
            "name": "HandsCNN50 (Temporal 1D-CNN)",
            "framework": "PyTorch",
            "torch_version": torch.__version__,
            "device": str(bundle.device) if bundle else "unavailable",
            "parameter_count": bundle.parameter_count if bundle else None,
            "checkpoint_file": settings.checkpoint_path.name,
            "checkpoint_epoch": bundle.checkpoint_epoch if bundle else None,
            "checkpoint_val_macro_f1": bundle.val_macro_f1 if bundle else None,
            "sequence_length": settings.sequence_length,
            "features_per_frame": settings.input_features,
            "input_shape": [settings.sequence_length, settings.input_features],
            "num_classes": settings.num_classes,
            "layers": [
                {"stage": "Input Tensor", "shape": "(Batch, 16, 128) -> transpose -> (Batch, 128, 16)"},
                {"stage": "Conv1D Block 1", "spec": "Conv1d(128→128, k=3, p=1) + BatchNorm1d + ReLU + Dropout(0.25)"},
                {"stage": "Conv1D Block 2", "spec": "Conv1d(128→256, k=3, p=1) + BatchNorm1d + ReLU + Dropout(0.25)"},
                {"stage": "Conv1D Block 3", "spec": "Conv1d(256→256, k=3, p=1) + BatchNorm1d + ReLU"},
                {"stage": "Temporal Pooling", "spec": "AdaptiveAvgPool1d(1) + Flatten() → (Batch, 256)"},
                {"stage": "Classifier Head", "spec": "Linear(256→128) + ReLU + Dropout(0.40) + Linear(128→50)"},
            ],
        },
        "preprocessing": {
            "hand_landmarker_model": settings.mediapipe_model_path.name,
            "num_hands": settings.num_hands,
            "landmarks_per_hand": settings.num_landmarks,
            "coordinates_per_landmark": settings.coords_per_landmark,
            "presence_indicators": 2,
            "feature_formula": "2 × 21 × 3 + 2 = 128",
            "spatial_sorting": "Left-to-right by wrist x-coordinate (landmark 0)",
            "coordinate_normalization": "Wrist-relative translation (hand - hand[0]) and palm scale (||hand[9]||, min=0.01)",
            "standardization": "Training-only Z-score ((hand - hands_mean) / hands_std) from hands_mean.npy & hands_std.npy",
            "missing_hand_handling": "Zero-filled coordinates with presence indicator set to 0.0",
            "hands_mean": bundle.hands_mean.tolist() if bundle else None,
            "hands_std": bundle.hands_std.tolist() if bundle else None,
            "config": preprocessing_config,
        },
        "dataset": {
            "name": "WLASL (Word-Level American Sign Language)",
            "subset": "Top-50 most frequent glosses from WLASL300",
            "dataset_config": dataset_config,
            "quality_report": dataset_quality,
            "training_config_summary": {
                k: v for k, v in (training_config or {}).items() if k != "class_weights"
            } if training_config else None,
            "top50_split": notebook_eval.get("top50_split"),
        },
        "evaluation": {
            "checkpoint_val_macro_f1": bundle.val_macro_f1 if bundle else None,
            "best_epoch_metrics": best_epoch_metrics,
            "test_metrics": test_metrics,
            "training_history": training_history,
            "source_notebook": source_notebook,
        },
        "vocabulary": bundle.top50_glosses if bundle else [],
    }
