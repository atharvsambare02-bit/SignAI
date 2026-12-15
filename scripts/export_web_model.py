"""Export trained HandsCNN50 weights (with BatchNorm folded for eval), normalization stats,
and metadata into frontend/public/models/ for 100% standalone browser inference on Vercel."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import settings  # noqa: E402
from backend.model_loader import load_model_bundle, load_project_metadata  # noqa: E402


def fold_conv_bn(conv: torch.nn.Conv1d, bn: torch.nn.BatchNorm1d) -> tuple[np.ndarray, np.ndarray]:
    """Fold eval-mode BatchNorm1d parameters into preceding Conv1d weights and biases."""
    w = conv.weight.detach().cpu().numpy().astype(np.float32)  # (out, in, k)
    b = (
        conv.bias.detach().cpu().numpy().astype(np.float32)
        if conv.bias is not None
        else np.zeros(w.shape[0], dtype=np.float32)
    )
    gamma = bn.weight.detach().cpu().numpy().astype(np.float32)
    beta = bn.bias.detach().cpu().numpy().astype(np.float32)
    mean = bn.running_mean.detach().cpu().numpy().astype(np.float32)
    var = bn.running_var.detach().cpu().numpy().astype(np.float32)
    eps = float(bn.eps)

    scale = gamma / np.sqrt(var + eps)
    w_folded = w * scale[:, None, None]
    b_folded = (b - mean) * scale + beta
    return w_folded.astype(np.float32), b_folded.astype(np.float32)


def export_web_assets() -> None:
    out_dir = PROJECT_ROOT / "frontend" / "public" / "models"
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_model_bundle(settings)
    bundle.model.eval()
    bundle.model.to("cpu")

    # Fold Conv1d + BatchNorm1d blocks
    c1_w, c1_b = fold_conv_bn(bundle.model.features[0], bundle.model.features[1])
    c2_w, c2_b = fold_conv_bn(bundle.model.features[4], bundle.model.features[5])
    c3_w, c3_b = fold_conv_bn(bundle.model.features[8], bundle.model.features[9])

    fc1_w = bundle.model.classifier[2].weight.detach().cpu().numpy().astype(np.float32)
    fc1_b = bundle.model.classifier[2].bias.detach().cpu().numpy().astype(np.float32)
    fc2_w = bundle.model.classifier[5].weight.detach().cpu().numpy().astype(np.float32)
    fc2_b = bundle.model.classifier[5].bias.detach().cpu().numpy().astype(np.float32)

    tensors = [
        ("conv1_w", c1_w),
        ("conv1_b", c1_b),
        ("conv2_w", c2_w),
        ("conv2_b", c2_b),
        ("conv3_w", c3_w),
        ("conv3_b", c3_b),
        ("fc1_w", fc1_w),
        ("fc1_b", fc1_b),
        ("fc2_w", fc2_w),
        ("fc2_b", fc2_b),
    ]

    # Pack contiguous float32 binary file + manifest offsets
    manifest_tensors = {}
    offset_floats = 0
    chunks = []
    for name, arr in tensors:
        flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
        manifest_tensors[name] = {
            "shape": list(arr.shape),
            "offset": offset_floats,
            "length": int(flat.size),
        }
        offset_floats += int(flat.size)
        chunks.append(flat)

    packed = np.concatenate(chunks)
    weights_bin_path = out_dir / "hands_cnn_top50_weights.bin"
    packed.tofile(weights_bin_path)

    # Verify numerical parity between PyTorch model and folded numpy weights
    rng = np.random.default_rng(42)
    sample_x = rng.standard_normal((4, 16, 128), dtype=np.float32)
    with torch.inference_mode():
        pt_logits = bundle.model(torch.from_numpy(sample_x)).numpy()

    def conv1d_valid_pad1(x_in: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
        # x_in: (C_in, T), w: (C_out, C_in, 3)
        c_in, t_len = x_in.shape
        c_out = w.shape[0]
        padded = np.pad(x_in, ((0, 0), (1, 1)), mode="constant")
        out = np.zeros((c_out, t_len), dtype=np.float32)
        for t in range(t_len):
            patch = padded[:, t : t + 3]  # (C_in, 3)
            out[:, t] = np.tensordot(w, patch, axes=([1, 2], [0, 1])) + b
        return np.maximum(out, 0.0)

    max_diff = 0.0
    for i in range(sample_x.shape[0]):
        h = sample_x[i].T  # (128, 16)
        h = conv1d_valid_pad1(h, c1_w, c1_b)
        h = conv1d_valid_pad1(h, c2_w, c2_b)
        h = conv1d_valid_pad1(h, c3_w, c3_b)
        pooled = h.mean(axis=1)
        fc1 = np.maximum(fc1_w @ pooled + fc1_b, 0.0)
        logits = fc2_w @ fc1 + fc2_b
        max_diff = max(max_diff, float(np.max(np.abs(logits - pt_logits[i]))))

    assert max_diff < 1e-4, f"Folded weights diverged from PyTorch: {max_diff}"

    # Export full UI metadata & vocabulary JSON so ModelInfo / Analytics / Home work offline on Vercel
    project_meta = load_project_metadata(settings, bundle)
    web_bundle_meta = {
        "format": "signai-web-v1",
        "weights_file": "/models/hands_cnn_top50_weights.bin",
        "mediapipe_task": "/models/hand_landmarker.task",
        "total_floats": offset_floats,
        "tensors": manifest_tensors,
        "hands_mean": bundle.hands_mean.tolist(),
        "hands_std": bundle.hands_std.tolist(),
        "top50_glosses": bundle.top50_glosses,
        "top_classes": bundle.top_classes,
        "defaults": {
            "confidence_threshold": 0.5,
            "smoothing_window": 3,
            "sequence_length": settings.sequence_length,
            "input_features": settings.input_features,
        },
        "vocabulary": [
            {
                "output_index": idx,
                "original_wlasl_index": bundle.top_classes[idx],
                "gloss": gloss,
            }
            for idx, gloss in enumerate(bundle.top50_glosses)
        ],
        "project_metadata": project_meta,
    }
    (out_dir / "signai_web_bundle.json").write_text(
        json.dumps(web_bundle_meta, indent=2), encoding="utf-8"
    )

    # Copy MediaPipe hand_landmarker.task into frontend/public/models/
    target_task = out_dir / "hand_landmarker.task"
    shutil.copy2(settings.mediapipe_model_path, target_task)

    print(f"Exported weights: {weights_bin_path} ({weights_bin_path.stat().st_size / 1024:.1f} KB)")
    print(f"Copied MediaPipe task: {target_task} ({target_task.stat().st_size / (1024*1024):.2f} MB)")
    print(f"Max numerical diff vs PyTorch: {max_diff:.2e}")


if __name__ == "__main__":
    export_web_assets()
