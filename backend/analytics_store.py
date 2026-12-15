"""Persistent inference event storage and real-time analytics aggregation."""

from __future__ import annotations

import json
import threading
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List


class AnalyticsStore:
    """Thread-safe JSON-backed store for genuine model inference predictions."""

    def __init__(self, file_path: Path, max_events: int = 2000) -> None:
        self._file_path = file_path
        self._max_events = max_events
        self._lock = threading.Lock()
        self._file_path.parent.mkdir(parents=True, exist_ok=True)
        self._events: List[Dict[str, Any]] = self._load()

    def _load(self) -> List[Dict[str, Any]]:
        if not self._file_path.is_file():
            return []
        try:
            raw = json.loads(self._file_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                return raw[-self._max_events :]
        except Exception:
            pass
        return []

    def _save(self) -> None:
        tmp_path = self._file_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(self._events, indent=2), encoding="utf-8")
        tmp_path.replace(self._file_path)

    def record_prediction(
        self,
        gloss: str,
        confidence: float,
        source: str,
        hands_detected: int,
        latency_ms: float | None = None,
        metadata: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        """Record a single verified model prediction event."""
        event = {
            "id": uuid.uuid4().hex[:12],
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "gloss": str(gloss),
            "confidence": round(float(confidence), 4),
            "source": source,  # "live_webcam", "local_camera", or "video_upload"
            "hands_detected": int(hands_detected),
            "latency_ms": round(float(latency_ms), 2) if latency_ms is not None else None,
            "metadata": metadata or {},
        }
        with self._lock:
            self._events.append(event)
            if len(self._events) > self._max_events:
                self._events = self._events[-self._max_events :]
            self._save()
        return event

    def clear(self) -> None:
        """Clear all recorded inference history."""
        with self._lock:
            self._events = []
            self._save()

    def get_summary(self) -> Dict[str, Any]:
        """Compute aggregate statistics from actual recorded predictions."""
        with self._lock:
            events = list(self._events)

        total = len(events)
        if total == 0:
            return {
                "total_predictions": 0,
                "average_confidence": None,
                "average_latency_ms": None,
                "unique_signs_recognized": 0,
                "by_source": {"live_webcam": 0, "local_camera": 0, "video_upload": 0},
                "top_signs": [],
                "confidence_distribution": [
                    {"range": "50-60%", "count": 0},
                    {"range": "60-70%", "count": 0},
                    {"range": "70-80%", "count": 0},
                    {"range": "80-90%", "count": 0},
                    {"range": "90-100%", "count": 0},
                ],
                "activity_over_time": [],
                "recent_predictions": [],
            }

        gloss_counts = Counter(ev["gloss"] for ev in events)
        source_counts = Counter(ev.get("source", "unknown") for ev in events)
        confidences = [float(ev["confidence"]) for ev in events]
        latencies = [float(ev["latency_ms"]) for ev in events if ev.get("latency_ms") is not None]

        # Confidence distribution histogram bins
        bins = [
            ("<50%", 0.0, 0.50),
            ("50-60%", 0.50, 0.60),
            ("60-70%", 0.60, 0.70),
            ("70-80%", 0.70, 0.80),
            ("80-90%", 0.80, 0.90),
            ("90-100%", 0.90, 1.01),
        ]
        confidence_dist = [
            {
                "range": label,
                "count": sum(1 for c in confidences if low <= c < high),
            }
            for label, low, high in bins
        ]

        # Activity over time grouped by minute bucket (ISO HH:MM UTC) or date+hour
        bucket_counts: Dict[str, Dict[str, Any]] = defaultdict(
            lambda: {"bucket": "", "predictions": 0, "confidence_sum": 0.0}
        )
        for ev in events:
            ts = ev["timestamp"][:16]  # YYYY-MM-DDTHH:MM
            bucket_counts[ts]["bucket"] = ts
            bucket_counts[ts]["predictions"] += 1
            bucket_counts[ts]["confidence_sum"] += float(ev["confidence"])

        activity_over_time = [
            {
                "timestamp": item["bucket"],
                "label": item["bucket"][11:16] + " UTC",
                "predictions": item["predictions"],
                "avg_confidence": round(item["confidence_sum"] / item["predictions"], 4),
            }
            for item in sorted(bucket_counts.values(), key=lambda x: x["bucket"])[-30:]
        ]

        top_signs = [
            {
                "gloss": gloss,
                "count": count,
                "avg_confidence": round(
                    sum(float(ev["confidence"]) for ev in events if ev["gloss"] == gloss) / count,
                    4,
                ),
            }
            for gloss, count in gloss_counts.most_common(12)
        ]

        return {
            "total_predictions": total,
            "average_confidence": round(sum(confidences) / total, 4),
            "average_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else None,
            "unique_signs_recognized": len(gloss_counts),
            "by_source": {
                "live_webcam": source_counts.get("live_webcam", 0),
                "local_camera": source_counts.get("local_camera", 0),
                "video_upload": source_counts.get("video_upload", 0),
            },
            "top_signs": top_signs,
            "confidence_distribution": confidence_dist,
            "activity_over_time": activity_over_time,
            "recent_predictions": list(reversed(events[-50:])),
        }
