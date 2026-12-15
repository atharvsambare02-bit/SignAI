import type { AnalyticsResponse } from "@/types/signai";

const STORAGE_KEY = "signai_browser_analytics_v1";
const MAX_EVENTS = 1000;

export interface StoredEvent {
  id: string;
  timestamp: string;
  gloss: string;
  confidence: number;
  source: string;
  hands_detected: number;
  latency_ms: number | null;
}

function loadEvents(): StoredEvent[] {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed.slice(-MAX_EVENTS) : [];
  } catch {
    return [];
  }
}

function saveEvents(events: StoredEvent[]): void {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(events.slice(-MAX_EVENTS)));
  } catch {
    // ignore storage quota errors
  }
}

export function recordBrowserPrediction(input: {
  gloss: string;
  confidence: number;
  source: string;
  hands_detected: number;
  latency_ms: number | null;
}): StoredEvent {
  const events = loadEvents();
  const item: StoredEvent = {
    id: Math.random().toString(36).slice(2, 12),
    timestamp: new Date().toISOString(),
    gloss: input.gloss,
    confidence: Number(input.confidence.toFixed(4)),
    source: input.source,
    hands_detected: input.hands_detected,
    latency_ms: input.latency_ms !== null ? Number(input.latency_ms.toFixed(2)) : null,
  };
  events.push(item);
  saveEvents(events);
  return item;
}

export function clearBrowserAnalytics(): void {
  try {
    window.localStorage.removeItem(STORAGE_KEY);
  } catch {
    // ignore
  }
}

export function getBrowserAnalyticsSummary(): AnalyticsResponse["runtime_analytics"] {
  const events = loadEvents();
  const total = events.length;

  if (total === 0) {
    return {
      total_predictions: 0,
      average_confidence: null,
      average_latency_ms: null,
      unique_signs_recognized: 0,
      by_source: { live_webcam: 0, local_camera: 0, video_upload: 0 },
      top_signs: [],
      confidence_distribution: [
        { range: "50-60%", count: 0 },
        { range: "60-70%", count: 0 },
        { range: "70-80%", count: 0 },
        { range: "80-90%", count: 0 },
        { range: "90-100%", count: 0 },
      ],
      activity_over_time: [],
      recent_predictions: [],
    };
  }

  const glossMap = new Map<string, { count: number; confSum: number }>();
  const sourceCounts = new Map<string, number>();
  let confSum = 0;
  let latSum = 0;
  let latCount = 0;

  for (const ev of events) {
    confSum += ev.confidence;
    if (ev.latency_ms !== null) {
      latSum += ev.latency_ms;
      latCount += 1;
    }
    sourceCounts.set(ev.source, (sourceCounts.get(ev.source) ?? 0) + 1);
    const prev = glossMap.get(ev.gloss) ?? { count: 0, confSum: 0 };
    prev.count += 1;
    prev.confSum += ev.confidence;
    glossMap.set(ev.gloss, prev);
  }

  const bins: Array<[string, number, number]> = [
    ["<50%", 0.0, 0.5],
    ["50-60%", 0.5, 0.6],
    ["60-70%", 0.6, 0.7],
    ["70-80%", 0.7, 0.8],
    ["80-90%", 0.8, 0.9],
    ["90-100%", 0.9, 1.01],
  ];

  const confidence_distribution = bins.map(([range, low, high]) => ({
    range,
    count: events.filter((e) => e.confidence >= low && e.confidence < high).length,
  }));

  const bucketMap = new Map<string, { bucket: string; count: number; confSum: number }>();
  for (const ev of events) {
    const bucket = ev.timestamp.slice(0, 16);
    const prev = bucketMap.get(bucket) ?? { bucket, count: 0, confSum: 0 };
    prev.count += 1;
    prev.confSum += ev.confidence;
    bucketMap.set(bucket, prev);
  }

  const activity_over_time = Array.from(bucketMap.values())
    .sort((a, b) => a.bucket.localeCompare(b.bucket))
    .slice(-30)
    .map((b) => ({
      timestamp: b.bucket,
      label: `${b.bucket.slice(11, 16)} UTC`,
      predictions: b.count,
      avg_confidence: Number((b.confSum / b.count).toFixed(4)),
    }));

  const top_signs = Array.from(glossMap.entries())
    .sort((a, b) => b[1].count - a[1].count)
    .slice(0, 12)
    .map(([gloss, info]) => ({
      gloss,
      count: info.count,
      avg_confidence: Number((info.confSum / info.count).toFixed(4)),
    }));

  return {
    total_predictions: total,
    average_confidence: Number((confSum / total).toFixed(4)),
    average_latency_ms: latCount > 0 ? Number((latSum / latCount).toFixed(2)) : null,
    unique_signs_recognized: glossMap.size,
    by_source: {
      live_webcam: sourceCounts.get("live_webcam") ?? 0,
      local_camera: sourceCounts.get("local_camera") ?? 0,
      video_upload: sourceCounts.get("video_upload") ?? 0,
    },
    top_signs,
    confidence_distribution,
    activity_over_time,
    recent_predictions: [...events].slice(-50).reverse(),
  };
}
