import type {
  AnalyticsResponse,
  HealthResponse,
  ModelInfoResponse,
  VideoPredictionResponse,
  VocabularyClass,
} from "@/types/signai";

const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined)?.replace(/\/$/, "") ?? "";

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, init);
  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      const body = await response.json();
      if (typeof body?.detail === "string") {
        detail = body.detail;
      }
    } catch {
      // ignore non-JSON body
    }
    throw new Error(detail);
  }
  return response.json() as Promise<T>;
}

export function getWebSocketUrl(path: string): string {
  if (API_BASE) {
    const wsBase = API_BASE.replace(/^http/, "ws");
    return `${wsBase}${path}`;
  }
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${protocol}//${window.location.host}${path}`;
}

export const api = {
  getHealth: () => requestJson<HealthResponse>("/api/health"),
  getModelInfo: () => requestJson<ModelInfoResponse>("/api/model/info"),
  getVocabulary: () => requestJson<{ count: number; classes: VocabularyClass[] }>("/api/model/vocabulary"),
  getAnalytics: () => requestJson<AnalyticsResponse>("/api/analytics"),
  clearAnalytics: () => requestJson<{ cleared: boolean }>("/api/analytics", { method: "DELETE" }),
  checkLocalCamera: () =>
    requestJson<{ available: boolean; width?: number; height?: number; message?: string }>("/api/camera/check"),
  predictVideo: (file: File, confidenceThreshold: number, includeSlidingWindows = true) => {
    const formData = new FormData();
    formData.append("file", file);
    formData.append("confidence_threshold", String(confidenceThreshold));
    formData.append("include_sliding_windows", String(includeSlidingWindows));
    return requestJson<VideoPredictionResponse>("/api/predict/video", {
      method: "POST",
      body: formData,
    });
  },
};
