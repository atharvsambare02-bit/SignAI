/**
 * Standalone client-side SignAI inference engine for Vercel & browser-only deployments.
 * Runs MediaPipe HandLandmarker (WASM) + exact 128-feature preprocessing + PyTorch-exported
 * HandsCNN50 weights directly inside the user's browser with zero backend required.
 */

import { FilesetResolver, HandLandmarker } from "@mediapipe/tasks-vision";
import { recordBrowserPrediction } from "@/lib/localAnalytics";
import type {
  HandLandmark,
  HistoryItem,
  LivePredictionPayload,
  LiveStreamMessage,
  ModelInfoResponse,
  PredictionCandidate,
  VideoPredictionResponse,
  VocabularyClass,
} from "@/types/signai";

const SEQUENCE_LENGTH = 16;
const INPUT_FEATURES = 128;
const NUM_HANDS = 2;
const NUM_LANDMARKS = 21;
const MIN_SCALE = 0.01;
const MAX_IMAGE_DIMENSION = 512;
const NO_HAND_RESET_FRAMES = 5;
const DUPLICATE_COOLDOWN_MS = 2500;

interface TensorMeta {
  shape: number[];
  offset: number;
  length: number;
}

export interface WebBundleMeta {
  format: string;
  weights_file: string;
  mediapipe_task: string;
  total_floats: number;
  tensors: Record<string, TensorMeta>;
  hands_mean: number[];
  hands_std: number[];
  top50_glosses: string[];
  top_classes: number[];
  defaults: {
    confidence_threshold: number;
    smoothing_window: number;
    sequence_length: number;
    input_features: number;
  };
  vocabulary: VocabularyClass[];
  project_metadata: Omit<ModelInfoResponse, "model_ready" | "error" | "defaults">;
}

interface UnpackedWeights {
  conv1W: Float32Array;
  conv1B: Float32Array;
  conv2W: Float32Array;
  conv2B: Float32Array;
  conv3W: Float32Array;
  conv3B: Float32Array;
  fc1W: Float32Array;
  fc1B: Float32Array;
  fc2W: Float32Array;
  fc2B: Float32Array;
}

let cachedMetaPromise: Promise<WebBundleMeta> | null = null;
let cachedWeightsPromise: Promise<UnpackedWeights> | null = null;
let cachedVisionPromise: Promise<Awaited<ReturnType<typeof FilesetResolver.forVisionTasks>>> | null = null;

export function loadWebBundleMeta(): Promise<WebBundleMeta> {
  if (!cachedMetaPromise) {
    cachedMetaPromise = fetch("/models/signai_web_bundle.json").then((res) => {
      if (!res.ok) {
        throw new Error(`Failed to load model metadata (${res.status}).`);
      }
      return res.json() as Promise<WebBundleMeta>;
    });
  }
  return cachedMetaPromise;
}

async function loadWeights(): Promise<UnpackedWeights> {
  if (!cachedWeightsPromise) {
    cachedWeightsPromise = (async () => {
      const meta = await loadWebBundleMeta();
      const res = await fetch(meta.weights_file);
      if (!res.ok) {
        throw new Error(`Failed to load HandsCNN50 weights (${res.status}).`);
      }
      const buffer = await res.arrayBuffer();
      const flat = new Float32Array(buffer);
      const slice = (name: string) => {
        const info = meta.tensors[name];
        if (!info) throw new Error(`Missing tensor '${name}' in manifest.`);
        return flat.subarray(info.offset, info.offset + info.length);
      };
      return {
        conv1W: slice("conv1_w"),
        conv1B: slice("conv1_b"),
        conv2W: slice("conv2_w"),
        conv2B: slice("conv2_b"),
        conv3W: slice("conv3_w"),
        conv3B: slice("conv3_b"),
        fc1W: slice("fc1_w"),
        fc1B: slice("fc1_b"),
        fc2W: slice("fc2_w"),
        fc2B: slice("fc2_b"),
      };
    })();
  }
  return cachedWeightsPromise;
}

function getVisionFileset() {
  if (!cachedVisionPromise) {
    cachedVisionPromise = FilesetResolver.forVisionTasks("/mediapipe/wasm");
  }
  return cachedVisionPromise;
}

export async function createBrowserHandLandmarker(runningMode: "IMAGE" | "VIDEO"): Promise<HandLandmarker> {
  const [meta, vision] = await Promise.all([loadWebBundleMeta(), getVisionFileset()]);
  return HandLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath: meta.mediapipe_task,
      delegate: "GPU",
    },
    runningMode,
    numHands: NUM_HANDS,
    minHandDetectionConfidence: 0.35,
    minHandPresenceConfidence: 0.35,
    minTrackingConfidence: 0.35,
  }).catch(() =>
    HandLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: meta.mediapipe_task,
        delegate: "CPU",
      },
      runningMode,
      numHands: NUM_HANDS,
      minHandDetectionConfidence: 0.35,
      minHandPresenceConfidence: 0.35,
      minTrackingConfidence: 0.35,
    })
  );
}

/**
 * Exact 128-feature vector construction matching backend/preprocessing.py.
 */
export function extractBrowserFrameFeatures(
  handLandmarks: HandLandmark[][] | undefined,
  handsMean: number[],
  handsStd: number[]
): { features: Float32Array; handsDetected: number; serializedHands: HandLandmark[][] } {
  const out = new Float32Array(INPUT_FEATURES); // zero-initialized
  const sorted = [...(handLandmarks ?? [])].sort((a, b) => a[0].x - b[0].x);
  const serializedHands: HandLandmark[][] = [];

  for (let slot = 0; slot < Math.min(sorted.length, NUM_HANDS); slot += 1) {
    const hand = sorted[slot];
    if (!hand || hand.length < NUM_LANDMARKS) continue;

    const wx = hand[0].x;
    const wy = hand[0].y;
    const wz = hand[0].z;

    const dx9 = hand[9].x - wx;
    const dy9 = hand[9].y - wy;
    const dz9 = hand[9].z - wz;
    const norm = Math.sqrt(dx9 * dx9 + dy9 * dy9 + dz9 * dz9);
    const scale = norm < MIN_SCALE ? MIN_SCALE : norm;

    const baseOffset = slot * NUM_LANDMARKS * 3;
    const handPoints: HandLandmark[] = [];
    for (let j = 0; j < NUM_LANDMARKS; j += 1) {
      const lm = hand[j];
      const nx = ((lm.x - wx) / scale - handsMean[0]) / handsStd[0];
      const ny = ((lm.y - wy) / scale - handsMean[1]) / handsStd[1];
      const nz = ((lm.z - wz) / scale - handsMean[2]) / handsStd[2];
      out[baseOffset + j * 3] = nx;
      out[baseOffset + j * 3 + 1] = ny;
      out[baseOffset + j * 3 + 2] = nz;
      handPoints.push({ x: lm.x, y: lm.y, z: lm.z });
    }
    out[126 + slot] = 1.0;
    serializedHands.push(handPoints);
  }

  return {
    features: out,
    handsDetected: sorted.length,
    serializedHands,
  };
}

/**
 * 1D Convolution with kernel_size=3, padding=1, followed by ReLU.
 * Input layout: (C_in, T) flattened row-major.
 */
function conv1dK3P1ReLU(
  input: Float32Array,
  cIn: number,
  tLen: number,
  weights: Float32Array,
  bias: Float32Array,
  cOut: number
): Float32Array {
  const out = new Float32Array(cOut * tLen);
  for (let oc = 0; oc < cOut; oc += 1) {
    const wBase = oc * cIn * 3;
    const bVal = bias[oc];
    const outRow = oc * tLen;
    for (let t = 0; t < tLen; t += 1) {
      let sum = bVal;
      for (let ic = 0; ic < cIn; ic += 1) {
        const inRow = ic * tLen;
        const kBase = wBase + ic * 3;
        if (t > 0) sum += weights[kBase] * input[inRow + t - 1];
        sum += weights[kBase + 1] * input[inRow + t];
        if (t + 1 < tLen) sum += weights[kBase + 2] * input[inRow + t + 1];
      }
      out[outRow + t] = sum > 0 ? sum : 0;
    }
  }
  return out;
}

/**
 * Exact HandsCNN50 forward pass returning full softmax probability vector (length 50).
 */
export function runHandsCNN50Probabilities(
  sequence: Float32Array[],
  weights: UnpackedWeights
): { probs: Float32Array; latencyMs: number } {
  const t0 = performance.now();
  const T = SEQUENCE_LENGTH;

  // Transpose (16, 128) -> (128, 16) channels-first
  const x = new Float32Array(INPUT_FEATURES * T);
  for (let t = 0; t < T; t += 1) {
    const frame = sequence[t];
    for (let c = 0; c < INPUT_FEATURES; c += 1) {
      x[c * T + t] = frame[c];
    }
  }

  // Conv1d blocks
  const h1 = conv1dK3P1ReLU(x, 128, T, weights.conv1W, weights.conv1B, 128);
  const h2 = conv1dK3P1ReLU(h1, 128, T, weights.conv2W, weights.conv2B, 256);
  const h3 = conv1dK3P1ReLU(h2, 256, T, weights.conv3W, weights.conv3B, 256);

  // AdaptiveAvgPool1d(1)
  const pooled = new Float32Array(256);
  for (let c = 0; c < 256; c += 1) {
    let acc = 0;
    const row = c * T;
    for (let t = 0; t < T; t += 1) {
      acc += h3[row + t];
    }
    pooled[c] = acc / T;
  }

  // Linear(256 -> 128) + ReLU
  const fc1 = new Float32Array(128);
  for (let o = 0; o < 128; o += 1) {
    let acc = weights.fc1B[o];
    const row = o * 256;
    for (let i = 0; i < 256; i += 1) {
      acc += weights.fc1W[row + i] * pooled[i];
    }
    fc1[o] = acc > 0 ? acc : 0;
  }

  // Linear(128 -> 50)
  const logits = new Float32Array(50);
  let maxLogit = -Infinity;
  for (let o = 0; o < 50; o += 1) {
    let acc = weights.fc2B[o];
    const row = o * 128;
    for (let i = 0; i < 128; i += 1) {
      acc += weights.fc2W[row + i] * fc1[i];
    }
    logits[o] = acc;
    if (acc > maxLogit) maxLogit = acc;
  }

  // Stable Softmax
  const probs = new Float32Array(50);
  let expSum = 0;
  for (let i = 0; i < 50; i += 1) {
    const e = Math.exp(logits[i] - maxLogit);
    probs[i] = e;
    expSum += e;
  }
  for (let i = 0; i < 50; i += 1) {
    probs[i] /= expSum;
  }

  return { probs, latencyMs: performance.now() - t0 };
}

function buildCandidates(probs: Float32Array, glosses: string[], topK = 5): PredictionCandidate[] {
  const indexed = Array.from(probs, (p, idx) => ({ idx, p }));
  indexed.sort((a, b) => b.p - a.p);
  return indexed.slice(0, topK).map((item) => ({
    gloss: glosses[item.idx] ?? `class_${item.idx}`,
    class_index: item.idx,
    confidence: Number(item.p.toFixed(4)),
  }));
}

export class BrowserLiveSession {
  private landmarker: HandLandmarker;
  private meta: WebBundleMeta;
  private weights: UnpackedWeights;
  private sequenceBuffer: Array<{ tsMs: number; feat: Float32Array }> = [];
  private probHistory: Float32Array[] = [];
  private history: HistoryItem[] = [];
  private noHandStreak = 0;
  private lastCommittedGloss: string | null = null;
  private lastCommittedTimeMs = 0;
  private lastVideoTimestampMs = 0;

  public confidenceThreshold = 0.5;
  public smoothingWindow = 3;
  public windowSeconds = 2.5;

  private constructor(landmarker: HandLandmarker, meta: WebBundleMeta, weights: UnpackedWeights) {
    this.landmarker = landmarker;
    this.meta = meta;
    this.weights = weights;
  }

  static async create(): Promise<BrowserLiveSession> {
    const [landmarker, meta, weights] = await Promise.all([
      createBrowserHandLandmarker("VIDEO"),
      loadWebBundleMeta(),
      loadWeights(),
    ]);
    return new BrowserLiveSession(landmarker, meta, weights);
  }

  updateConfig(cfg: {
    confidenceThreshold?: number;
    smoothingWindow?: number;
    windowSeconds?: number;
  }): void {
    if (cfg.confidenceThreshold !== undefined) {
      this.confidenceThreshold = Math.max(0.05, Math.min(0.99, cfg.confidenceThreshold));
    }
    if (cfg.smoothingWindow !== undefined) {
      this.smoothingWindow = Math.max(1, Math.min(15, Math.round(cfg.smoothingWindow)));
      if (this.probHistory.length > this.smoothingWindow) {
        this.probHistory = this.probHistory.slice(-this.smoothingWindow);
      }
    }
    if (cfg.windowSeconds !== undefined) {
      this.windowSeconds = Math.max(0, Math.min(10, cfg.windowSeconds));
    }
  }

  resetBuffer(): void {
    this.sequenceBuffer = [];
    this.probHistory = [];
    this.noHandStreak = 0;
  }

  clearHistory(): void {
    this.history = [];
    this.lastCommittedGloss = null;
    this.lastCommittedTimeMs = 0;
  }

  close(): void {
    try {
      this.landmarker.close();
    } catch {
      // ignore
    }
  }

  processVideoFrame(video: HTMLVideoElement): LiveStreamMessage {
    const t0 = performance.now();
    const nowMs = performance.now();
    const tsMs = Math.max(this.lastVideoTimestampMs + 1, Math.round(nowMs));
    this.lastVideoTimestampMs = tsMs;

    const result = this.landmarker.detectForVideo(video, tsMs);
    const { features, handsDetected, serializedHands } = extractBrowserFrameFeatures(
      result.landmarks as HandLandmark[][] | undefined,
      this.meta.hands_mean,
      this.meta.hands_std
    );

    const handedness: string[] = [];
    if (result.handedness) {
      for (const cats of result.handedness) {
        if (cats && cats[0]) handedness.push(String(cats[0].categoryName));
      }
    }

    let status: LiveStreamMessage["status"] = "no_hands";
    let statusMessage = "No hands detected — place one or both hands clearly in view.";
    let predictionPayload: LivePredictionPayload | null = null;
    let committedEvent: HistoryItem | null = null;
    let windowDurationSec = 0;

    if (handsDetected === 0) {
      this.noHandStreak += 1;
      if (this.noHandStreak >= NO_HAND_RESET_FRAMES) {
        this.sequenceBuffer = [];
        this.probHistory = [];
        this.lastCommittedGloss = null;
        statusMessage = "No hands detected — place one or both hands clearly in view.";
      } else {
        statusMessage = "Hand temporarily lost — keep hand steady in frame.";
      }
    } else {
      this.noHandStreak = 0;
      this.sequenceBuffer.push({ tsMs: nowMs, feat: features });

      const windowMs = this.windowSeconds * 1000;
      let windowReady = false;

      if (this.windowSeconds > 0) {
        while (this.sequenceBuffer.length > 0 && nowMs - this.sequenceBuffer[0].tsMs > windowMs) {
          this.sequenceBuffer.shift();
        }
        if (this.sequenceBuffer.length > 1) {
          windowDurationSec = (nowMs - this.sequenceBuffer[0].tsMs) / 1000;
        }
        windowReady =
          this.sequenceBuffer.length >= SEQUENCE_LENGTH &&
          windowDurationSec >= this.windowSeconds - 0.05;
      } else {
        while (this.sequenceBuffer.length > SEQUENCE_LENGTH) {
          this.sequenceBuffer.shift();
        }
        if (this.sequenceBuffer.length > 1) {
          windowDurationSec = (nowMs - this.sequenceBuffer[0].tsMs) / 1000;
        }
        windowReady = this.sequenceBuffer.length >= SEQUENCE_LENGTH;
      }

      if (!windowReady) {
        status = "collecting_frames";
        statusMessage =
          this.windowSeconds > 0
            ? `Collecting ${this.windowSeconds.toFixed(1)}s signing sequence (${windowDurationSec.toFixed(1)}/${this.windowSeconds.toFixed(1)}s · ${this.sequenceBuffer.length} frames)...`
            : `Collecting motion sequence (${this.sequenceBuffer.length}/${SEQUENCE_LENGTH} frames)...`;
      } else {
        // Sample 16 evenly spaced frames across buffer
        const n = this.sequenceBuffer.length;
        const sampled: Float32Array[] = [];
        for (let i = 0; i < SEQUENCE_LENGTH; i += 1) {
          const idx = Math.round((i * (n - 1)) / (SEQUENCE_LENGTH - 1));
          sampled.push(this.sequenceBuffer[idx].feat);
        }

        const { probs, latencyMs } = runHandsCNN50Probabilities(sampled, this.weights);
        this.probHistory.push(probs);
        if (this.probHistory.length > this.smoothingWindow) {
          this.probHistory.shift();
        }

        const avgProbs = new Float32Array(50);
        for (const pArr of this.probHistory) {
          for (let i = 0; i < 50; i += 1) avgProbs[i] += pArr[i];
        }
        for (let i = 0; i < 50; i += 1) avgProbs[i] /= this.probHistory.length;

        const candidates = buildCandidates(avgProbs, this.meta.top50_glosses, 5);
        const best = candidates[0];
        const accepted = best.confidence >= this.confidenceThreshold;

        predictionPayload = {
          gloss: accepted ? best.gloss : "Uncertain",
          raw_gloss: best.gloss,
          smoothed_gloss: accepted ? best.gloss : "Uncertain",
          smoothing_votes: this.probHistory.length,
          smoothing_window: this.smoothingWindow,
          confidence: best.confidence,
          accepted,
          threshold: this.confidenceThreshold,
          latency_ms: Number(latencyMs.toFixed(2)),
          top_candidates: candidates,
        };

        if (accepted) {
          status = "recognized";
          statusMessage = `Recognized '${best.gloss}' (${(best.confidence * 100).toFixed(1)}%)`;

          const isNewSign = best.gloss !== this.lastCommittedGloss;
          const cooldownElapsed = nowMs - this.lastCommittedTimeMs >= DUPLICATE_COOLDOWN_MS;

          if (isNewSign || cooldownElapsed) {
            this.lastCommittedGloss = best.gloss;
            this.lastCommittedTimeMs = nowMs;
            const recorded = recordBrowserPrediction({
              gloss: best.gloss,
              confidence: best.confidence,
              source: "live_webcam",
              hands_detected: handsDetected,
              latency_ms: latencyMs,
            });
            const item: HistoryItem = {
              id: recorded.id,
              gloss: best.gloss,
              confidence: best.confidence,
              hands_detected: handsDetected,
              timestamp: recorded.timestamp,
            };
            this.history = [item, ...this.history].slice(0, 50);
            committedEvent = item;
          }
        } else {
          status = "uncertain";
          statusMessage = `Low confidence (${(best.confidence * 100).toFixed(1)}% < ${(this.confidenceThreshold * 100).toFixed(0)}%) — hold sign steadily.`;
        }
      }
    }

    const bufferProgress =
      this.windowSeconds > 0
        ? Math.min(
            100,
            Math.round(
              Math.min(
                windowDurationSec / Math.max(0.1, this.windowSeconds),
                this.sequenceBuffer.length / SEQUENCE_LENGTH
              ) * 100
            )
          )
        : Math.min(100, Math.round((this.sequenceBuffer.length / SEQUENCE_LENGTH) * 100));

    return {
      type: "prediction",
      status,
      status_message: statusMessage,
      hands_detected: handsDetected,
      handedness,
      hands: serializedHands,
      buffer_count: this.sequenceBuffer.length,
      buffer_target: SEQUENCE_LENGTH,
      window_duration: Number(windowDurationSec.toFixed(2)),
      window_seconds: this.windowSeconds,
      buffer_progress: bufferProgress,
      confidence_threshold: this.confidenceThreshold,
      smoothing_window: this.smoothingWindow,
      prediction: predictionPayload,
      committed_event: committedEvent,
      history: this.history.slice(0, 20),
      processing_ms: Number((performance.now() - t0).toFixed(2)),
    };
  }
}

async function seekVideo(video: HTMLVideoElement, timeSec: number): Promise<void> {
  return new Promise((resolve, reject) => {
    const onSeeked = () => {
      cleanup();
      resolve();
    };
    const onErr = () => {
      cleanup();
      reject(new Error("Video seek failed."));
    };
    const cleanup = () => {
      video.removeEventListener("seeked", onSeeked);
      video.removeEventListener("error", onErr);
    };
    video.addEventListener("seeked", onSeeked, { once: true });
    video.addEventListener("error", onErr, { once: true });
    video.currentTime = Math.max(0, timeSec);
  });
}

export async function processVideoInBrowser(
  file: File,
  confidenceThreshold: number,
  includeSlidingWindows = true
): Promise<VideoPredictionResponse> {
  const tStart = performance.now();
  const [landmarker, meta, weights] = await Promise.all([
    createBrowserHandLandmarker("IMAGE"),
    loadWebBundleMeta(),
    loadWeights(),
  ]);

  const objectUrl = URL.createObjectURL(file);
  const video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  video.preload = "auto";
  video.src = objectUrl;

  try {
    await new Promise<void>((resolve, reject) => {
      video.onloadedmetadata = () => resolve();
      video.onerror = () =>
        reject(new Error("Could not decode uploaded video in browser. Try MP4 (H.264), MOV, or WEBM."));
    });

    const duration = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 0;
    if (duration <= 0 || video.videoWidth === 0 || video.videoHeight === 0) {
      throw new Error("Uploaded video contains zero readable video dimensions or frames.");
    }

    const scale = Math.min(MAX_IMAGE_DIMENSION / Math.max(video.videoWidth, video.videoHeight), 1);
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(video.videoWidth * scale));
    canvas.height = Math.max(1, Math.round(video.videoHeight * scale));
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("Canvas 2D context unavailable.");

    const estimatedFps = 25;
    const estTotalFrames = Math.max(1, Math.round(duration * estimatedFps));
    const safeEnd = Math.max(0, duration - 0.03);

    const sequenceFeatures: Float32Array[] = [];
    const sampledFrames: VideoPredictionResponse["sampled_frames"] = [];
    let framesWithHands = 0;
    let totalHandSlots = 0;

    for (let i = 0; i < SEQUENCE_LENGTH; i += 1) {
      const targetTime = (i * safeEnd) / (SEQUENCE_LENGTH - 1);
      await seekVideo(video, targetTime);
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

      const det = landmarker.detect(canvas);
      const { features, handsDetected, serializedHands } = extractBrowserFrameFeatures(
        det.landmarks as HandLandmark[][] | undefined,
        meta.hands_mean,
        meta.hands_std
      );

      const handedness: string[] = [];
      if (det.handedness) {
        for (const cats of det.handedness) {
          if (cats && cats[0]) handedness.push(String(cats[0].categoryName));
        }
      }

      if (handsDetected > 0) framesWithHands += 1;
      totalHandSlots += Math.min(handsDetected, NUM_HANDS);
      sequenceFeatures.push(features);
      sampledFrames.push({
        sequence_index: i,
        frame_index: Math.round(targetTime * estimatedFps),
        hands_detected: handsDetected,
        handedness,
        landmarks: serializedHands,
      });
    }

    const videoMeta = {
      total_frames: estTotalFrames,
      reported_frames: estTotalFrames,
      fps: estimatedFps,
      duration_seconds: Number(duration.toFixed(2)),
      resolution: `${video.videoWidth}x${video.videoHeight}`,
      sampled_frames: SEQUENCE_LENGTH,
      frames_with_hands: framesWithHands,
      hand_slot_coverage: Number((totalHandSlots / (SEQUENCE_LENGTH * 2)).toFixed(4)),
      insufficient_frames: estTotalFrames < SEQUENCE_LENGTH,
    };

    if (framesWithHands === 0) {
      return {
        status: "no_hands_detected",
        message: "No hands were detected in the sampled frames of this video.",
        filename: file.name,
        file_size_bytes: file.size,
        video_metadata: videoMeta,
        prediction: null,
        timeline_segments: [],
        sampled_frames: sampledFrames,
      };
    }

    const { probs, latencyMs } = runHandsCNN50Probabilities(sequenceFeatures, weights);
    const candidates = buildCandidates(probs, meta.top50_glosses, 5);
    const best = candidates[0];
    const accepted = best.confidence >= confidenceThreshold;

    const prediction: LivePredictionPayload = {
      gloss: accepted ? best.gloss : "Uncertain",
      raw_gloss: best.gloss,
      confidence: best.confidence,
      accepted,
      threshold: confidenceThreshold,
      latency_ms: Number(latencyMs.toFixed(2)),
      top_candidates: candidates,
    };

    // Optional sliding-window pass for longer videos (> 1.8s)
    const timelineSegments: VideoPredictionResponse["timeline_segments"] = [];
    if (includeSlidingWindows && duration > 1.8) {
      const numWindows = Math.min(4, Math.floor(duration / 0.8));
      const winDur = Math.min(1.5, duration * 0.6);
      for (let w = 0; w < numWindows; w += 1) {
        const startSec = (w * (duration - winDur)) / Math.max(1, numWindows - 1);
        const endSec = startSec + winDur;
        const winFeats: Float32Array[] = [];
        let winHands = 0;
        for (let k = 0; k < SEQUENCE_LENGTH; k += 1) {
          const ts = startSec + (k * winDur) / (SEQUENCE_LENGTH - 1);
          await seekVideo(video, ts);
          ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
          const det = landmarker.detect(canvas);
          const { features, handsDetected } = extractBrowserFrameFeatures(
            det.landmarks as HandLandmark[][] | undefined,
            meta.hands_mean,
            meta.hands_std
          );
          if (handsDetected > 0) winHands += 1;
          winFeats.push(features);
        }
        if (winHands >= 4) {
          const segOut = runHandsCNN50Probabilities(winFeats, weights);
          const segCand = buildCandidates(segOut.probs, meta.top50_glosses, 1)[0];
          const segAcc = segCand.confidence >= confidenceThreshold;
          timelineSegments.push({
            start_frame: Math.round(startSec * estimatedFps),
            end_frame: Math.round(endSec * estimatedFps),
            start_seconds: Number(startSec.toFixed(2)),
            end_seconds: Number(endSec.toFixed(2)),
            frames_with_hands: winHands,
            gloss: segAcc ? segCand.gloss : "Uncertain",
            raw_gloss: segCand.gloss,
            confidence: segCand.confidence,
            accepted: segAcc,
          });
        }
      }
    }

    if (accepted) {
      recordBrowserPrediction({
        gloss: best.gloss,
        confidence: best.confidence,
        source: "video_upload",
        hands_detected: Math.max(1, Math.round(totalHandSlots / Math.max(1, framesWithHands))),
        latency_ms: latencyMs,
      });
    }

    return {
      status: "completed",
      message: accepted
        ? `Predicted '${best.gloss}' (${(best.confidence * 100).toFixed(1)}%)`
        : `Low confidence (${(best.confidence * 100).toFixed(1)}%) below threshold (${(confidenceThreshold * 100).toFixed(0)}%); top candidate was '${best.gloss}'.`,
      filename: file.name,
      file_size_bytes: file.size,
      processing_time_ms: Number((performance.now() - tStart).toFixed(2)),
      video_metadata: videoMeta,
      prediction,
      timeline_segments: timelineSegments,
      sampled_frames: sampledFrames,
    };
  } finally {
    URL.revokeObjectURL(objectUrl);
    try {
      landmarker.close();
    } catch {
      // ignore
    }
  }
}
