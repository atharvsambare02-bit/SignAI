import { useCallback, useEffect, useRef, useState } from "react";
import { motion } from "framer-motion";
import {
  AlertTriangle,
  Camera,
  CameraOff,
  Check,
  Copy,
  Hand,
  Monitor,
  RotateCcw,
  SlidersHorizontal,
  Sparkles,
  Trash2,
  Video,
  Webcam,
} from "lucide-react";
import { ConfidenceRing } from "@/components/ConfidenceRing";
import { HandLandmarkOverlay } from "@/components/HandLandmarkOverlay";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import { api, getWebSocketUrl } from "@/lib/api";
import { cn, formatConfidence, formatTimestamp } from "@/lib/utils";
import type { HandLandmark, HistoryItem, LivePredictionPayload, LiveStreamMessage } from "@/types/signai";

type CameraMode = "browser" | "local_opencv";
type CameraState = "idle" | "starting" | "running" | "error";

const SMOOTHING_OPTIONS = [1, 3, 5, 7];

export function LiveRecognitionPage() {
  const [cameraMode, setCameraMode] = useState<CameraMode>("browser");
  const [cameraState, setCameraState] = useState<CameraState>("idle");
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const [mirrorView, setMirrorView] = useState(true);
  const [showOverlay, setShowOverlay] = useState(true);
  const [confidenceThreshold, setConfidenceThreshold] = useState(0.5);
  const [smoothingWindow, setSmoothingWindow] = useState(3);
  const [windowSeconds, setWindowSeconds] = useState(2.5);

  const [videoDims, setVideoDims] = useState({ width: 640, height: 480 });
  const [status, setStatus] = useState<LiveStreamMessage["status"]>("no_hands");
  const [statusMessage, setStatusMessage] = useState("Click Start Camera to begin live ASL recognition.");
  const [handsDetected, setHandsDetected] = useState(0);
  const [handedness, setHandedness] = useState<string[]>([]);
  const [landmarks, setLandmarks] = useState<HandLandmark[][]>([]);
  const [bufferCount, setBufferCount] = useState(0);
  const [bufferTarget, setBufferTarget] = useState(16);
  const [bufferProgressPct, setBufferProgressPct] = useState(0);
  const [windowDuration, setWindowDuration] = useState(0);
  const [prediction, setPrediction] = useState<LivePredictionPayload | null>(null);
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [processingMs, setProcessingMs] = useState<number | null>(null);
  const [localCameraFrame, setLocalCameraFrame] = useState<string | null>(null);
  const [copiedPhrase, setCopiedPhrase] = useState(false);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const captureCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const intervalRef = useRef<number | null>(null);
  const awaitingResponseRef = useRef(false);
  const sessionIdRef = useRef(0);

  const stopCamera = useCallback(() => {
    sessionIdRef.current += 1;
    if (intervalRef.current !== null) {
      window.clearInterval(intervalRef.current);
      intervalRef.current = null;
    }
    if (wsRef.current) {
      try {
        if (wsRef.current.readyState === WebSocket.OPEN) {
          wsRef.current.send(JSON.stringify({ type: "stop" }));
        }
        wsRef.current.close();
      } catch {
        // ignore close errors
      }
      wsRef.current = null;
    }
    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach((track) => track.stop());
      mediaStreamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    awaitingResponseRef.current = false;
    setLocalCameraFrame(null);
    setLandmarks([]);
    setHandsDetected(0);
    setHandedness([]);
    setBufferCount(0);
    setBufferProgressPct(0);
    setWindowDuration(0);
    setPrediction(null);
    setProcessingMs(null);
    setCameraState("idle");
    setStatus("no_hands");
    setStatusMessage("Camera stopped. Click Start Camera to resume.");
  }, []);

  useEffect(() => {
    return () => {
      stopCamera();
    };
  }, [stopCamera]);

  useEffect(() => {
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(
        JSON.stringify({
          type: "config",
          confidence_threshold: confidenceThreshold,
          smoothing_window: smoothingWindow,
          window_seconds: windowSeconds,
        })
      );
    }
  }, [confidenceThreshold, smoothingWindow, windowSeconds]);

  const handleServerMessage = useCallback((msg: LiveStreamMessage) => {
    awaitingResponseRef.current = false;

    if (msg.type === "error") {
      setErrorMessage(msg.message ?? "Inference error received from backend.");
      return;
    }

    if (msg.type === "history_cleared") {
      setHistory([]);
      return;
    }

    if (msg.type === "reset_ack") {
      setBufferCount(0);
      setBufferProgressPct(0);
      setWindowDuration(0);
      setPrediction(null);
      setStatus("no_hands");
      setStatusMessage("Sequence buffer reset. Show your hand to collect frames.");
      return;
    }

    if (msg.type === "prediction") {
      setStatus(msg.status ?? "no_hands");
      setStatusMessage(msg.status_message ?? "");
      setHandsDetected(msg.hands_detected ?? 0);
      setHandedness(msg.handedness ?? []);
      setLandmarks(msg.hands ?? []);
      setBufferCount(msg.buffer_count ?? 0);
      setBufferTarget(msg.buffer_target ?? 16);
      setWindowDuration(msg.window_duration ?? 0);
      setBufferProgressPct(
        msg.buffer_progress ?? Math.round(((msg.buffer_count ?? 0) / Math.max(1, msg.buffer_target ?? 16)) * 100)
      );
      setPrediction(msg.prediction ?? null);
      if (msg.history) {
        setHistory(msg.history);
      }
      if (typeof msg.processing_ms === "number") {
        setProcessingMs(msg.processing_ms);
      }
      if (msg.frame_jpeg_b64) {
        setLocalCameraFrame(msg.frame_jpeg_b64);
      }
    }
  }, []);

  const sendCapturedFrame = useCallback(() => {
    const ws = wsRef.current;
    const video = videoRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN || !video || video.readyState < 2) {
      return;
    }
    if (awaitingResponseRef.current) {
      return;
    }

    const vw = video.videoWidth || 640;
    const vh = video.videoHeight || 480;
    const targetW = Math.min(512, vw);
    const targetH = Math.max(1, Math.round((targetW * vh) / vw));

    let canvas = captureCanvasRef.current;
    if (!canvas) {
      canvas = document.createElement("canvas");
      captureCanvasRef.current = canvas;
    }
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    // Send unmirrored frame so MediaPipe & HandsCNN50 match WLASL training orientation
    // and webcam_inference.py; visual mirroring is applied cleanly on <video> + overlay.
    ctx.drawImage(video, 0, 0, targetW, targetH);

    const dataUrl = canvas.toDataURL("image/jpeg", 0.78);
    awaitingResponseRef.current = true;
    ws.send(JSON.stringify({ type: "frame", image: dataUrl, mirror: false }));
  }, []);

  const startCamera = useCallback(async () => {
    stopCamera();
    const mySessionId = sessionIdRef.current + 1;
    sessionIdRef.current = mySessionId;
    setErrorMessage(null);
    setCameraState("starting");
    setStatusMessage("Initializing camera and connecting to SignAI backend...");

    try {
      const health = await api.getHealth();
      if (sessionIdRef.current !== mySessionId) return;
      if (!health.model_ready) {
        setCameraState("error");
        setErrorMessage(health.error ?? "Backend model artifacts are not ready.");
        return;
      }
    } catch {
      if (sessionIdRef.current !== mySessionId) return;
      setCameraState("error");
      setErrorMessage("Cannot reach SignAI backend API on port 8000. Ensure the backend server is running.");
      return;
    }

    if (cameraMode === "local_opencv") {
      if (sessionIdRef.current !== mySessionId) return;
      const ws = new WebSocket(getWebSocketUrl("/ws/local-camera"));
      wsRef.current = ws;
      ws.onopen = () => {
        ws.send(
          JSON.stringify({
            type: "config",
            confidence_threshold: confidenceThreshold,
            smoothing_window: smoothingWindow,
            window_seconds: windowSeconds,
          })
        );
        setCameraState("running");
        setStatus("collecting_frames");
        setStatusMessage("Local OpenCV camera active — show your hand to sign.");
      };
      ws.onmessage = (event) => {
        try {
          handleServerMessage(JSON.parse(event.data) as LiveStreamMessage);
        } catch {
          // ignore malformed event
        }
      };
      ws.onerror = () => {
        setCameraState("error");
        setErrorMessage("WebSocket connection to local OpenCV camera stream failed.");
      };
      ws.onclose = () => {
        setCameraState((prev) => (prev === "error" ? prev : "idle"));
      };
      return;
    }

    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraState("error");
      setErrorMessage(
        "Browser camera API (navigator.mediaDevices.getUserMedia) is unavailable. Open via localhost or switch to Local OpenCV Camera mode."
      );
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 1280 },
          height: { ideal: 720 },
          facingMode: "user",
        },
        audio: false,
      });

      if (sessionIdRef.current !== mySessionId) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      mediaStreamRef.current = stream;

      const video = videoRef.current;
      if (video) {
        video.srcObject = stream;
        try {
          await video.play();
        } catch (playErr) {
          if (sessionIdRef.current !== mySessionId) {
            return;
          }
          throw playErr;
        }
        if (sessionIdRef.current !== mySessionId) {
          return;
        }
        if (video.videoWidth && video.videoHeight) {
          setVideoDims({ width: video.videoWidth, height: video.videoHeight });
        }
      }

      if (sessionIdRef.current !== mySessionId) {
        return;
      }
      const ws = new WebSocket(getWebSocketUrl("/ws/live"));
      wsRef.current = ws;

      ws.onopen = () => {
        ws.send(
          JSON.stringify({
            type: "config",
            confidence_threshold: confidenceThreshold,
            smoothing_window: smoothingWindow,
            window_seconds: windowSeconds,
          })
        );
        setCameraState("running");
        setStatus("no_hands");
        setStatusMessage("Camera live — show one or both hands clearly in view.");
        intervalRef.current = window.setInterval(sendCapturedFrame, 75);
      };

      ws.onmessage = (event) => {
        try {
          handleServerMessage(JSON.parse(event.data) as LiveStreamMessage);
        } catch {
          // ignore malformed payload
        }
      };

      ws.onerror = () => {
        setCameraState("error");
        setErrorMessage("WebSocket connection to /ws/live failed.");
      };

      ws.onclose = () => {
        if (intervalRef.current !== null) {
          window.clearInterval(intervalRef.current);
          intervalRef.current = null;
        }
      };
    } catch (err) {
      const domErr = err as DOMException;
      let friendly = "Could not access webcam.";
      if (domErr?.name === "NotAllowedError" || domErr?.name === "PermissionDeniedError") {
        friendly =
          "Camera permission was denied. Allow webcam access in your browser site settings, or switch to Local OpenCV Camera mode.";
      } else if (domErr?.name === "NotFoundError" || domErr?.name === "DevicesNotFoundError") {
        friendly = "No webcam device was found on this system.";
      } else if (domErr?.name === "NotReadableError" || domErr?.name === "TrackStartError") {
        friendly = "Webcam is currently in use by another application.";
      } else if (err instanceof Error) {
        friendly = err.message;
      }
      stopCamera();
      setCameraState("error");
      setErrorMessage(friendly);
    }
  }, [
    cameraMode,
    confidenceThreshold,
    handleServerMessage,
    sendCapturedFrame,
    smoothingWindow,
    stopCamera,
    windowSeconds,
  ]);

  const handleResetBuffer = () => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: "reset" }));
    } else {
      setBufferCount(0);
      setBufferProgressPct(0);
      setWindowDuration(0);
      setPrediction(null);
    }
  };

  const handleClearHistory = () => {
    setHistory([]);
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: "clear_history" }));
    }
  };

  const handleCopyPhrase = async () => {
    const phrase = [...history]
      .reverse()
      .map((item) => item.gloss)
      .join(" ");
    if (!phrase) return;
    try {
      await navigator.clipboard.writeText(phrase);
      setCopiedPhrase(true);
      window.setTimeout(() => setCopiedPhrase(false), 1800);
    } catch {
      // ignore clipboard denial
    }
  };

  const displayedSign =
    status === "recognized" && prediction
      ? prediction.smoothed_gloss || prediction.gloss
      : status === "collecting_frames"
        ? "Collecting..."
        : status === "uncertain"
          ? "Uncertain"
          : cameraState === "running"
            ? "Show Hand"
            : "Standby";

  const statusBadgeVariant =
    status === "recognized"
      ? "success"
      : status === "collecting_frames"
        ? "default"
        : status === "uncertain"
          ? "warning"
          : "secondary";

  const bufferProgress = bufferProgressPct;
  const recentTokens = [...history].slice(0, 8).reverse();

  const labStage: {
    key: "waiting" | "connected" | "detecting" | "processing" | "ready";
    label: string;
    dot: string;
    pill: string;
  } =
    cameraState === "idle" || cameraState === "error"
      ? {
          key: "waiting",
          label: "Waiting for camera",
          dot: "bg-[#94A3B8]",
          pill: "border-white/[0.1] bg-[#111B2E] text-[#94A3B8]",
        }
      : cameraState === "starting" || (cameraState === "running" && processingMs === null && handsDetected === 0 && bufferCount === 0)
        ? {
            key: "connected",
            label: "Camera connected",
            dot: "bg-[#22D3EE] animate-pulse",
            pill: "border-[#22D3EE]/35 bg-[#22D3EE]/10 text-[#22D3EE]",
          }
        : status === "recognized" && prediction?.accepted
          ? {
              key: "ready",
              label: "Prediction ready",
              dot: "bg-emerald-400 animate-pulse",
              pill: "border-emerald-400/35 bg-emerald-500/12 text-emerald-300",
            }
          : status === "collecting_frames" || status === "uncertain" || (handsDetected > 0 && bufferCount > 0)
            ? {
                key: "processing",
                label: "Processing gesture",
                dot: "bg-[#8B5CF6] animate-pulse",
                pill: "border-[#8B5CF6]/40 bg-[#8B5CF6]/15 text-violet-200",
              }
            : {
                key: "detecting",
                label: "Detecting hands",
                dot: "bg-[#22D3EE] animate-pulse",
                pill: "border-[#22D3EE]/35 bg-[#22D3EE]/12 text-[#22D3EE]",
              };

  const confidencePct =
    prediction?.confidence !== null && prediction?.confidence !== undefined
      ? Math.max(0, Math.min(100, prediction.confidence * 100))
      : 0;

  return (
    <div className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8">
      {/* Header + Mode Selector */}
      <div className="mb-6 flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
        <div>
          <div className="flex flex-wrap items-center gap-3">
            <h1 className="font-display text-2xl font-bold tracking-tight text-[#F8FAFC] sm:text-3xl">
              Live AI Recognition
            </h1>
            <div
              className={cn(
                "inline-flex items-center gap-2 rounded-full border px-3 py-1 text-xs font-medium",
                labStage.pill
              )}
            >
              <span className={cn("h-2 w-2 rounded-full", labStage.dot)} />
              <span>{labStage.label}</span>
            </div>
          </div>
          <p className="mt-1.5 text-sm text-[#94A3B8]">
            21-point MediaPipe hand tracking streamed into the 16-frame PyTorch sequence laboratory.
          </p>
        </div>

        {/* Camera Source Pill Switcher */}
        <div className="inline-flex w-fit items-center gap-1 rounded-xl border border-white/[0.08] bg-[#0D1424] p-1">
          <button
            type="button"
            disabled={cameraState === "running" || cameraState === "starting"}
            onClick={() => setCameraMode("browser")}
            className={cn(
              "flex items-center gap-2 rounded-lg px-3.5 py-1.5 text-xs font-medium transition-all disabled:opacity-50",
              cameraMode === "browser"
                ? "bg-gradient-to-r from-[#8B5CF6] to-[#22D3EE] text-[#070B14] font-semibold"
                : "text-[#94A3B8] hover:text-[#F8FAFC]"
            )}
          >
            <Webcam className="h-3.5 w-3.5" />
            Browser Webcam
          </button>
          <button
            type="button"
            disabled={cameraState === "running" || cameraState === "starting"}
            onClick={() => setCameraMode("local_opencv")}
            className={cn(
              "flex items-center gap-2 rounded-lg px-3.5 py-1.5 text-xs font-medium transition-all disabled:opacity-50",
              cameraMode === "local_opencv"
                ? "border border-[#8B5CF6]/40 bg-[#8B5CF6]/20 text-[#F8FAFC]"
                : "text-[#94A3B8] hover:text-[#F8FAFC] border border-transparent"
            )}
          >
            <Monitor className="h-3.5 w-3.5" />
            Local OpenCV Camera
          </button>
        </div>
      </div>

      {/* Error Alert */}
      {errorMessage && (
        <div className="mb-6 flex items-start gap-3 rounded-2xl border border-rose-400/30 bg-rose-500/10 p-4 text-sm text-rose-200">
          <AlertTriangle className="h-5 w-5 shrink-0 text-rose-400 mt-0.5" />
          <div className="flex-1">
            <p className="font-semibold text-rose-100">Camera or Recognition Error</p>
            <p className="mt-0.5 text-rose-200/90">{errorMessage}</p>
          </div>
          <Button variant="ghost" size="sm" onClick={() => setErrorMessage(null)}>
            Dismiss
          </Button>
        </div>
      )}

      {/* Main 12-Column Studio Grid */}
      <div className="grid gap-6 lg:grid-cols-12">
        {/* Left: Webcam Stage & Controls (8 cols) */}
        <div className="space-y-5 lg:col-span-8">
          <Card className="overflow-hidden">
            {/* Control Toolbar */}
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.07] bg-[#0D1424]/85 px-5 py-3.5">
              <div className="flex flex-wrap items-center gap-2.5">
                <Button
                  onClick={startCamera}
                  disabled={cameraState === "running" || cameraState === "starting"}
                  size="sm"
                >
                  <Camera className="h-4 w-4" />
                  {cameraState === "starting" ? "Starting..." : "Start Camera"}
                </Button>
                <Button
                  onClick={stopCamera}
                  disabled={cameraState !== "running" && cameraState !== "starting"}
                  variant="destructive"
                  size="sm"
                >
                  <CameraOff className="h-4 w-4" />
                  Stop Camera
                </Button>
                <Button
                  onClick={handleResetBuffer}
                  disabled={cameraState !== "running"}
                  variant="secondary"
                  size="sm"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                  Reset Buffer
                </Button>
              </div>

              <div className="flex flex-wrap items-center gap-4 text-xs font-medium text-[#94A3B8]">
                <span className="inline-flex items-center gap-1.5 rounded-full border border-white/[0.07] bg-[#070B14] px-2.5 py-1 text-[11px]">
                  <span
                    className={cn(
                      "h-1.5 w-1.5 rounded-full",
                      cameraState === "running"
                        ? "bg-emerald-400"
                        : cameraState === "starting"
                          ? "bg-amber-400 animate-pulse"
                          : "bg-[#94A3B8]"
                    )}
                  />
                  {cameraState === "running"
                    ? "Camera connected"
                    : cameraState === "starting"
                      ? "Connecting"
                      : "Waiting for camera"}
                </span>

                {cameraMode === "browser" && (
                  <label className="flex items-center gap-2 cursor-pointer transition-colors hover:text-[#F8FAFC]">
                    <span>Mirror</span>
                    <Switch checked={mirrorView} onCheckedChange={setMirrorView} />
                  </label>
                )}
                <label className="flex items-center gap-2 cursor-pointer transition-colors hover:text-[#F8FAFC]">
                  <span>Landmarks</span>
                  <Switch checked={showOverlay} onCheckedChange={setShowOverlay} />
                </label>
              </div>
            </div>

            {/* Video Viewport with Animated Scanning Corners & Border */}
            <div className="relative flex min-h-[340px] sm:min-h-[460px] items-center justify-center bg-[#050810] p-3 sm:p-4">
              <div
                className={cn(
                  "relative w-full overflow-hidden rounded-2xl transition-all duration-300",
                  cameraState === "running" || cameraState === "starting"
                    ? "scanning-border-active"
                    : "scanning-border-idle"
                )}
                style={{
                  aspectRatio: `${videoDims.width} / ${videoDims.height}`,
                  maxHeight: "540px",
                }}
              >
                {cameraMode === "browser" ? (
                  <video
                    ref={videoRef}
                    playsInline
                    muted
                    className={cn(
                      "h-full w-full object-fill",
                      mirrorView && "scale-x-[-1]",
                      cameraState !== "running" && "opacity-0"
                    )}
                    onLoadedMetadata={(e) => {
                      const v = e.currentTarget;
                      if (v.videoWidth && v.videoHeight) {
                        setVideoDims({ width: v.videoWidth, height: v.videoHeight });
                      }
                    }}
                  />
                ) : (
                  localCameraFrame && (
                    <img
                      src={localCameraFrame}
                      alt="Local OpenCV camera stream"
                      className="h-full w-full object-fill"
                    />
                  )
                )}

                {cameraState === "running" && (
                  <HandLandmarkOverlay
                    hands={landmarks}
                    width={videoDims.width}
                    height={videoDims.height}
                    visible={showOverlay}
                    className={cn(
                      "pointer-events-none absolute inset-0 h-full w-full",
                      cameraMode === "browser" && mirrorView && "scale-x-[-1]"
                    )}
                  />
                )}

                {/* Idle / Standby Overlay */}
                {cameraState !== "running" && (
                  <div className="absolute inset-0 flex flex-col items-center justify-center gap-4 p-6 text-center bg-[radial-gradient(circle_at_center,rgba(139,92,246,0.1),rgba(34,211,238,0.04),transparent_68%)]">
                    {/* Scanning corner brackets */}
                    <div className="pointer-events-none absolute left-5 top-5 h-6 w-6 border-l-2 border-t-2 border-[#22D3EE]/50 rounded-tl-md" />
                    <div className="pointer-events-none absolute right-5 top-5 h-6 w-6 border-r-2 border-t-2 border-[#22D3EE]/50 rounded-tr-md" />
                    <div className="pointer-events-none absolute left-5 bottom-5 h-6 w-6 border-l-2 border-b-2 border-[#8B5CF6]/50 rounded-bl-md" />
                    <div className="pointer-events-none absolute right-5 bottom-5 h-6 w-6 border-r-2 border-b-2 border-[#8B5CF6]/50 rounded-br-md" />

                    <div className="flex h-16 w-16 items-center justify-center rounded-2xl border border-[#8B5CF6]/35 bg-[#111B2E] text-[#22D3EE] shadow-glow">
                      <Video className="h-7 w-7" />
                    </div>
                    <div className="max-w-sm space-y-1.5">
                      <p className="font-display text-base font-semibold text-[#F8FAFC]">
                        {cameraState === "starting"
                          ? "Camera connected — initializing MediaPipe..."
                          : "Waiting for camera"}
                      </p>
                      <p className="text-xs leading-relaxed text-[#94A3B8]">
                        Press <span className="text-[#22D3EE] font-medium">Start Camera</span> to
                        stream frames into MediaPipe &amp; HandsCNN50.
                      </p>
                    </div>
                  </div>
                )}

                {/* Animated Scanning Corners & Telemetry HUD when active */}
                {cameraState === "running" && (
                  <>
                    <motion.div
                      aria-hidden="true"
                      animate={{ opacity: [0.45, 0.95, 0.45] }}
                      transition={{ duration: 2.2, repeat: Infinity, ease: "easeInOut" }}
                      className="pointer-events-none absolute inset-4"
                    >
                      <div className="absolute left-0 top-0 h-6 w-6 border-l-2 border-t-2 border-[#22D3EE] rounded-tl-md" />
                      <div className="absolute right-0 top-0 h-6 w-6 border-r-2 border-t-2 border-[#22D3EE] rounded-tr-md" />
                      <div className="absolute left-0 bottom-0 h-6 w-6 border-l-2 border-b-2 border-[#8B5CF6] rounded-bl-md" />
                      <div className="absolute right-0 bottom-0 h-6 w-6 border-r-2 border-b-2 border-[#8B5CF6] rounded-br-md" />
                    </motion.div>

                    <div className="pointer-events-none absolute left-3 top-3 right-3 flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2 rounded-xl border border-white/[0.12] bg-[#070B14]/80 px-3 py-1.5 backdrop-blur-md">
                        <span className="h-2 w-2 rounded-full bg-emerald-400" />
                        <span className="font-mono text-[11px] text-[#F8FAFC]">
                          Camera connected
                        </span>
                        <span className="text-white/20">·</span>
                        <Hand className={cn("h-3.5 w-3.5", handsDetected > 0 ? "text-[#22D3EE]" : "text-[#94A3B8]")} />
                        <span className="font-mono text-[11px] text-[#F8FAFC] tabular-nums">
                          {handsDetected > 0
                            ? `${handsDetected} ${handsDetected === 1 ? "hand" : "hands"} detected`
                            : "No hands"}
                          {handedness.length > 0 ? ` (${handedness.join(", ")})` : ""}
                        </span>
                      </div>

                      <div className="flex items-center gap-2 rounded-xl border border-white/[0.12] bg-[#070B14]/80 px-3 py-1.5 backdrop-blur-md">
                        <span className="h-1.5 w-1.5 rounded-full bg-[#22D3EE]" />
                        <span className="font-mono text-[11px] text-[#F8FAFC] tabular-nums">
                          {processingMs !== null ? `${processingMs.toFixed(1)} ms` : "Ready"}
                        </span>
                      </div>
                    </div>
                  </>
                )}
              </div>
            </div>

            {/* Sequence Buffer & Guidance Strip */}
            <div className="border-t border-white/[0.07] bg-[#0D1424]/90 px-5 py-3.5">
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs">
                <span className="text-[#94A3B8]">{statusMessage}</span>
                <span className="font-mono text-[#22D3EE] tabular-nums">
                  {windowSeconds > 0
                    ? `Window: ${windowDuration.toFixed(1)}/${windowSeconds.toFixed(1)}s (${bufferCount} frames)`
                    : `Sequence Buffer: ${bufferCount} / ${bufferTarget}`}
                </span>
              </div>
              <Progress value={bufferProgress} />
            </div>
          </Card>

          {/* Threshold & Smoothing Controls */}
          <Card>
            <CardHeader className="pb-4">
              <div className="flex items-center gap-2">
                <SlidersHorizontal className="h-4 w-4 text-[#22D3EE]" />
                <CardTitle className="text-base">Inference Controls</CardTitle>
              </div>
              <CardDescription>
                Tune confidence gating, smoothing steps, and temporal window pace live.
              </CardDescription>
            </CardHeader>
            <CardContent className="grid gap-6 sm:grid-cols-2">
              <div className="space-y-3">
                <div className="flex items-center justify-between text-sm">
                  <span className="text-[#F8FAFC]">Confidence Threshold</span>
                  <span className="font-mono font-semibold text-[#22D3EE] tabular-nums">
                    {(confidenceThreshold * 100).toFixed(0)}%
                  </span>
                </div>
                <Slider
                  min={0.2}
                  max={0.95}
                  step={0.05}
                  value={[confidenceThreshold]}
                  onValueChange={([val]) => setConfidenceThreshold(val)}
                />
                <p className="text-xs text-[#94A3B8] leading-relaxed">
                  Predictions below this softmax probability are labeled Uncertain and excluded from history.
                </p>
              </div>

              <div className="space-y-3">
                <div className="flex items-center justify-between text-sm">
                  <span className="text-[#F8FAFC]">Probability Smoothing &amp; Window</span>
                  <span className="font-mono font-semibold text-violet-300 tabular-nums">
                    {smoothingWindow} steps · {windowSeconds > 0 ? `${windowSeconds}s` : "16f"}
                  </span>
                </div>
                <div className="flex gap-2">
                  {SMOOTHING_OPTIONS.map((win) => (
                    <button
                      key={win}
                      type="button"
                      onClick={() => setSmoothingWindow(win)}
                      className={cn(
                        "flex-1 rounded-lg border py-1.5 font-mono text-xs font-medium transition-all",
                        smoothingWindow === win
                          ? "border-[#8B5CF6]/55 bg-[#8B5CF6]/20 text-[#F8FAFC]"
                          : "border-white/[0.08] bg-[#070B14]/70 text-[#94A3B8] hover:text-[#F8FAFC]"
                      )}
                    >
                      {win}f
                    </button>
                  ))}
                </div>
                <div className="flex gap-2 pt-0.5">
                  {[
                    { label: "2.5s WLASL Window", value: 2.5 },
                    { label: "16-Frame Fast", value: 0 },
                  ].map((opt) => (
                    <button
                      key={opt.label}
                      type="button"
                      onClick={() => setWindowSeconds(opt.value)}
                      className={cn(
                        "flex-1 rounded-lg border py-1.5 text-xs font-medium transition-all",
                        windowSeconds === opt.value
                          ? "border-[#22D3EE]/50 bg-[#22D3EE]/15 text-[#22D3EE]"
                          : "border-white/[0.08] bg-[#070B14]/70 text-[#94A3B8] hover:text-[#F8FAFC]"
                      )}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
              </div>
            </CardContent>
          </Card>
        </div>

        {/* Right: Current Sign, Top-5 Softmax & History (4 cols) */}
        <div className="space-y-5 lg:col-span-4">
          {/* Current Predicted Sign */}
          <Card
            className={cn(
              "overflow-hidden transition-all duration-300",
              status === "recognized"
                ? "border-[#22D3EE]/40 shadow-[0_0_38px_-14px_rgba(34,211,238,0.35)]"
                : "border-white/[0.08]"
            )}
          >
            <div className="h-[2px] w-full bg-gradient-to-r from-[#22D3EE] to-[#8B5CF6]" />
            <CardHeader className="pb-3">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <Sparkles className="h-4 w-4 text-[#22D3EE]" />
                  <CardTitle className="text-sm font-medium text-[#F8FAFC]">
                    Recognition Result
                  </CardTitle>
                </div>
                <Badge variant={statusBadgeVariant}>
                  {status === "recognized"
                    ? "Recognized"
                    : status === "collecting_frames"
                      ? "Collecting"
                      : status === "uncertain"
                        ? "Low Confidence"
                        : "Waiting"}
                </Badge>
              </div>
            </CardHeader>
            <CardContent className="space-y-5">
              <div
                className={cn(
                  "rounded-xl border p-5 transition-colors space-y-4",
                  status === "recognized"
                    ? "border-[#22D3EE]/35 bg-gradient-to-br from-[#22D3EE]/[0.08] via-[#070B14] to-[#8B5CF6]/[0.12]"
                    : "border-white/[0.07] bg-[#070B14]/90"
                )}
              >
                <div className="flex items-center justify-between gap-3">
                  <div className="min-w-0 flex-1">
                    <p className="text-[11px] font-mono uppercase tracking-wider text-[#94A3B8]">
                      AI Status · {labStage.label}
                    </p>
                    <p className="mt-1 break-words font-display text-xl font-bold uppercase leading-tight tracking-tight text-[#F8FAFC] sm:text-2xl xl:text-[1.7rem]">
                      {displayedSign}
                    </p>
                    <p className="mt-1.5 text-xs text-[#94A3B8]">
                      {prediction?.raw_gloss && status === "uncertain" ? (
                        <>
                          Top candidate: <code className="text-amber-300">{prediction.raw_gloss}</code>
                        </>
                      ) : prediction ? (
                        `Confidence ${formatConfidence(prediction.confidence)}`
                      ) : (
                        "Awaiting 16-frame sequence"
                      )}
                    </p>
                  </div>

                  <ConfidenceRing value={prediction?.confidence} size={74} strokeWidth={6} />
                </div>

                {/* Animated Confidence Progress Bar */}
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between text-[11px] font-mono text-[#94A3B8]">
                    <span>Prediction Confidence</span>
                    <span className="text-[#22D3EE] tabular-nums">
                      {prediction ? `${confidencePct.toFixed(1)}%` : "0.0%"}
                    </span>
                  </div>
                  <div className="h-2 w-full overflow-hidden rounded-full bg-[#111B2E] ring-1 ring-inset ring-white/[0.07]">
                    <motion.div
                      initial={{ width: "0%" }}
                      animate={{ width: `${confidencePct}%` }}
                      transition={{ duration: 0.28, ease: "easeOut" }}
                      className="h-full rounded-full bg-gradient-to-r from-[#8B5CF6] to-[#22D3EE]"
                    />
                  </div>
                </div>
              </div>

              {/* 5-Stage AI Processing Rail */}
              <div className="flex items-center justify-between gap-1 rounded-xl border border-white/[0.06] bg-[#070B14]/80 px-3 py-2 text-[10px] font-mono">
                {[
                  { id: "waiting", text: "Wait" },
                  { id: "connected", text: "Cam" },
                  { id: "detecting", text: "Hands" },
                  { id: "processing", text: "Process" },
                  { id: "ready", text: "Ready" },
                ].map((stage, i) => {
                  const active = labStage.key === stage.id;
                  return (
                    <span
                      key={stage.id}
                      className={cn(
                        "flex items-center gap-1 rounded-md px-1.5 py-0.5 transition-colors",
                        active ? "bg-[#8B5CF6]/20 text-[#22D3EE] font-semibold" : "text-[#94A3B8]/65"
                      )}
                    >
                      {i > 0 && <span className="text-white/15 mr-0.5">›</span>}
                      {stage.text}
                    </span>
                  );
                })}
              </div>

              {/* Top-5 Softmax Probabilities */}
              <div className="space-y-2.5">
                <p className="text-[11px] font-semibold uppercase tracking-wider text-[#94A3B8]">
                  Top Predictions
                </p>
                {prediction?.top_candidates?.length ? (
                  <div className="space-y-2.5">
                    {prediction.top_candidates.map((cand, idx) => {
                      const barTones = [
                        "from-[#22D3EE] to-[#8B5CF6]",
                        "from-[#8B5CF6] to-violet-400",
                        "from-[#22D3EE]/70 to-[#22D3EE]/40",
                        "from-slate-500 to-slate-400",
                        "from-slate-600 to-slate-500",
                      ];
                      return (
                        <div key={cand.class_index} className="space-y-1">
                          <div className="flex items-center justify-between text-xs">
                            <span className={cn("font-medium", idx === 0 ? "text-[#F8FAFC]" : "text-[#94A3B8]")}>
                              {cand.gloss}
                            </span>
                            <span className="font-mono text-[#94A3B8] tabular-nums">
                              {formatConfidence(cand.confidence)}
                            </span>
                          </div>
                          <Progress
                            value={cand.confidence * 100}
                            className="h-1.5"
                            indicatorClassName={barTones[idx % barTones.length]}
                          />
                        </div>
                      );
                    })}
                  </div>
                ) : (
                  <p className="rounded-xl border border-dashed border-white/[0.08] px-3 py-5 text-center text-xs text-[#94A3B8]">
                    Waiting for a complete 16-frame hand sequence to run PyTorch inference.
                  </p>
                )}
              </div>
            </CardContent>
          </Card>

          {/* Prediction History & Recognized Phrase Strip */}
          <Card>
            <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-3">
              <div>
                <CardTitle className="text-base">Prediction History</CardTitle>
                <CardDescription className="text-xs tabular-nums">
                  Debounced detections ({history.length})
                </CardDescription>
              </div>
              <div className="flex items-center gap-1.5">
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={handleCopyPhrase}
                  disabled={history.length === 0}
                  title="Copy recognized sign sequence"
                >
                  {copiedPhrase ? (
                    <Check className="h-3.5 w-3.5 text-emerald-400" />
                  ) : (
                    <Copy className="h-3.5 w-3.5" />
                  )}
                </Button>
                <Button
                  variant="secondary"
                  size="sm"
                  onClick={handleClearHistory}
                  disabled={history.length === 0}
                >
                  <Trash2 className="h-3.5 w-3.5" />
                  Clear
                </Button>
              </div>
            </CardHeader>
            <CardContent className="space-y-3">
              {recentTokens.length > 0 && (
                <div className="flex flex-wrap gap-1.5 rounded-xl border border-[#8B5CF6]/20 bg-[#070B14]/80 p-2.5">
                  {recentTokens.map((tok, idx) => (
                    <span
                      key={tok.id}
                      className={cn(
                        "rounded-lg border px-2.5 py-0.5 text-xs font-medium",
                        idx === recentTokens.length - 1
                          ? "border-[#22D3EE]/35 bg-[#22D3EE]/12 text-[#22D3EE]"
                          : "border-white/[0.08] bg-[#111B2E] text-[#F8FAFC]"
                      )}
                    >
                      {tok.gloss}
                    </span>
                  ))}
                </div>
              )}

              {history.length === 0 ? (
                <div className="rounded-xl border border-dashed border-white/[0.08] p-6 text-center text-xs text-[#94A3B8]">
                  Committed predictions will appear here once confidence exceeds{" "}
                  {(confidenceThreshold * 100).toFixed(0)}%.
                </div>
              ) : (
                <div className="max-h-[280px] space-y-2 overflow-y-auto pr-1">
                  {history.map((item) => (
                    <div
                      key={item.id}
                      className="flex items-center justify-between rounded-xl border border-white/[0.07] bg-[#070B14]/75 px-3.5 py-2.5 transition-colors hover:border-[#8B5CF6]/30"
                    >
                      <div>
                        <p className="text-sm font-semibold text-[#F8FAFC]">{item.gloss}</p>
                        <p className="text-[11px] font-mono text-[#94A3B8] tabular-nums">
                          {formatTimestamp(item.timestamp)} · {item.hands_detected}{" "}
                          {item.hands_detected === 1 ? "hand" : "hands"}
                        </p>
                      </div>
                      <Badge variant="default" className="font-mono tabular-nums">
                        {formatConfidence(item.confidence)}
                      </Badge>
                    </div>
                  ))}
                </div>
              )}
            </CardContent>
          </Card>
        </div>
      </div>
    </div>
  );
}
