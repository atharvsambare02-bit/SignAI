import { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  FileVideo2,
  Hand,
  Loader2,
  Sparkles,
  Upload,
  X,
} from "lucide-react";
import { ConfidenceRing } from "@/components/ConfidenceRing";
import { HandLandmarkOverlay } from "@/components/HandLandmarkOverlay";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import { Slider } from "@/components/ui/slider";
import { api } from "@/lib/api";
import { cn, formatConfidence } from "@/lib/utils";
import type { VideoPredictionResponse } from "@/types/signai";

const ACCEPTED_EXTENSIONS = [".mp4", ".mov", ".avi", ".mkv", ".webm"];

export function VideoUploadPage() {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [confidenceThreshold, setConfidenceThreshold] = useState(0.5);
  const [includeWindows, setIncludeWindows] = useState(true);

  const [isProcessing, setIsProcessing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<VideoPredictionResponse | null>(null);
  const [activeFrameIdx, setActiveFrameIdx] = useState<number>(0);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    return () => {
      if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
      }
    };
  }, [previewUrl]);

  const validateAndSelectFile = (file: File) => {
    setError(null);
    setResult(null);

    const lower = file.name.toLowerCase();
    const validExt = ACCEPTED_EXTENSIONS.some((ext) => lower.endsWith(ext));
    if (!validExt) {
      setError(
        `Unsupported video format for "${file.name}". Please choose an MP4, MOV, AVI, MKV, or WEBM file.`
      );
      return;
    }

    if (file.size === 0) {
      setError("The selected video file is empty (0 bytes).");
      return;
    }

    if (file.size > 100 * 1024 * 1024) {
      setError("Video exceeds the 100 MB upload limit.");
      return;
    }

    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
    }
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
    setActiveFrameIdx(0);
  };

  const handleAnalyze = async () => {
    if (!selectedFile) return;
    setIsProcessing(true);
    setError(null);
    setResult(null);

    try {
      const response = await api.predictVideo(selectedFile, confidenceThreshold, includeWindows);
      setResult(response);
      const firstDetected = response.sampled_frames.findIndex((f) => f.hands_detected > 0);
      setActiveFrameIdx(firstDetected >= 0 ? firstDetected : 0);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to analyze video.");
    } finally {
      setIsProcessing(false);
    }
  };

  const clearSelection = () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(null);
    setPreviewUrl(null);
    setResult(null);
    setError(null);
    if (fileInputRef.current) fileInputRef.current.value = "";
  };

  const activeSampledFrame = useMemo(() => {
    if (!result?.sampled_frames?.length) return null;
    return result.sampled_frames[activeFrameIdx] ?? result.sampled_frames[0];
  }, [result, activeFrameIdx]);

  return (
    <div className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8">
      <div className="mb-8">
        <Badge variant="violet" className="mb-2">
          Offline Sequence Pipeline
        </Badge>
        <h1 className="font-display text-2xl font-bold tracking-tight text-[#F8FAFC] sm:text-3xl">
          Video Upload &amp; Recognition
        </h1>
        <p className="mt-1.5 text-sm text-[#94A3B8]">
          Upload an MP4, MOV, or AVI recording to sample 16 uniform frames, extract MediaPipe hand
          landmarks, and run HandsCNN50 inference.
        </p>
      </div>

      {error && (
        <div className="mb-6 flex items-start gap-3 rounded-2xl border border-rose-400/35 bg-rose-500/10 p-4 text-sm text-rose-200">
          <AlertTriangle className="h-5 w-5 shrink-0 text-rose-400 mt-0.5" />
          <div className="flex-1">
            <p className="font-semibold text-rose-100">Upload / Processing Error</p>
            <p className="mt-0.5 text-rose-200/90">{error}</p>
          </div>
          <Button variant="ghost" size="sm" onClick={() => setError(null)}>
            Dismiss
          </Button>
        </div>
      )}

      <div className="grid gap-6 lg:grid-cols-12">
        {/* Left: Upload + Video Preview (6 cols) */}
        <div className="space-y-6 lg:col-span-6">
          <Card>
            <CardHeader>
              <CardTitle className="text-base">1. Select & Preview Video</CardTitle>
              <CardDescription>
                Supports MP4, MOV, AVI, MKV, and WEBM (up to 100 MB).
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-5">
              {!selectedFile ? (
                <div
                  onDragOver={(e) => {
                    e.preventDefault();
                    setDragActive(true);
                  }}
                  onDragLeave={() => setDragActive(false)}
                  onDrop={(e) => {
                    e.preventDefault();
                    setDragActive(false);
                    const f = e.dataTransfer.files?.[0];
                    if (f) validateAndSelectFile(f);
                  }}
                  onClick={() => fileInputRef.current?.click()}
                  className={cn(
                    "flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed p-10 text-center transition-all duration-200",
                    dragActive
                      ? "border-[#22D3EE] bg-[#22D3EE]/10 shadow-cyan-glow"
                      : "border-white/[0.12] bg-[#070B14]/60 hover:border-[#8B5CF6]/55 hover:bg-[#8B5CF6]/[0.05]"
                  )}
                >
                  <div className="flex h-12 w-12 items-center justify-center rounded-2xl border border-[#8B5CF6]/35 bg-[#111B2E] text-[#22D3EE] shadow-glow">
                    <Upload className="h-6 w-6" />
                  </div>
                  <p className="mt-4 text-sm font-semibold text-white">
                    Drop your sign video here, or click to browse
                  </p>
                  <p className="mt-1 text-xs text-slate-400">
                    WLASL clips or self-recorded sign gestures (.mp4, .mov, .avi)
                  </p>
                </div>
              ) : (
                <div className="space-y-4">
                  <div className="flex items-center justify-between rounded-xl border border-white/[0.08] bg-white/[0.03] px-4 py-3">
                    <div className="flex items-center gap-3 min-w-0">
                      <FileVideo2 className="h-5 w-5 shrink-0 text-blue-400" />
                      <div className="min-w-0">
                        <p className="truncate text-sm font-medium text-white">{selectedFile.name}</p>
                        <p className="font-mono text-xs text-slate-400 tabular-nums">
                          {(selectedFile.size / (1024 * 1024)).toFixed(2)} MB
                        </p>
                      </div>
                    </div>
                    <Button variant="ghost" size="icon" onClick={clearSelection} aria-label="Remove video">
                      <X className="h-4 w-4" />
                    </Button>
                  </div>

                  {previewUrl && (
                    <div className="overflow-hidden rounded-xl border border-white/[0.08] bg-black shadow-xl">
                      <video
                        src={previewUrl}
                        controls
                        className="max-h-[340px] w-full object-contain"
                      />
                    </div>
                  )}
                </div>
              )}

              <input
                ref={fileInputRef}
                type="file"
                accept=".mp4,.mov,.avi,.mkv,.webm,video/*"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) validateAndSelectFile(f);
                }}
              />

              <div className="space-y-4 rounded-xl border border-white/[0.07] bg-white/[0.02] p-4">
                <div className="space-y-2">
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-slate-300">Confidence Threshold</span>
                    <span className="font-mono font-semibold text-blue-300 tabular-nums">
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
                </div>

                <label className="flex items-center justify-between text-xs text-slate-300 cursor-pointer">
                  <span>Include sliding-window timeline scan for longer videos (&gt;24 frames)</span>
                  <input
                    type="checkbox"
                    checked={includeWindows}
                    onChange={(e) => setIncludeWindows(e.target.checked)}
                    className="h-4 w-4 rounded border-slate-700 bg-slate-800 text-blue-600"
                  />
                </label>

                <Button
                  onClick={handleAnalyze}
                  disabled={!selectedFile || isProcessing}
                  className="w-full"
                  size="lg"
                >
                  {isProcessing ? (
                    <>
                      <Loader2 className="h-4 w-4 animate-spin" />
                      Extracting Landmarks & Running HandsCNN50...
                    </>
                  ) : (
                    <>
                      <Sparkles className="h-4 w-4" />
                      Recognize Sign Language
                    </>
                  )}
                </Button>
              </div>
            </CardContent>
          </Card>
        </div>

        {/* Right: Results, Landmarks & Probabilities (6 cols) */}
        <div className="space-y-6 lg:col-span-6">
          {!result && !isProcessing && (
            <Card className="flex min-h-[420px] flex-col items-center justify-center p-8 text-center">
              <div className="flex h-14 w-14 items-center justify-center rounded-2xl border border-violet-400/25 bg-violet-500/10 text-violet-300">
                <Hand className="h-7 w-7" />
              </div>
              <h3 className="mt-4 text-lg font-semibold text-white">Inference Results Will Appear Here</h3>
              <p className="mt-2 max-w-md text-sm text-slate-400">
                SignAI samples 16 evenly spaced frames across your video, normalizes detected 21-point
                hand skeletons into a <code className="font-mono text-blue-300">(16, 128)</code> tensor,
                and evaluates your trained PyTorch model.
              </p>
            </Card>
          )}

          {isProcessing && (
            <Card className="flex min-h-[420px] flex-col items-center justify-center gap-4 p-8 text-center">
              <Loader2 className="h-10 w-10 animate-spin text-blue-400" />
              <div>
                <p className="text-base font-semibold text-white">Processing Video Frames...</p>
                <p className="mt-1 text-xs text-slate-400">
                  Running OpenCV decoding, MediaPipe Hand Landmarker, and HandsCNN50 inference.
                </p>
              </div>
            </Card>
          )}

          {result && (
            <>
              <Card
                className={cn(
                  "overflow-hidden",
                  result.status === "no_hands_detected"
                    ? "border-amber-400/35"
                    : result.prediction?.accepted
                      ? "border-[#22D3EE]/40 shadow-cyan-glow"
                      : "border-amber-400/35"
                )}
              >
                <div
                  className={cn(
                    "h-[2px] w-full bg-gradient-to-r",
                    result.status === "no_hands_detected"
                      ? "from-amber-400 to-amber-500"
                      : result.prediction?.accepted
                        ? "from-[#22D3EE] to-[#8B5CF6]"
                        : "from-amber-400 to-rose-400"
                  )}
                />
                <CardHeader className="pb-3">
                  <div className="flex items-center justify-between gap-2">
                    <CardTitle className="text-base">2. Recognition Result</CardTitle>
                    <Badge
                      variant={
                        result.status === "no_hands_detected"
                          ? "warning"
                          : result.prediction?.accepted
                            ? "success"
                            : "warning"
                      }
                    >
                      {result.status === "no_hands_detected"
                        ? "No Hands Detected"
                        : result.prediction?.accepted
                          ? "High Confidence"
                          : "Below Threshold"}
                    </Badge>
                  </div>
                  <CardDescription>{result.message}</CardDescription>
                </CardHeader>
                <CardContent className="space-y-5">
                  {result.prediction ? (
                    <>
                      <div className="flex items-center justify-between gap-4 rounded-xl border border-white/[0.08] bg-gradient-to-br from-[#22D3EE]/[0.06] via-[#070B14] to-[#8B5CF6]/[0.08] p-5">
                        <div>
                          <p className="text-[11px] font-medium uppercase tracking-wider text-[#94A3B8]">
                            Predicted ASL Sign
                          </p>
                          <p className="mt-1 font-display text-3xl font-bold uppercase text-[#F8FAFC]">
                            {result.prediction.gloss}
                          </p>
                          <p className="mt-1 font-mono text-xs text-[#94A3B8] tabular-nums">
                            {!result.prediction.accepted
                              ? `Top raw candidate: ${result.prediction.raw_gloss} · `
                              : ""}
                            Model latency: {result.prediction.latency_ms} ms
                          </p>
                        </div>
                        <ConfidenceRing value={result.prediction.confidence} size={82} strokeWidth={6} />
                      </div>

                      <div className="space-y-2.5">
                        <p className="text-[11px] font-semibold uppercase tracking-wider text-[#94A3B8]">
                          Top-5 Class Probabilities
                        </p>
                        <div className="space-y-2">
                          {result.prediction.top_candidates.map((cand, idx) => {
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
                                    #{idx + 1} · {cand.gloss}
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
                      </div>
                    </>
                  ) : (
                    <div className="rounded-xl border border-amber-400/30 bg-amber-500/10 p-4 text-sm text-amber-200">
                      MediaPipe could not detect hands in the sampled frames. Ensure hands are clearly
                      visible and well lit.
                    </div>
                  )}

                  <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
                    <MiniMetric label="Total Frames" value={`${result.video_metadata.total_frames}`} />
                    <MiniMetric
                      label="Duration"
                      value={
                        result.video_metadata.duration_seconds !== null
                          ? `${result.video_metadata.duration_seconds}s`
                          : "—"
                      }
                    />
                    <MiniMetric label="Resolution" value={result.video_metadata.resolution ?? "—"} />
                    <MiniMetric
                      label="Frames w/ Hands"
                      value={`${result.video_metadata.frames_with_hands} / ${result.video_metadata.sampled_frames}`}
                    />
                    <MiniMetric
                      label="FPS"
                      value={result.video_metadata.fps !== null ? `${result.video_metadata.fps}` : "—"}
                    />
                    <MiniMetric
                      label="Total Time"
                      value={result.processing_time_ms ? `${result.processing_time_ms.toFixed(0)} ms` : "—"}
                    />
                  </div>
                </CardContent>
              </Card>

              <Card>
                <CardHeader className="pb-3">
                  <CardTitle className="text-base">3. Sampled 16-Frame Landmark Inspector</CardTitle>
                  <CardDescription>
                    Click any sampled frame (0–15) to inspect its extracted MediaPipe hand skeleton.
                  </CardDescription>
                </CardHeader>
                <CardContent className="space-y-4">
                  <div className="grid grid-cols-8 gap-1.5 sm:grid-cols-[repeat(16,minmax(0,1fr))]">
                    {result.sampled_frames.map((frame) => {
                      const active = frame.sequence_index === activeFrameIdx;
                      return (
                        <button
                          key={frame.sequence_index}
                          type="button"
                          onClick={() => setActiveFrameIdx(frame.sequence_index)}
                          className={cn(
                            "flex flex-col items-center rounded-lg border py-2 text-[10px] font-mono transition-all tabular-nums",
                            active
                              ? "border-[#8B5CF6] bg-[#8B5CF6]/20 text-[#F8FAFC] shadow-glow"
                              : frame.hands_detected >= 2
                                ? "border-[#22D3EE]/35 bg-[#22D3EE]/12 text-[#22D3EE] hover:border-[#22D3EE]/60"
                                : frame.hands_detected === 1
                                  ? "border-[#8B5CF6]/25 bg-[#8B5CF6]/10 text-violet-200 hover:border-[#8B5CF6]/50"
                                  : "border-white/[0.06] bg-[#070B14]/70 text-[#94A3B8]/60 hover:text-[#F8FAFC]"
                          )}
                          title={`Seq ${frame.sequence_index} (Frame #${frame.frame_index}): ${frame.hands_detected} hand(s)`}
                        >
                          <span>{frame.sequence_index}</span>
                          <span className="mt-0.5 text-[9px]">{frame.hands_detected}h</span>
                        </button>
                      );
                    })}
                  </div>

                  {activeSampledFrame && (
                    <div className="grid gap-4 rounded-xl border border-white/[0.07] bg-[#070B14]/90 p-4 sm:grid-cols-12 items-center">
                      <div className="relative aspect-video overflow-hidden rounded-lg border border-white/[0.07] bg-slate-950 sm:col-span-6">
                        <HandLandmarkOverlay
                          hands={activeSampledFrame.landmarks}
                          width={320}
                          height={180}
                          visible={true}
                          className="h-full w-full"
                        />
                        {activeSampledFrame.hands_detected === 0 && (
                          <div className="absolute inset-0 flex items-center justify-center text-xs text-slate-500">
                            Zero-padded (no hand)
                          </div>
                        )}
                      </div>
                      <div className="space-y-2 text-xs sm:col-span-6">
                        <p className="font-semibold text-white">
                          Sequence Position #{activeSampledFrame.sequence_index}
                        </p>
                        <p className="text-slate-400">
                          Source Video Frame:{" "}
                          <span className="font-mono text-slate-200 tabular-nums">
                            {activeSampledFrame.frame_index}
                          </span>
                        </p>
                        <p className="text-slate-400">
                          Hands Detected:{" "}
                          <span className="font-mono text-emerald-300 tabular-nums">
                            {activeSampledFrame.hands_detected}
                          </span>
                        </p>
                        <p className="text-slate-400">
                          Handedness:{" "}
                          <span className="font-mono text-blue-300">
                            {activeSampledFrame.handedness.length
                              ? activeSampledFrame.handedness.join(", ")
                              : "None (zero-filled)"}
                          </span>
                        </p>
                      </div>
                    </div>
                  )}
                </CardContent>
              </Card>

              {result.timeline_segments.length > 0 && (
                <Card>
                  <CardHeader className="pb-3">
                    <CardTitle className="text-base">Temporal Window Timeline</CardTitle>
                    <CardDescription>
                      16-frame sliding windows scanned across longer videos.
                    </CardDescription>
                  </CardHeader>
                  <CardContent className="space-y-2">
                    {result.timeline_segments.map((seg, i) => (
                      <div
                        key={i}
                        className="flex items-center justify-between rounded-xl border border-white/[0.06] bg-white/[0.025] px-3.5 py-2.5 text-xs"
                      >
                        <div className="flex items-center gap-2.5">
                          <Clock className="h-3.5 w-3.5 text-slate-400" />
                          <span className="font-mono text-slate-300 tabular-nums">
                            Frames {seg.start_frame}–{seg.end_frame}
                            {seg.start_seconds !== null && seg.end_seconds !== null
                              ? ` (${seg.start_seconds}s–${seg.end_seconds}s)`
                              : ""}
                          </span>
                        </div>
                        <div className="flex items-center gap-2">
                          <span className="font-semibold text-white">{seg.gloss}</span>
                          <Badge variant={seg.accepted ? "success" : "secondary"} className="font-mono tabular-nums">
                            {formatConfidence(seg.confidence)}
                          </Badge>
                        </div>
                      </div>
                    ))}
                  </CardContent>
                </Card>
              )}

              {result.video_metadata.insufficient_frames && (
                <div className="flex items-center gap-2 rounded-xl border border-amber-400/25 bg-amber-500/10 p-3 text-xs text-amber-200">
                  <CheckCircle2 className="h-4 w-4 shrink-0 text-amber-400" />
                  Note: Video has fewer than 16 native frames ({result.video_metadata.total_frames}),
                  so uniform resampling duplicated frames to build the required (16, 128) input tensor.
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
}

function MiniMetric({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-xl border border-white/[0.06] bg-white/[0.02] p-3">
      <p className="text-[11px] text-slate-400">{label}</p>
      <p className="mt-1 font-mono text-sm font-semibold text-white tabular-nums">{value}</p>
    </div>
  );
}
