import { useEffect, useMemo, useState } from "react";
import {
  ArrowRight,
  BrainCircuit,
  Cpu,
  Database,
  Hand,
  Layers,
  Search,
  Sparkles,
  Video,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { api } from "@/lib/api";
import { cn, formatConfidence } from "@/lib/utils";
import type { ModelInfoResponse, VocabularyClass } from "@/types/signai";

const PIPELINE_STAGES = [
  {
    id: "video",
    title: "Video Input",
    sub: "Webcam / MP4 / MOV",
    detail: "Captures live browser WebRTC frames (~13 FPS) or samples 16 uniform frames from uploaded clips.",
    shape: "(H, W, 3) RGB",
    icon: Video,
    tone: "cyan" as const,
  },
  {
    id: "opencv",
    title: "OpenCV",
    sub: "Decode & Resize",
    detail: "Decodes frame buffers, converts BGR→RGB, and applies aspect-preserving resize (max 512px).",
    shape: "≤ 512 px max",
    icon: Layers,
    tone: "violet" as const,
  },
  {
    id: "mediapipe",
    title: "MediaPipe",
    sub: "hand_landmarker.task",
    detail: "Runs MediaPipe HandLandmarker (num_hands=2, conf=0.35) to localize 21 3D joints per hand.",
    shape: "2 × (21, 3)",
    icon: Hand,
    tone: "cyan" as const,
  },
  {
    id: "extract",
    title: "Landmark Sort",
    sub: "Spatial Ordering",
    detail: "Sorts detected hands left-to-right by wrist X (LM[0]), zero-fills missing slots, and builds 2 presence flags.",
    shape: "(2, 21, 3) + (2,)",
    icon: Sparkles,
    tone: "violet" as const,
  },
  {
    id: "normalize",
    title: "Normalization",
    sub: "Wrist + Z-Score",
    detail: "Translates relative to wrist LM[0], scales by palm vector ||LM[9]|| (min 0.01), and standardizes using hands_mean.npy & hands_std.npy.",
    shape: "(16, 128) float32",
    icon: Database,
    tone: "cyan" as const,
  },
  {
    id: "cnn",
    title: "PyTorch CNN",
    sub: "HandsCNN50",
    detail: "3-stage Temporal 1D-CNN (128→128→256→256 channels, k=3) + AdaptiveAvgPool1d(1) + MLP classifier head (385,330 params).",
    shape: "(1, 50) logits",
    icon: BrainCircuit,
    tone: "violet" as const,
  },
  {
    id: "output",
    title: "Predicted Sign",
    sub: "Softmax Top-50",
    detail: "Applies softmax probabilities, threshold gating, and temporal smoothing across the 50 mapped ASL glosses.",
    shape: "Gloss + Conf",
    icon: Cpu,
    tone: "cyan" as const,
  },
];

export function ModelInfoPage() {
  const [info, setInfo] = useState<ModelInfoResponse | null>(null);
  const [vocab, setVocab] = useState<VocabularyClass[]>([]);
  const [selectedStage, setSelectedStage] = useState<string>("normalize");
  const [searchQuery, setSearchQuery] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setLoading(true);
    Promise.all([api.getModelInfo(), api.getVocabulary().catch(() => null)])
      .then(([modelRes, vocabRes]) => {
        setInfo(modelRes);
        if (vocabRes?.classes) {
          setVocab(vocabRes.classes);
        }
      })
      .catch((err) => {
        setError(err instanceof Error ? err.message : "Could not load model metadata.");
      })
      .finally(() => {
        setLoading(false);
      });
  }, []);

  const filteredVocab = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return vocab;
    return vocab.filter(
      (item) =>
        item.gloss.toLowerCase().includes(q) ||
        String(item.output_index).includes(q) ||
        String(item.original_wlasl_index).includes(q)
    );
  }, [vocab, searchQuery]);

  const activeStageObj =
    PIPELINE_STAGES.find((s) => s.id === selectedStage) ?? PIPELINE_STAGES[4];

  return (
    <div className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8 space-y-8">
      <div>
        <Badge variant="default" className="mb-2">
          System &amp; Model Architecture
        </Badge>
        <h1 className="font-display text-2xl font-bold tracking-tight text-[#F8FAFC] sm:text-3xl">
          Technology &amp; Inference Pipeline
        </h1>
        <p className="mt-1.5 text-sm text-[#94A3B8]">
          Deterministic data flow from raw webcam/video frames to PyTorch Top-50 ASL gloss classification.
        </p>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/35 bg-rose-500/10 p-4 text-sm text-rose-200">
          {error}
        </div>
      )}

      {/* Interactive Pipeline Architecture Diagram */}
      <Card>
        <CardHeader>
          <CardTitle>End-to-End Inference Architecture</CardTitle>
          <CardDescription>
            Select any pipeline stage to inspect exact tensor shapes and normalization rules.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-6">
          <div className="flex flex-col gap-3 lg:flex-row lg:items-stretch">
            {PIPELINE_STAGES.map((stage, idx) => {
              const Icon = stage.icon;
              const isSelected = stage.id === selectedStage;
              const isCyan = stage.tone === "cyan";
              return (
                <div key={stage.id} className="flex flex-1 items-center gap-2">
                  <button
                    type="button"
                    onClick={() => setSelectedStage(stage.id)}
                    className={cn(
                      "flex h-full w-full flex-col justify-between rounded-xl border p-3.5 text-left transition-all duration-150",
                      isSelected
                        ? isCyan
                          ? "border-[#22D3EE]/55 bg-[#22D3EE]/12 shadow-cyan-glow"
                          : "border-[#8B5CF6]/55 bg-[#8B5CF6]/15 shadow-glow"
                        : "border-white/[0.08] bg-[#070B14]/70 hover:border-white/[0.16]"
                    )}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <Icon className={cn("h-4 w-4", isCyan ? "text-[#22D3EE]" : "text-[#8B5CF6]")} />
                      <span
                        className={cn(
                          "font-mono text-[10px] font-bold",
                          isSelected
                            ? isCyan
                              ? "text-[#22D3EE]"
                              : "text-violet-200"
                            : "text-[#94A3B8]"
                        )}
                      >
                        0{idx + 1}
                      </span>
                    </div>
                    <div className="mt-3">
                      <p className="font-grotesk text-xs font-semibold text-[#F8FAFC]">{stage.title}</p>
                      <p className="mt-0.5 text-[11px] text-[#94A3B8]">{stage.sub}</p>
                    </div>
                    <p
                      className={cn(
                        "mt-2 font-mono text-[10px]",
                        isCyan ? "text-[#22D3EE]" : "text-violet-300"
                      )}
                    >
                      {stage.shape}
                    </p>
                  </button>
                  {idx < PIPELINE_STAGES.length - 1 && (
                    <ArrowRight className="hidden h-4 w-4 shrink-0 text-[#94A3B8]/50 lg:block" />
                  )}
                </div>
              );
            })}
          </div>

          <div
            className={cn(
              "rounded-xl border p-5 transition-colors",
              activeStageObj.tone === "cyan"
                ? "border-[#22D3EE]/30 bg-[#070B14]/85"
                : "border-[#8B5CF6]/30 bg-[#070B14]/85"
            )}
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2.5">
                <activeStageObj.icon
                  className={cn(
                    "h-5 w-5",
                    activeStageObj.tone === "cyan" ? "text-[#22D3EE]" : "text-[#8B5CF6]"
                  )}
                />
                <h3 className="font-grotesk text-base font-semibold text-[#F8FAFC]">
                  {activeStageObj.title}
                </h3>
                <Badge variant={activeStageObj.tone === "cyan" ? "default" : "violet"} className="font-mono">
                  {activeStageObj.shape}
                </Badge>
              </div>
              <span className="text-xs text-[#94A3B8]">{activeStageObj.sub}</span>
            </div>
            <p className="mt-2 text-sm leading-relaxed text-[#94A3B8]">{activeStageObj.detail}</p>
          </div>
        </CardContent>
      </Card>

      {/* Feature Normalization & CNN Layer Breakdown */}
      {loading && !info ? (
        <div className="grid gap-6 lg:grid-cols-12">
          <Skeleton className="h-80 lg:col-span-6 rounded-2xl" />
          <Skeleton className="h-80 lg:col-span-6 rounded-2xl" />
        </div>
      ) : (
        <div className="grid gap-6 lg:grid-cols-12">
          <Card className="lg:col-span-6">
            <CardHeader>
              <CardTitle className="text-lg">128-Feature Extraction &amp; Normalization</CardTitle>
              <CardDescription>
                Exact mathematical parity with <code className="font-mono">04_multimodal_processing.ipynb</code> &amp;{" "}
                <code className="font-mono">07_realtimewebcaminference.ipynb</code>.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-4 text-sm">
              <div className="rounded-xl border border-white/[0.08] bg-[#070B14]/85 p-4 font-mono text-xs text-[#F8FAFC] space-y-1.5">
                <p className="text-[#22D3EE]">
                  Feature Vector = 2 hands × 21 landmarks × 3 coords (X,Y,Z) + 2 presence = 128
                </p>
                <p className="text-[#94A3B8]">1. Sort detected hands left-to-right by wrist X (landmark[0].x)</p>
                <p className="text-[#94A3B8]">2. Wrist translation: hand = hand - hand[0]</p>
                <p className="text-[#94A3B8]">3. Palm scale: hand = hand / max(||hand[9]||, 0.01)</p>
                <p className="text-[#94A3B8]">4. Standardization: hand = (hand - hands_mean) / hands_std</p>
                <p className="text-[#94A3B8]">5. Missing hand slots stay 0.0 with presence indicator = 0.0</p>
              </div>

              {info?.preprocessing && (
                <div className="grid gap-3 sm:grid-cols-2">
                  <div className="rounded-xl border border-white/[0.08] bg-[#070B14]/75 p-3.5">
                    <p className="text-xs font-medium text-[#94A3B8]">hands_mean.npy (X, Y, Z)</p>
                    <p className="mt-1.5 font-mono text-xs text-[#22D3EE]">
                      {info.preprocessing.hands_mean
                        ? `[${info.preprocessing.hands_mean.map((v) => v.toFixed(4)).join(", ")}]`
                        : "Not available"}
                    </p>
                  </div>
                  <div className="rounded-xl border border-white/[0.08] bg-[#070B14]/75 p-3.5">
                    <p className="text-xs font-medium text-[#94A3B8]">hands_std.npy (X, Y, Z)</p>
                    <p className="mt-1.5 font-mono text-xs text-violet-300">
                      {info.preprocessing.hands_std
                        ? `[${info.preprocessing.hands_std.map((v) => v.toFixed(4)).join(", ")}]`
                        : "Not available"}
                    </p>
                  </div>
                </div>
              )}
            </CardContent>
          </Card>

          <Card className="lg:col-span-6">
            <CardHeader>
              <div className="flex items-center justify-between gap-2">
                <div>
                  <CardTitle className="text-lg">HandsCNN50 Architecture</CardTitle>
                  <CardDescription>
                    Active checkpoint:{" "}
                    <code className="font-mono">
                      {info?.model_architecture?.checkpoint_file ?? "hands_cnn_top50_best.pt"}
                    </code>
                  </CardDescription>
                </div>
                <Badge variant="violet" className="font-mono">
                  {info?.model_architecture?.parameter_count
                    ? `${info.model_architecture.parameter_count.toLocaleString()} params`
                    : "PyTorch"}
                </Badge>
              </div>
            </CardHeader>
            <CardContent className="space-y-3">
              {(info?.model_architecture?.layers ?? []).map((layer, idx) => (
                <div
                  key={idx}
                  className="flex flex-col gap-1 rounded-xl border border-white/[0.07] bg-[#070B14]/75 px-4 py-2.5 sm:flex-row sm:items-center sm:justify-between"
                >
                  <span className="text-xs font-semibold text-[#F8FAFC]">{layer.stage}</span>
                  <span
                    className={cn(
                      "font-mono text-xs",
                      idx % 2 === 0 ? "text-[#22D3EE]" : "text-violet-300"
                    )}
                  >
                    {layer.spec ?? layer.shape}
                  </span>
                </div>
              ))}

              <div className="grid grid-cols-3 gap-3 pt-2">
                <div className="rounded-xl border border-white/[0.08] bg-[#070B14]/75 p-3">
                  <p className="text-[11px] text-[#94A3B8]">Best Epoch</p>
                  <p className="mt-1 font-mono text-sm font-bold text-[#22D3EE]">
                    {info?.model_architecture?.checkpoint_epoch ?? "Not available"}
                  </p>
                </div>
                <div className="rounded-xl border border-white/[0.08] bg-[#070B14]/75 p-3">
                  <p className="text-[11px] text-[#94A3B8]">Val Macro-F1</p>
                  <p className="mt-1 font-mono text-sm font-bold text-emerald-300">
                    {info?.model_architecture?.checkpoint_val_macro_f1 !== null &&
                    info?.model_architecture?.checkpoint_val_macro_f1 !== undefined
                      ? formatConfidence(info.model_architecture.checkpoint_val_macro_f1)
                      : "Not available"}
                  </p>
                </div>
                <div className="rounded-xl border border-white/[0.08] bg-[#070B14]/75 p-3">
                  <p className="text-[11px] text-[#94A3B8]">Device</p>
                  <p className="mt-1 font-mono text-sm font-bold uppercase text-violet-300">
                    {info?.model_architecture?.device ?? "—"}
                  </p>
                </div>
              </div>
            </CardContent>
          </Card>
        </div>
      )}

      {/* Dataset Summary + 50-Class Vocabulary */}
      <Card>
        <CardHeader className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <CardTitle className="text-lg">Top-50 Mapped ASL Sign Vocabulary</CardTitle>
            <CardDescription>
              Exact output indices (0–49) reconstructed from checkpoint{" "}
              <code className="font-mono">top_classes</code> &amp;{" "}
              <code className="font-mono">idx_to_class.json</code>.
            </CardDescription>
          </div>
          <div className="relative w-full sm:w-64">
            <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-[#94A3B8]" />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search sign gloss or ID..."
              className="w-full rounded-xl border border-white/[0.1] bg-[#070B14] py-2 pl-9 pr-3 text-sm text-[#F8FAFC] placeholder:text-[#94A3B8]/60 focus:border-[#22D3EE]/60 focus:outline-none"
            />
          </div>
        </CardHeader>
        <CardContent>
          {loading && vocab.length === 0 ? (
            <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4 md:grid-cols-5 lg:grid-cols-6">
              {Array.from({ length: 18 }).map((_, i) => (
                <Skeleton key={i} className="h-9 w-full rounded-xl" />
              ))}
            </div>
          ) : filteredVocab.length === 0 ? (
            <p className="py-6 text-center text-sm text-[#94A3B8]">
              {vocab.length === 0
                ? "Vocabulary unavailable while backend is disconnected."
                : `No signs matching "${searchQuery}".`}
            </p>
          ) : (
            <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4 md:grid-cols-5 lg:grid-cols-6">
              {filteredVocab.map((item) => {
                const isCyan = item.output_index % 2 === 0;
                return (
                  <div
                    key={item.output_index}
                    className="flex items-center justify-between rounded-xl border border-white/[0.07] bg-[#070B14]/75 px-3 py-2 transition-colors hover:border-[#8B5CF6]/35"
                  >
                    <span className="flex items-center gap-1.5 truncate text-sm font-medium text-[#F8FAFC]">
                      <span
                        className={cn(
                          "h-1.5 w-1.5 shrink-0 rounded-full",
                          isCyan ? "bg-[#22D3EE]" : "bg-[#8B5CF6]"
                        )}
                      />
                      <span className="truncate">{item.gloss}</span>
                    </span>
                    <span
                      className={cn(
                        "ml-2 font-mono text-[11px]",
                        isCyan ? "text-[#22D3EE]" : "text-violet-300"
                      )}
                    >
                      #{item.output_index}
                    </span>
                  </div>
                );
              })}
            </div>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
