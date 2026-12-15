import { Link } from "react-router-dom";
import { ArrowRight, BrainCircuit, Compass, Database, Lightbulb, Target } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

const FUTURE_ROADMAP = [
  {
    title: "Multimodal Pose + Face + Hand Fusion",
    detail:
      "Extend live inference to combine body posture, facial expressions, and blendshapes (already explored in multimodal_fusion_top50_best.pt) for non-manual ASL grammar markers.",
  },
  {
    title: "Continuous Sign Spotting & Sentence Assembly",
    detail:
      "Add transition segmentation and lightweight language-model post-processing to convert streams of isolated glosses into fluent English sentences.",
  },
  {
    title: "Expanded Vocabulary (WLASL300 → WLASL2000)",
    detail:
      "Scale beyond the Top-50 most frequent signs by leveraging metric learning, temporal augmentation, and higher-frame-rate video sampling.",
  },
  {
    title: "Edge CoreML / ONNX Acceleration",
    detail:
      "Export HandsCNN50 to CoreML / ONNX Runtime for ultra-low-latency execution on Apple Silicon Neural Engine and browser WebGPU.",
  },
];

export function AboutPage() {
  return (
    <div className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8 space-y-8">
      <div className="max-w-3xl space-y-3">
        <Badge variant="violet">Case Study &amp; Research Scope</Badge>
        <h1 className="font-display text-3xl font-bold tracking-tight text-[#F8FAFC] sm:text-4xl">
          About SignAI:{" "}
          <span className="bg-gradient-to-r from-[#F8FAFC] via-[#22D3EE] to-[#8B5CF6] bg-clip-text text-transparent">
            Real-Time Sign Language Recognition
          </span>
        </h1>
        <p className="text-base leading-relaxed text-[#94A3B8]">
          An end-to-end computer vision and deep learning platform designed to translate American
          Sign Language (ASL) gestures into readable English glosses using sparse, privacy-preserving
          hand skeleton kinematics rather than raw pixel classification.
        </p>
      </div>

      {/* Problem & Solution */}
      <div className="grid gap-6 md:grid-cols-2">
        <Card className="overflow-hidden border-white/[0.08]">
          <div className="h-[2px] w-full bg-gradient-to-r from-[#8B5CF6] to-transparent" />
          <CardHeader>
            <div className="flex items-center gap-3">
              <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-[#8B5CF6]/30 bg-[#070B14] text-[#8B5CF6]">
                <Target className="h-5 w-5" />
              </div>
              <CardTitle>Problem Statement</CardTitle>
            </div>
          </CardHeader>
          <CardContent className="space-y-3 text-sm leading-relaxed text-[#F8FAFC]/90">
            <p>
              Over 70 million deaf and hard-of-hearing individuals worldwide rely on sign language as
              their primary mode of communication, yet everyday digital tools and public services
              rarely understand signed communication natively.
            </p>
            <p className="text-[#94A3B8]">
              End-to-end RGB video classifiers are computationally expensive, sensitive to cluttered
              backgrounds and lighting, and struggle to run smoothly in real time on consumer laptops.
            </p>
          </CardContent>
        </Card>

        <Card className="overflow-hidden border-white/[0.08]">
          <div className="h-[2px] w-full bg-gradient-to-r from-[#22D3EE] to-transparent" />
          <CardHeader>
            <div className="flex items-center gap-3">
              <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-[#22D3EE]/30 bg-[#070B14] text-[#22D3EE]">
                <Lightbulb className="h-5 w-5" />
              </div>
              <CardTitle>Proposed Solution</CardTitle>
            </div>
          </CardHeader>
          <CardContent className="space-y-3 text-sm leading-relaxed text-[#F8FAFC]/90">
            <p>
              SignAI decouples visual perception from temporal gesture classification. MediaPipe Hand
              Landmarker extracts 21 3D landmarks per hand, which are normalized relative to wrist
              origin and palm scale before entering a compact 1D Convolutional Neural Network.
            </p>
            <p className="text-[#94A3B8]">
              Operating on <code className="font-mono text-[#22D3EE]">(16, 128)</code> kinematic
              sequences eliminates background bias, preserves user privacy, and delivers millisecond
              inference latency on Apple Silicon.
            </p>
          </CardContent>
        </Card>
      </div>

      {/* Objective, Dataset & Model */}
      <div className="grid gap-6 lg:grid-cols-3">
        <Card className="overflow-hidden">
          <div className="h-[2px] w-full bg-gradient-to-r from-[#22D3EE]/70 to-transparent" />
          <CardHeader>
            <div className="flex items-center gap-3">
              <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-white/[0.08] bg-[#070B14] text-[#22D3EE]">
                <Compass className="h-5 w-5" />
              </div>
              <CardTitle className="text-lg">Project Objective</CardTitle>
            </div>
          </CardHeader>
          <CardContent className="text-sm leading-relaxed text-[#94A3B8]">
            Deliver a responsive, production-style web platform connecting live browser webcam
            streams and uploaded video clips directly to the trained{" "}
            <code className="font-mono text-[#22D3EE]">hands_cnn_top50_best.pt</code> PyTorch
            model with transparent confidence gating and real-time landmark feedback.
          </CardContent>
        </Card>

        <Card className="overflow-hidden">
          <div className="h-[2px] w-full bg-gradient-to-r from-[#8B5CF6]/70 to-transparent" />
          <CardHeader>
            <div className="flex items-center gap-3">
              <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-white/[0.08] bg-[#070B14] text-[#8B5CF6]">
                <Database className="h-5 w-5" />
              </div>
              <CardTitle className="text-lg">WLASL Dataset Pipeline</CardTitle>
            </div>
          </CardHeader>
          <CardContent className="text-sm leading-relaxed text-[#94A3B8]">
            Curated from WLASL (2,000 glosses, 21,083 annotations) down to WLASL300 (2,654
            available MP4 clips; 2,172 aligned landmark sequences) and stratified across the Top-50
            highest-frequency classes (346 train / 74 val / 75 test videos).
          </CardContent>
        </Card>

        <Card className="overflow-hidden">
          <div className="h-[2px] w-full bg-gradient-to-r from-[#22D3EE]/70 to-[#8B5CF6]/70" />
          <CardHeader>
            <div className="flex items-center gap-3">
              <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-white/[0.08] bg-[#070B14] text-[#22D3EE]">
                <BrainCircuit className="h-5 w-5" />
              </div>
              <CardTitle className="text-lg">Temporal 1D-CNN Architecture</CardTitle>
            </div>
          </CardHeader>
          <CardContent className="text-sm leading-relaxed text-[#94A3B8]">
            Three 1D convolutional blocks (128 → 256 → 256 channels, BatchNorm, ReLU, Dropout)
            followed by global AdaptiveAvgPool1d and a 2-layer MLP head (385,330 trainable
            parameters), trained with class-weighted CrossEntropyLoss and AdamW.
          </CardContent>
        </Card>
      </div>

      {/* Future Improvements */}
      <Card className="overflow-hidden">
        <div className="h-[2px] w-full bg-gradient-to-r from-[#22D3EE]/60 via-[#8B5CF6]/60 to-transparent" />
        <CardHeader>
          <CardTitle>Future Roadmap &amp; Research Directions</CardTitle>
        </CardHeader>
        <CardContent className="grid gap-4 sm:grid-cols-2">
          {FUTURE_ROADMAP.map((item, idx) => (
            <div
              key={item.title}
              className="rounded-xl border border-white/[0.07] bg-[#070B14]/75 p-4 space-y-2 transition-colors hover:border-[#8B5CF6]/35"
            >
              <div className="flex items-center gap-2.5">
                <span
                  className={
                    idx % 2 === 0
                      ? "inline-flex h-6 w-6 items-center justify-center rounded-md border border-[#22D3EE]/30 bg-[#22D3EE]/12 font-mono text-[11px] font-bold text-[#22D3EE]"
                      : "inline-flex h-6 w-6 items-center justify-center rounded-md border border-[#8B5CF6]/30 bg-[#8B5CF6]/15 font-mono text-[11px] font-bold text-violet-200"
                  }
                >
                  0{idx + 1}
                </span>
                <p className="font-grotesk text-sm font-semibold text-[#F8FAFC]">{item.title}</p>
              </div>
              <p className="text-xs leading-relaxed text-[#94A3B8]">{item.detail}</p>
            </div>
          ))}
        </CardContent>
      </Card>

      <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-[#8B5CF6]/25 bg-gradient-to-r from-[#111B2E] via-[#131d33] to-[#111B2E] p-6 shadow-glow">
        <div>
          <h3 className="font-display text-lg font-semibold text-[#F8FAFC]">Experience SignAI Live</h3>
          <p className="text-sm text-[#94A3B8]">
            Launch real-time webcam recognition or test any WLASL sample clip.
          </p>
        </div>
        <div className="flex flex-wrap gap-3">
          <Button asChild>
            <Link to="/live">
              Try Live Recognition
              <ArrowRight className="h-4 w-4" />
            </Link>
          </Button>
          <Button asChild variant="secondary">
            <Link to="/upload">Upload Test Video</Link>
          </Button>
        </div>
      </div>
    </div>
  );
}
