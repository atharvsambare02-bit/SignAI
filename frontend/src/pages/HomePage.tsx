import { useEffect, useRef, useState } from "react";
import { Link, useLocation } from "react-router-dom";
import { motion, useInView } from "framer-motion";
import {
  Activity,
  ArrowRight,
  BrainCircuit,
  Camera,
  CheckCircle2,
  Code2,
  Cpu,
  Eye,
  FileVideo2,
  Hand,
  Layers,
  Network,
  ScanLine,
  Sparkles,
} from "lucide-react";
import { HeroHandIllustration } from "@/components/HeroHandIllustration";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { api } from "@/lib/api";
import type { ModelInfoResponse } from "@/types/signai";

const HOW_IT_WORKS_STEPS = [
  {
    step: "STEP 01",
    title: "HAND DETECTION",
    description:
      "Advanced hand landmark detection identifies important hand positions and movements.",
    icon: Hand,
  },
  {
    step: "STEP 02",
    title: "AI PROCESSING",
    description:
      "Deep learning models analyze gesture sequences and extract meaningful patterns.",
    icon: BrainCircuit,
  },
  {
    step: "STEP 03",
    title: "SIGN RECOGNITION",
    description:
      "The AI predicts the corresponding sign and displays the result in real time.",
    icon: ScanLine,
  },
];

const TECH_STACK = [
  {
    name: "Python",
    description: "FastAPI inference APIs, async WebSocket streaming, and feature pipeline runtime.",
    icon: Code2,
  },
  {
    name: "PyTorch",
    description: "Trained HandsCNN50 model executing low-latency tensor evaluation on MPS & CPU.",
    icon: Cpu,
  },
  {
    name: "MediaPipe",
    description: "21-point 3D hand skeleton tracking with two-hand spatial coordinate extraction.",
    icon: Hand,
  },
  {
    name: "OpenCV",
    description: "Real-time webcam capture, aspect resizing, and uniform video clip frame sampling.",
    icon: Camera,
  },
  {
    name: "CNN",
    description: "1D Temporal Convolutional network (385,330 params) serving live Top-50 ASL glosses.",
    icon: Layers,
  },
  {
    name: "BiLSTM",
    description: "Bidirectional LSTM & CNN-BiLSTM sequence models trained in WLASL benchmarks.",
    icon: Network,
  },
  {
    name: "Computer Vision",
    description: "Wrist-origin translation and palm-scale normalization invariant to background noise.",
    icon: Eye,
  },
  {
    name: "Deep Learning",
    description: "Macro-F1 checkpoint selection, Z-score feature scaling, and probability smoothing.",
    icon: Sparkles,
  },
];

function AnimatedCount({ value, inView }: { value: number; inView: boolean }) {
  const [display, setDisplay] = useState(0);

  useEffect(() => {
    if (!inView) return;
    let rafId = 0;
    const duration = 1100;
    const start = performance.now();

    const step = (now: number) => {
      const elapsed = now - start;
      const progress = Math.min(1, elapsed / duration);
      const eased = 1 - Math.pow(1 - progress, 3);
      setDisplay(Math.round(value * eased));
      if (progress < 1) {
        rafId = requestAnimationFrame(step);
      }
    };

    rafId = requestAnimationFrame(step);
    return () => cancelAnimationFrame(rafId);
  }, [value, inView]);

  return <>{display.toLocaleString()}</>;
}

export function HomePage() {
  const [modelInfo, setModelInfo] = useState<ModelInfoResponse | null>(null);
  const [loadingStats, setLoadingStats] = useState(true);
  const location = useLocation();
  const metricsRef = useRef<HTMLDivElement | null>(null);
  const metricsInView = useInView(metricsRef, { once: true, amount: 0.25 });

  useEffect(() => {
    let active = true;
    api
      .getModelInfo()
      .then((res) => {
        if (active) setModelInfo(res);
      })
      .catch(() => {
        if (active) setModelInfo(null);
      })
      .finally(() => {
        if (active) setLoadingStats(false);
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (location.hash) {
      const id = location.hash.replace("#", "");
      const timer = window.setTimeout(() => {
        document.getElementById(id)?.scrollIntoView({ behavior: "smooth", block: "start" });
      }, 120);
      return () => window.clearTimeout(timer);
    }
  }, [location.hash]);

  const wlaslClasses =
    typeof modelInfo?.dataset?.dataset_config?.number_of_classes === "number"
      ? modelInfo.dataset.dataset_config.number_of_classes
      : 300;
  const activeClasses = modelInfo?.model_architecture?.num_classes ?? 50;
  const videoSamples = modelInfo?.preprocessing?.config?.num_videos ?? 2172;
  const sequenceLength = modelInfo?.model_architecture?.sequence_length ?? 16;
  const handsSupported = modelInfo?.preprocessing?.num_hands ?? 2;
  const epoch = modelInfo?.model_architecture?.checkpoint_epoch;
  const device = modelInfo?.model_architecture?.device;

  return (
    <div className="relative overflow-hidden bg-grid-navy">
      {/* Subtle animated ambient light fields */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute -top-28 left-1/2 h-[540px] w-[960px] -translate-x-1/2 rounded-full bg-gradient-to-tr from-[#8B5CF6]/18 via-[#22D3EE]/12 to-transparent blur-3xl animate-aurora-drift"
      />

      {/* Abstract subtle floating geometric particles */}
      {[
        { left: "7%", top: "140px", size: "h-2.5 w-2.5", color: "bg-[#22D3EE]/45", delay: 0 },
        { left: "16%", top: "460px", size: "h-2 w-2", color: "bg-[#8B5CF6]/50", delay: 1.2 },
        { left: "88%", top: "110px", size: "h-3 w-3", color: "border border-[#8B5CF6]/45 bg-[#8B5CF6]/15", delay: 0.7 },
        { left: "92%", top: "520px", size: "h-2 w-2", color: "bg-[#22D3EE]/40", delay: 1.9 },
      ].map((p, idx) => (
        <motion.div
          key={idx}
          aria-hidden="true"
          animate={{ y: [0, -10, 0], opacity: [0.45, 0.85, 0.45] }}
          transition={{ duration: 5 + idx, repeat: Infinity, delay: p.delay, ease: "easeInOut" }}
          className={`pointer-events-none hidden lg:block absolute rounded-full ${p.size} ${p.color}`}
          style={{ left: p.left, top: p.top }}
        />
      ))}

      {/* 3. HERO SECTION */}
      <section className="relative mx-auto max-w-7xl px-4 pb-20 pt-10 sm:px-6 lg:px-8 lg:pb-28 lg:pt-16">
        <div className="grid items-center gap-12 lg:grid-cols-12 lg:gap-10">
          <motion.div
            initial={{ opacity: 0, y: 18 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.5, ease: [0.16, 1, 0.3, 1] }}
            className="lg:col-span-6 space-y-6"
          >
            <div className="inline-flex items-center gap-2.5 rounded-full border border-[#8B5CF6]/35 bg-[#111B2E]/90 px-3.5 py-1.5 shadow-[0_0_24px_-8px_rgba(139,92,246,0.45)]">
              <span className="relative flex h-2 w-2">
                <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-[#22D3EE] opacity-70" />
                <span className="relative inline-flex h-2 w-2 rounded-full bg-[#22D3EE]" />
              </span>
              <span className="font-mono text-[11px] font-semibold tracking-widest text-[#F8FAFC]">
                AI-POWERED SIGN RECOGNITION
              </span>
            </div>

            <h1 className="font-display text-4xl font-bold tracking-tight text-[#F8FAFC] sm:text-5xl lg:text-[3.75rem] leading-[1.06]">
              Every Gesture{" "}
              <span className="bg-gradient-to-r from-[#F8FAFC] via-[#22D3EE] to-[#8B5CF6] bg-clip-text text-transparent">
                Has a Voice.
              </span>
            </h1>

            <p className="max-w-xl text-base leading-relaxed text-[#94A3B8] sm:text-lg">
              Experience the future of accessible communication with AI-powered real-time sign
              language recognition.
            </p>

            <div className="flex flex-wrap items-center gap-3.5 pt-2">
              <Button asChild size="lg" className="px-7">
                <Link to="/live">
                  Start Live Recognition
                  <ArrowRight className="h-4 w-4" />
                </Link>
              </Button>
              <Button asChild variant="secondary" size="lg" className="px-6">
                <Link to="/model">Discover the Technology</Link>
              </Button>
            </div>

            <div className="pt-1">
              <Link
                to="/upload"
                className="inline-flex items-center gap-2 text-xs font-medium text-[#94A3B8] transition-colors hover:text-[#22D3EE]"
              >
                <FileVideo2 className="h-3.5 w-3.5 text-[#8B5CF6]" />
                Or upload a recorded video file for sequence analysis →
              </Link>
            </div>

            <div className="flex flex-wrap items-center gap-x-6 gap-y-2 border-t border-white/[0.07] pt-5 text-xs font-medium text-[#94A3B8]">
              <span className="inline-flex items-center gap-2">
                <CheckCircle2 className="h-4 w-4 text-[#22D3EE]" />
                {epoch
                  ? `HandsCNN50 Ready (Epoch ${epoch} · Top-${activeClasses})`
                  : `HandsCNN50 Active (Top-${activeClasses} glosses)`}
              </span>
              <span className="inline-flex items-center gap-2">
                <Activity className="h-4 w-4 text-[#8B5CF6]" />
                {device ? `${device.toUpperCase()} Inference Engine` : "MediaPipe + PyTorch Live"}
              </span>
            </div>
          </motion.div>

          <motion.div
            initial={{ opacity: 0, y: 22 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.6, delay: 0.12, ease: [0.16, 1, 0.3, 1] }}
            className="lg:col-span-6"
          >
            <HeroHandIllustration />
          </motion.div>
        </div>
      </section>

      {/* 7. PROJECT METRICS (Animated on viewport entry) */}
      <section
        id="metrics"
        ref={metricsRef}
        className="scroll-mt-24 border-y border-white/[0.07] bg-[#0D1424]/75 backdrop-blur-sm"
      >
        <div className="mx-auto max-w-7xl px-4 py-14 sm:px-6 lg:px-8">
          <div className="mb-8 flex flex-col gap-2 sm:flex-row sm:items-end sm:justify-between">
            <div>
              <p className="font-mono text-xs font-semibold uppercase tracking-widest text-[#22D3EE]">
                Verified Project Metrics
              </p>
              <h2 className="mt-1 font-display text-2xl font-bold text-[#F8FAFC] sm:text-3xl">
                Built on Authentic WLASL300 Benchmarks
              </h2>
            </div>
            <Link
              to="/analytics"
              className="text-xs font-medium text-[#94A3B8] transition-colors hover:text-[#22D3EE]"
            >
              Inspect live evaluation metrics &amp; logs →
            </Link>
          </div>

          {loadingStats ? (
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
              {Array.from({ length: 4 }).map((_, i) => (
                <Skeleton key={i} className="h-32 w-full rounded-2xl" />
              ))}
            </div>
          ) : (
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
              {[
                {
                  target: wlaslClasses,
                  label: "Sign Classes",
                  sub: `WLASL300 dataset · Top-${activeClasses} active checkpoint`,
                  accent: "violet" as const,
                },
                {
                  target: videoSamples,
                  label: "Video Samples",
                  sub: "Aligned multimodal landmark sequences",
                  accent: "cyan" as const,
                },
                {
                  target: sequenceLength,
                  label: "Frames Per Sequence",
                  sub: "128 normalized spatial features per frame",
                  accent: "violet" as const,
                },
                {
                  target: handsSupported,
                  label: "Hands Supported",
                  sub: "Simultaneous 21-point 3D hand tracking",
                  accent: "cyan" as const,
                },
              ].map((stat, idx) => (
                <motion.div
                  key={stat.label}
                  initial={{ opacity: 0, y: 14 }}
                  whileInView={{ opacity: 1, y: 0 }}
                  viewport={{ once: true, amount: 0.3 }}
                  transition={{ duration: 0.4, delay: idx * 0.08 }}
                  className="group relative overflow-hidden rounded-2xl border border-white/[0.08] bg-[#111B2E]/90 p-6 transition-all duration-200 hover:-translate-y-0.5 hover:border-[#8B5CF6]/35"
                >
                  <div
                    className={
                      stat.accent === "cyan"
                        ? "absolute inset-x-0 top-0 h-[2px] bg-gradient-to-r from-[#22D3EE] to-transparent"
                        : "absolute inset-x-0 top-0 h-[2px] bg-gradient-to-r from-[#8B5CF6] to-transparent"
                    }
                  />
                  <p
                    className={
                      stat.accent === "cyan"
                        ? "font-display text-4xl font-bold tracking-tight text-[#22D3EE] tabular-nums"
                        : "font-display text-4xl font-bold tracking-tight text-[#F8FAFC] tabular-nums"
                    }
                  >
                    <AnimatedCount value={stat.target} inView={metricsInView} />
                  </p>
                  <p className="mt-2 font-display text-sm font-semibold text-[#F8FAFC]">
                    {stat.label}
                  </p>
                  <p className="mt-1 text-xs leading-relaxed text-[#94A3B8]">{stat.sub}</p>
                </motion.div>
              ))}
            </div>
          )}
        </div>
      </section>

      {/* 5. HOW IT WORKS (3-Step Horizontal Process) */}
      <section
        id="how-it-works"
        className="scroll-mt-24 relative mx-auto max-w-7xl px-4 py-20 sm:px-6 lg:px-8 lg:py-24"
      >
        <motion.div
          initial={{ opacity: 0, y: 16 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true, amount: 0.3 }}
          transition={{ duration: 0.45 }}
          className="mx-auto max-w-2xl text-center"
        >
          <span className="inline-flex items-center rounded-full border border-[#8B5CF6]/30 bg-[#111B2E] px-3 py-1 font-mono text-[11px] font-semibold uppercase tracking-widest text-violet-200">
            Inference Pipeline
          </span>
          <h2 className="mt-4 font-display text-3xl font-bold text-[#F8FAFC] sm:text-4xl">
            How SignAI Works
          </h2>
          <p className="mt-3 text-base text-[#94A3B8]">
            Three synchronized vision and deep-learning stages transform live hand motion into clear sign predictions.
          </p>
        </motion.div>

        <div className="relative mt-14 grid gap-6 lg:grid-cols-3">
          {/* Desktop gradient connecting rail */}
          <div
            aria-hidden="true"
            className="pointer-events-none hidden lg:block absolute left-[17%] right-[17%] top-12 h-[2px] bg-gradient-to-r from-[#22D3EE]/50 via-[#8B5CF6]/70 to-[#22D3EE]/50"
          />

          {HOW_IT_WORKS_STEPS.map(({ step, title, description, icon: Icon }, idx) => (
            <motion.div
              key={step}
              initial={{ opacity: 0, y: 20 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true, amount: 0.25 }}
              transition={{ duration: 0.45, delay: idx * 0.12 }}
              className="group relative rounded-2xl border border-white/[0.08] bg-[#111B2E]/90 p-7 transition-all duration-200 hover:-translate-y-1 hover:border-[#22D3EE]/40 hover:shadow-panel"
            >
              <div className="mb-6 flex items-center justify-between">
                <motion.div
                  animate={{ scale: [1, 1.05, 1] }}
                  transition={{ duration: 3.6, repeat: Infinity, delay: idx * 0.6 }}
                  className="relative z-10 flex h-12 w-12 items-center justify-center rounded-2xl border border-[#8B5CF6]/35 bg-[#0D1424] text-[#22D3EE] shadow-[0_0_24px_-6px_rgba(34,211,238,0.35)]"
                >
                  <Icon className="h-5 w-5" />
                </motion.div>
                <span className="font-mono text-xs font-semibold tracking-wider text-[#22D3EE]">
                  {step}
                </span>
              </div>

              <h3 className="font-display text-lg font-bold tracking-tight text-[#F8FAFC]">
                {title}
              </h3>
              <p className="mt-2.5 text-sm leading-relaxed text-[#94A3B8]">{description}</p>
            </motion.div>
          ))}
        </div>
      </section>

      {/* 6. TECHNOLOGY STACK */}
      <section
        id="technology"
        className="scroll-mt-24 relative mx-auto max-w-7xl px-4 pb-20 sm:px-6 lg:px-8 lg:pb-24"
      >
        <div className="mb-10 flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
          <div>
            <span className="inline-flex items-center rounded-full border border-[#22D3EE]/30 bg-[#111B2E] px-3 py-1 font-mono text-[11px] font-semibold uppercase tracking-widest text-[#22D3EE]">
              Technology Stack
            </span>
            <h2 className="mt-3 font-display text-3xl font-bold text-[#F8FAFC]">
              Engineered for Real-Time Precision
            </h2>
          </div>
          <Button asChild variant="outline" size="sm">
            <Link to="/model">
              Explore Full Architecture
              <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          </Button>
        </div>

        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {TECH_STACK.map(({ name, description, icon: Icon }, idx) => (
            <motion.div
              key={name}
              initial={{ opacity: 0, y: 14 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true, amount: 0.2 }}
              transition={{ duration: 0.35, delay: idx * 0.05 }}
              className="group relative rounded-2xl p-[1px] bg-gradient-to-br from-white/[0.1] to-white/[0.04] transition-all duration-300 hover:-translate-y-0.5 hover:from-[#8B5CF6]/65 hover:to-[#22D3EE]/65"
            >
              <div className="h-full rounded-[15px] bg-[#111B2E] p-5">
                <div className="mb-4 flex h-10 w-10 items-center justify-center rounded-xl border border-white/[0.08] bg-[#0D1424] text-[#22D3EE] transition-colors group-hover:border-[#8B5CF6]/40 group-hover:text-[#8B5CF6]">
                  <Icon className="h-5 w-5" />
                </div>
                <h3 className="font-display text-base font-semibold text-[#F8FAFC]">{name}</h3>
                <p className="mt-1.5 text-xs leading-relaxed text-[#94A3B8]">{description}</p>
              </div>
            </motion.div>
          ))}
        </div>
      </section>

      {/* 8. EDITORIAL ABOUT THE PROJECT */}
      <section
        id="about"
        className="scroll-mt-24 border-t border-white/[0.07] bg-[#0D1424]/70"
      >
        <div className="mx-auto max-w-7xl px-4 py-20 sm:px-6 lg:px-8 lg:py-24">
          <div className="grid items-center gap-12 lg:grid-cols-12">
            <motion.div
              initial={{ opacity: 0, y: 16 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true, amount: 0.3 }}
              transition={{ duration: 0.45 }}
              className="lg:col-span-6 space-y-5"
            >
              <span className="inline-flex items-center rounded-full border border-[#8B5CF6]/30 bg-[#111B2E] px-3 py-1 font-mono text-[11px] font-semibold uppercase tracking-widest text-violet-200">
                Our Mission
              </span>
              <h2 className="font-display text-3xl font-bold tracking-tight text-[#F8FAFC] sm:text-4xl leading-tight">
                Technology Should Bring{" "}
                <span className="bg-gradient-to-r from-[#22D3EE] to-[#8B5CF6] bg-clip-text text-transparent">
                  People Closer.
                </span>
              </h2>
              <p className="text-base leading-relaxed text-[#94A3B8]">
                SignAI explores how artificial intelligence and computer vision can make
                communication more accessible by recognizing sign language gestures in real time.
              </p>
              <p className="text-sm leading-relaxed text-[#94A3B8]">
                By processing sparse skeletal kinematics rather than raw pixel streams, SignAI respects
                signer privacy while running seamlessly across laptops, desktops, and Apple Silicon
                hardware.
              </p>
              <div className="flex flex-wrap gap-3 pt-2">
                <Button asChild size="default">
                  <Link to="/live">
                    Try Live Recognition
                    <ArrowRight className="h-4 w-4" />
                  </Link>
                </Button>
                <Button asChild variant="secondary" size="default">
                  <Link to="/about">Read Case Study</Link>
                </Button>
              </div>
            </motion.div>

            {/* Editorial Illustration Card */}
            <motion.div
              initial={{ opacity: 0, scale: 0.97 }}
              whileInView={{ opacity: 1, scale: 1 }}
              viewport={{ once: true, amount: 0.3 }}
              transition={{ duration: 0.5 }}
              className="lg:col-span-6"
            >
              <div className="relative overflow-hidden rounded-2xl border border-white/[0.09] bg-[#111B2E] p-6 shadow-panel">
                <svg
                  viewBox="0 0 520 280"
                  className="w-full h-auto"
                  role="img"
                  aria-label="Illustration symbolizing human sign gestures bridged through neural intelligence"
                >
                  <defs>
                    <linearGradient id="bridgeWave" x1="0%" y1="0%" x2="100%" y2="0%">
                      <stop offset="0%" stopColor="#22D3EE" />
                      <stop offset="50%" stopColor="#8B5CF6" />
                      <stop offset="100%" stopColor="#22D3EE" />
                    </linearGradient>
                    <radialGradient id="editorialGlow" cx="50%" cy="50%" r="50%">
                      <stop offset="0%" stopColor="#8B5CF6" stopOpacity="0.22" />
                      <stop offset="100%" stopColor="#111B2E" stopOpacity="0" />
                    </radialGradient>
                  </defs>

                  <rect width="520" height="280" rx="14" fill="#070B14" />
                  <circle cx="260" cy="140" r="140" fill="url(#editorialGlow)" />

                  {/* Left Human Gesture Constellation */}
                  <g stroke="#22D3EE" strokeWidth="2" strokeLinecap="round" fill="none" opacity="0.9">
                    <path d="M115 190 L95 145 L82 110" />
                    <path d="M115 190 L110 135 L108 92" />
                    <path d="M115 190 L128 134 L132 88" />
                    <path d="M115 190 L146 142 L156 102" />
                    <path d="M115 190 L160 156 L176 128" />
                  </g>
                  {[
                    [115, 190], [82, 110], [108, 92], [132, 88], [156, 102], [176, 128],
                  ].map(([cx, cy], idx) => (
                    <circle
                      key={`g-${idx}`}
                      cx={cx}
                      cy={cy}
                      r={idx === 0 ? 6 : 4}
                      fill={idx === 0 ? "#8B5CF6" : "#22D3EE"}
                      stroke="#070B14"
                      strokeWidth="2"
                    />
                  ))}

                  {/* Neural Communication Signal Waves */}
                  <path
                    d="M190 140 Q230 95, 265 140 T340 140"
                    fill="none"
                    stroke="url(#bridgeWave)"
                    strokeWidth="2.5"
                    strokeDasharray="6 4"
                  />
                  <path
                    d="M190 140 Q230 185, 265 140 T340 140"
                    fill="none"
                    stroke="url(#bridgeWave)"
                    strokeWidth="1.5"
                    opacity="0.45"
                  />

                  {/* Right AI Recognition Output Pill Cards */}
                  <g transform="translate(348, 76)">
                    <rect
                      width="136"
                      height="38"
                      rx="10"
                      fill="#111B2E"
                      stroke="#22D3EE"
                      strokeOpacity="0.4"
                    />
                    <circle cx="18" cy="19" r="4" fill="#22D3EE" />
                    <text
                      x="30"
                      y="23"
                      fill="#F8FAFC"
                      fontFamily="JetBrains Mono, monospace"
                      fontSize="11"
                    >
                      GLOSS READY
                    </text>
                  </g>
                  <g transform="translate(348, 126)">
                    <rect
                      width="136"
                      height="38"
                      rx="10"
                      fill="#111B2E"
                      stroke="#8B5CF6"
                      strokeOpacity="0.5"
                    />
                    <circle cx="18" cy="19" r="4" fill="#8B5CF6" />
                    <text
                      x="30"
                      y="23"
                      fill="#F8FAFC"
                      fontFamily="Space Grotesk, sans-serif"
                      fontSize="12"
                      fontWeight="600"
                    >
                      Real-Time AI
                    </text>
                  </g>
                  <g transform="translate(348, 176)">
                    <rect
                      width="136"
                      height="34"
                      rx="10"
                      fill="#0D1424"
                      stroke="rgba(148,163,184,0.2)"
                    />
                    <text
                      x="16"
                      y="21"
                      fill="#94A3B8"
                      fontFamily="JetBrains Mono, monospace"
                      fontSize="10"
                    >
                      21×3 · 16 FRAMES
                    </text>
                  </g>
                </svg>
              </div>
            </motion.div>
          </div>
        </div>
      </section>
    </div>
  );
}
