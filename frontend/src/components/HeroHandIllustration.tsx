import { motion } from "framer-motion";

export function HeroHandIllustration() {
  const landmarks: Array<[number, number, string, "wrist" | "joint" | "tip"]> = [
    [220, 290, "0", "wrist"],
    [164, 260, "1", "joint"], [126, 224, "2", "joint"], [102, 186, "3", "joint"], [82, 152, "4", "tip"],
    [176, 190, "5", "joint"], [156, 134, "6", "joint"], [144, 96, "7", "joint"], [136, 62, "8", "tip"],
    [214, 178, "9", "joint"], [214, 114, "10", "joint"], [214, 72, "11", "joint"], [214, 38, "12", "tip"],
    [252, 188, "13", "joint"], [266, 128, "14", "joint"], [274, 88, "15", "joint"], [280, 56, "16", "tip"],
    [286, 206, "17", "joint"], [310, 158, "18", "joint"], [326, 128, "19", "joint"], [338, 102, "20", "tip"],
  ];

  const connections: Array<[number, number]> = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12],
    [9, 13], [13, 14], [14, 15], [15, 16],
    [13, 17], [17, 18], [18, 19], [19, 20],
    [0, 17],
  ];

  return (
    <div className="relative">
      {/* Depth backplane for 3D-inspired spatial layering */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute -inset-3 rounded-3xl bg-gradient-to-tr from-[#8B5CF6]/15 via-transparent to-[#22D3EE]/15 blur-xl"
      />
      <div
        aria-hidden="true"
        className="pointer-events-none hidden sm:block absolute -right-3 -bottom-3 h-full w-full rounded-2xl border border-[#8B5CF6]/20 bg-[#0D1424]/70"
      />

      <motion.div
        animate={{ y: [0, -6, 0] }}
        transition={{ duration: 6.5, repeat: Infinity, ease: "easeInOut" }}
        className="relative rounded-2xl border border-white/[0.1] bg-[#111B2E]/95 p-5 shadow-[inset_0_1px_0_rgba(255,255,255,0.07),0_30px_75px_-22px_rgba(139,92,246,0.34)]"
      >
        <div className="mb-4 flex items-center justify-between border-b border-white/[0.07] pb-3.5">
          <div className="flex items-center gap-2.5">
            <span className="relative flex h-2 w-2">
              <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-[#22D3EE] opacity-65" />
              <span className="relative inline-flex h-2 w-2 rounded-full bg-[#22D3EE]" />
            </span>
            <span className="font-mono text-xs font-medium text-[#F8FAFC]">
              3D Spatial Hand Mesh
            </span>
          </div>
          <span className="rounded-full border border-[#8B5CF6]/35 bg-[#8B5CF6]/15 px-2.5 py-0.5 font-mono text-[11px] font-medium text-violet-200">
            (16, 128) Tensor
          </span>
        </div>

        <div className="relative overflow-hidden rounded-xl border border-white/[0.07] bg-[#070B14]">
          {/* Gentle scanning beam */}
          <motion.div
            aria-hidden="true"
            animate={{ y: ["-100%", "360%"] }}
            transition={{ duration: 4.5, repeat: Infinity, ease: "linear" }}
            className="pointer-events-none absolute inset-x-0 top-0 h-16 bg-gradient-to-b from-transparent via-[#22D3EE]/10 to-transparent"
          />

          <svg
            viewBox="0 0 460 326"
            className="relative z-10 w-full h-auto"
            role="img"
            aria-label="3D-inspired hand gesture skeletal tracking illustration"
          >
            <defs>
              <radialGradient id="handCoreGlow" cx="50%" cy="48%" r="48%">
                <stop offset="0%" stopColor="#8B5CF6" stopOpacity="0.24" />
                <stop offset="55%" stopColor="#22D3EE" stopOpacity="0.09" />
                <stop offset="100%" stopColor="#070B14" stopOpacity="0" />
              </radialGradient>
              <linearGradient id="handBoneGrad" x1="0%" y1="100%" x2="100%" y2="0%">
                <stop offset="0%" stopColor="#22D3EE" />
                <stop offset="100%" stopColor="#8B5CF6" />
              </linearGradient>
            </defs>

            {/* Fine spatial coordinate grid */}
            <g stroke="rgba(148,163,184,0.06)" strokeWidth="1">
              <line x1="36" y1="80" x2="424" y2="80" />
              <line x1="36" y1="160" x2="424" y2="160" />
              <line x1="36" y1="240" x2="424" y2="240" />
              <line x1="140" y1="20" x2="140" y2="305" />
              <line x1="220" y1="20" x2="220" y2="305" />
              <line x1="300" y1="20" x2="300" y2="305" />
            </g>

            {/* Perspective ellipse & telemetry orbits */}
            <circle cx="220" cy="175" r="145" fill="url(#handCoreGlow)" />
            <ellipse
              cx="220"
              cy="288"
              rx="118"
              ry="18"
              fill="none"
              stroke="rgba(34,211,238,0.16)"
              strokeWidth="1"
              strokeDasharray="4 6"
            />
            <circle
              cx="220"
              cy="176"
              r="116"
              fill="none"
              stroke="rgba(34,211,238,0.12)"
              strokeWidth="1"
              strokeDasharray="4 6"
            />
            <circle
              cx="220"
              cy="176"
              r="146"
              fill="none"
              stroke="rgba(139,92,246,0.14)"
              strokeWidth="1"
            />

            {/* Corner reticles */}
            <g stroke="#22D3EE" strokeOpacity="0.45" strokeWidth="1.5" fill="none">
              <path d="M36 38 L36 22 L52 22" />
              <path d="M408 22 L424 22 L424 38" />
              <path d="M36 288 L36 304 L52 304" />
              <path d="M408 304 L424 304 L424 288" />
            </g>

            {/* 3D depth shadow offset under skeleton */}
            <g transform="translate(4, 4)" opacity="0.22">
              {connections.map(([a, b], idx) => (
                <line
                  key={`shadow-${idx}`}
                  x1={landmarks[a][0]}
                  y1={landmarks[a][1]}
                  x2={landmarks[b][0]}
                  y2={landmarks[b][1]}
                  stroke="#8B5CF6"
                  strokeWidth="2.4"
                  strokeLinecap="round"
                />
              ))}
            </g>

            {/* Primary luminous skeleton */}
            {connections.map(([a, b], idx) => (
              <line
                key={idx}
                x1={landmarks[a][0]}
                y1={landmarks[a][1]}
                x2={landmarks[b][0]}
                y2={landmarks[b][1]}
                stroke="url(#handBoneGrad)"
                strokeWidth="2.6"
                strokeLinecap="round"
                opacity="0.92"
              />
            ))}

            {/* Palm scale vector */}
            <line
              x1={landmarks[0][0]}
              y1={landmarks[0][1]}
              x2={landmarks[9][0]}
              y2={landmarks[9][1]}
              stroke="#22D3EE"
              strokeWidth="1.6"
              strokeDasharray="4 4"
              opacity="0.82"
            />

            {landmarks.map(([x, y, label, kind]) => {
              const fill =
                kind === "wrist" ? "#22D3EE" : kind === "tip" ? "#8B5CF6" : "#F8FAFC";
              return (
                <g key={label}>
                  {(kind === "tip" || kind === "wrist") && (
                    <circle
                      cx={x}
                      cy={y}
                      r={kind === "wrist" ? 13 : 9.5}
                      fill={kind === "wrist" ? "#22D3EE" : "#8B5CF6"}
                      fillOpacity="0.16"
                    />
                  )}
                  <circle
                    cx={x}
                    cy={y}
                    r={kind === "wrist" ? 6 : kind === "tip" ? 4.8 : 3.6}
                    fill={fill}
                    stroke="#070B14"
                    strokeWidth="2"
                  />
                </g>
              );
            })}

            <g fontFamily="JetBrains Mono, monospace" fontSize="10">
              <text x="234" y="294" fill="#22D3EE">
                LM[0] Origin
              </text>
              <text x="228" y="176" fill="#C4B5FD">
                LM[9] Scale Axis
              </text>
            </g>
          </svg>
        </div>

        {/* Temporal frame telemetry bar */}
        <div className="mt-3.5 rounded-xl border border-white/[0.07] bg-[#0D1424]/90 p-3.5">
          <div className="mb-2.5 flex items-center justify-between text-[11px] font-mono">
            <span className="text-[#94A3B8]">Temporal Buffer (16 Frames × 128 Features)</span>
            <span className="font-semibold text-[#22D3EE]">Real-Time CNN</span>
          </div>
          <div className="grid grid-cols-[repeat(16,minmax(0,1fr))] gap-1.5">
            {Array.from({ length: 16 }).map((_, idx) => {
              const ratio = idx / 15;
              return (
                <div
                  key={idx}
                  className="h-2 rounded-sm"
                  style={{
                    background: "linear-gradient(90deg, #8B5CF6, #22D3EE)",
                    opacity: 0.25 + ratio * 0.75,
                  }}
                />
              );
            })}
          </div>
        </div>
      </motion.div>
    </div>
  );
}
