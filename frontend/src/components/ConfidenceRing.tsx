import { cn } from "@/lib/utils";

interface ConfidenceRingProps {
  value: number | null | undefined;
  size?: number;
  strokeWidth?: number;
  className?: string;
}

export function ConfidenceRing({
  value,
  size = 84,
  strokeWidth = 6,
  className,
}: ConfidenceRingProps) {
  const normalized =
    typeof value === "number" && !Number.isNaN(value) ? Math.max(0, Math.min(1, value)) : 0;
  const radius = (size - strokeWidth) / 2;
  const circumference = 2 * Math.PI * radius;
  const offset = circumference * (1 - normalized);

  return (
    <div
      className={cn("relative inline-flex items-center justify-center shrink-0", className)}
      style={{ width: size, height: size }}
    >
      <svg width={size} height={size} className="-rotate-90">
        <defs>
          <linearGradient id="signaiRingGrad" x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%" stopColor="#8B5CF6" />
            <stop offset="100%" stopColor="#22D3EE" />
          </linearGradient>
        </defs>
        <circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          fill="none"
          stroke="rgba(148, 163, 184, 0.14)"
          strokeWidth={strokeWidth}
        />
        <circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          fill="none"
          stroke="url(#signaiRingGrad)"
          strokeWidth={strokeWidth}
          strokeLinecap="round"
          strokeDasharray={circumference}
          strokeDashoffset={offset}
          className="transition-[stroke-dashoffset] duration-300 ease-out"
        />
      </svg>
      <div className="absolute inset-0 flex flex-col items-center justify-center text-center">
        <span className="font-mono text-sm font-bold text-[#F8FAFC] tabular-nums">
          {value !== null && value !== undefined ? `${(normalized * 100).toFixed(0)}%` : "—"}
        </span>
      </div>
    </div>
  );
}
