import { useEffect, useRef } from "react";
import type { HandLandmark } from "@/types/signai";

export const HAND_CONNECTIONS: Array<[number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

const FINGERTIPS = new Set([4, 8, 12, 16, 20]);

interface HandLandmarkOverlayProps {
  hands: HandLandmark[][];
  width: number;
  height: number;
  visible: boolean;
  className?: string;
}

export function HandLandmarkOverlay({
  hands,
  width,
  height,
  visible,
  className,
}: HandLandmarkOverlayProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!visible || !hands || hands.length === 0) return;

    hands.forEach((hand, handIdx) => {
      if (!hand || hand.length < 21) return;

      const isPrimary = handIdx % 2 === 0;
      const lineColor = isPrimary ? "rgba(34, 211, 238, 0.88)" : "rgba(139, 92, 246, 0.88)";
      const jointColor = isPrimary ? "#22D3EE" : "#8B5CF6";
      const tipColor = isPrimary ? "#8B5CF6" : "#22D3EE";

      ctx.lineWidth = 2.4;
      ctx.lineCap = "round";
      for (const [startIdx, endIdx] of HAND_CONNECTIONS) {
        const p1 = hand[startIdx];
        const p2 = hand[endIdx];
        ctx.strokeStyle = lineColor;
        ctx.beginPath();
        ctx.moveTo(p1.x * canvas.width, p1.y * canvas.height);
        ctx.lineTo(p2.x * canvas.width, p2.y * canvas.height);
        ctx.stroke();
      }

      hand.forEach((lm, idx) => {
        const cx = lm.x * canvas.width;
        const cy = lm.y * canvas.height;
        const isTip = FINGERTIPS.has(idx);
        const isWrist = idx === 0;

        if (isTip || isWrist) {
          ctx.beginPath();
          ctx.arc(cx, cy, isWrist ? 9 : 7.5, 0, Math.PI * 2);
          ctx.fillStyle = isPrimary ? "rgba(139, 92, 246, 0.22)" : "rgba(34, 211, 238, 0.22)";
          ctx.fill();
        }

        ctx.beginPath();
        ctx.arc(cx, cy, isWrist ? 5.2 : isTip ? 4.4 : 3.4, 0, Math.PI * 2);
        ctx.fillStyle = isTip ? tipColor : jointColor;
        ctx.fill();
        ctx.lineWidth = 1.5;
        ctx.strokeStyle = "#070B14";
        ctx.stroke();
      });
    });
  }, [hands, width, height, visible]);

  return (
    <canvas
      ref={canvasRef}
      width={width}
      height={height}
      className={className}
    />
  );
}
