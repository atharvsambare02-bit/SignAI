import * as React from "react";
import { cva, type VariantProps } from "class-variance-authority";
import { cn } from "@/lib/utils";

const badgeVariants = cva(
  "inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium tracking-tight transition-colors",
  {
    variants: {
      variant: {
        default: "border-[#22D3EE]/30 bg-[#22D3EE]/10 text-[#22D3EE]",
        violet: "border-[#8B5CF6]/35 bg-[#8B5CF6]/15 text-violet-200",
        success: "border-emerald-400/25 bg-emerald-500/10 text-emerald-300",
        warning: "border-amber-400/25 bg-amber-500/10 text-amber-300",
        destructive: "border-rose-400/25 bg-rose-500/10 text-rose-300",
        secondary: "border-white/[0.1] bg-[#111B2E] text-[#94A3B8]",
      },
    },
    defaultVariants: {
      variant: "violet",
    },
  }
);

export interface BadgeProps extends React.HTMLAttributes<HTMLDivElement>, VariantProps<typeof badgeVariants> {}

function Badge({ className, variant, ...props }: BadgeProps) {
  return <div className={cn(badgeVariants({ variant }), className)} {...props} />;
}

export { Badge, badgeVariants };
