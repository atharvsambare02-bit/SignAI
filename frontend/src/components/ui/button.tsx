import * as React from "react";
import { Slot } from "@radix-ui/react-slot";
import { cva, type VariantProps } from "class-variance-authority";
import { cn } from "@/lib/utils";

const buttonVariants = cva(
  "inline-flex items-center justify-center gap-2 whitespace-nowrap rounded-xl text-sm font-medium transition-all duration-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#8B5CF6]/70 focus-visible:ring-offset-2 focus-visible:ring-offset-[#070B14] disabled:pointer-events-none disabled:opacity-45 active:scale-[0.985]",
  {
    variants: {
      variant: {
        default:
          "bg-gradient-to-r from-[#8B5CF6] to-[#22D3EE] text-[#070B14] font-semibold hover:brightness-110 shadow-[inset_0_1px_0_rgba(255,255,255,0.28),0_10px_28px_-10px_rgba(139,92,246,0.65)]",
        violet:
          "bg-gradient-to-b from-[#8B5CF6] to-[#7C3AED] text-[#F8FAFC] hover:from-[#9D74F8] hover:to-[#8B5CF6] shadow-[inset_0_1px_0_rgba(255,255,255,0.2),0_10px_24px_-10px_rgba(139,92,246,0.55)]",
        secondary:
          "bg-[#111B2E] text-[#F8FAFC] border border-white/[0.1] hover:bg-[#172540] hover:border-[#22D3EE]/30 shadow-[inset_0_1px_0_rgba(255,255,255,0.04)]",
        outline:
          "border border-white/[0.14] bg-[#0D1424]/70 text-[#F8FAFC] hover:bg-[#111B2E] hover:border-[#8B5CF6]/45",
        destructive:
          "bg-rose-500/15 text-rose-200 border border-rose-500/30 hover:bg-rose-500/25 hover:border-rose-400/50",
        ghost: "text-[#94A3B8] hover:bg-white/[0.05] hover:text-[#F8FAFC]",
      },
      size: {
        default: "h-10 px-4 py-2",
        sm: "h-8 rounded-lg px-3 py-1.5 text-xs",
        lg: "h-12 rounded-xl px-6 text-sm font-semibold",
        icon: "h-9 w-9",
      },
    },
    defaultVariants: {
      variant: "default",
      size: "default",
    },
  }
);

export interface ButtonProps
  extends React.ButtonHTMLAttributes<HTMLButtonElement>,
    VariantProps<typeof buttonVariants> {
  asChild?: boolean;
}

const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(
  ({ className, variant, size, asChild = false, ...props }, ref) => {
    const Comp = asChild ? Slot : "button";
    return <Comp className={cn(buttonVariants({ variant, size, className }))} ref={ref} {...props} />;
  }
);
Button.displayName = "Button";

export { Button, buttonVariants };
