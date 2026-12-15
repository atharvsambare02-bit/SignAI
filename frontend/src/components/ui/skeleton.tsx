import * as React from "react";
import { cn } from "@/lib/utils";

function Skeleton({ className, ...props }: React.HTMLAttributes<HTMLDivElement>) {
  return (
    <div
      className={cn(
        "animate-pulse rounded-xl bg-gradient-to-r from-[#0D1424] via-[#111B2E] to-[#0D1424]",
        className
      )}
      {...props}
    />
  );
}

export { Skeleton };
