import { Link } from "react-router-dom";

export function Footer() {
  return (
    <footer className="border-t border-white/[0.07] bg-[#070B14]">
      <div className="mx-auto max-w-7xl px-4 py-12 sm:px-6 lg:px-8">
        <div className="flex flex-col gap-8 lg:flex-row lg:items-start lg:justify-between">
          <div className="max-w-md space-y-3">
            <Link to="/" className="inline-flex items-center gap-2.5">
              <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-[#8B5CF6]/35 bg-[#111B2E] text-[#22D3EE]">
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                  <path
                    d="M8.5 11.5V6.25a1.25 1.25 0 0 1 2.5 0V11M11 10.5V4.75a1.25 1.25 0 0 1 2.5 0V11M13.5 11V6.5a1.25 1.25 0 0 1 2.5 0v5.5M6 12.25V9.25a1.25 1.25 0 0 1 2.5 0v4.25"
                    stroke="#22D3EE"
                    strokeWidth="1.7"
                    strokeLinecap="round"
                  />
                  <path
                    d="M6 13.5c0 4.1 2.7 6.5 6.2 6.5 3.4 0 5.8-2.3 5.8-6"
                    stroke="#8B5CF6"
                    strokeWidth="1.7"
                    strokeLinecap="round"
                  />
                </svg>
              </div>
              <span className="font-display text-base font-bold text-[#F8FAFC]">SignAI</span>
            </Link>
            <p className="text-xs leading-relaxed text-[#94A3B8]">
              Real-time ASL recognition bridging computer vision and temporal sequence modeling to
              make digital communication more accessible.
            </p>
            <p className="text-[11px] font-mono text-[#94A3B8]/80">
              Powered by Python · PyTorch · MediaPipe · OpenCV · WLASL300
            </p>
          </div>

          <div className="grid grid-cols-2 gap-8 sm:grid-cols-3 text-xs">
            <div className="space-y-2.5">
              <p className="font-display font-semibold text-[#F8FAFC]">Platform</p>
              <div className="flex flex-col gap-2 text-[#94A3B8]">
                <Link to="/" className="transition-colors hover:text-[#F8FAFC]">Home</Link>
                <Link to="/live" className="transition-colors hover:text-[#F8FAFC]">Live Recognition</Link>
                <Link to="/upload" className="transition-colors hover:text-[#F8FAFC]">Video Upload</Link>
              </div>
            </div>
            <div className="space-y-2.5">
              <p className="font-display font-semibold text-[#F8FAFC]">Architecture</p>
              <div className="flex flex-col gap-2 text-[#94A3B8]">
                <Link to="/#how-it-works" className="transition-colors hover:text-[#F8FAFC]">How It Works</Link>
                <Link to="/#technology" className="transition-colors hover:text-[#F8FAFC]">Technology</Link>
                <Link to="/model" className="transition-colors hover:text-[#F8FAFC]">Model Inspector</Link>
              </div>
            </div>
            <div className="space-y-2.5">
              <p className="font-display font-semibold text-[#F8FAFC]">Insights</p>
              <div className="flex flex-col gap-2 text-[#94A3B8]">
                <Link to="/analytics" className="transition-colors hover:text-[#F8FAFC]">Analytics</Link>
                <Link to="/about" className="transition-colors hover:text-[#F8FAFC]">About Project</Link>
              </div>
            </div>
          </div>
        </div>

        <div className="mt-10 flex flex-col gap-2 border-t border-white/[0.06] pt-6 text-[11px] text-[#94A3B8] sm:flex-row sm:items-center sm:justify-between">
          <p>© {new Date().getFullYear()} SignAI. Built for Accessible Sign Language Intelligence.</p>
          <p className="font-mono text-[#94A3B8]/80">HandsCNN50 · 21-Point 3D Landmarks</p>
        </div>
      </div>
    </footer>
  );
}
