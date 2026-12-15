import { useEffect, useState } from "react";
import { Link, NavLink, useLocation, useNavigate } from "react-router-dom";
import { AnimatePresence, motion } from "framer-motion";
import { BarChart3, FileVideo2, Menu, X } from "lucide-react";
import { api } from "@/lib/api";
import { cn } from "@/lib/utils";
import type { HealthResponse } from "@/types/signai";

interface NavItem {
  id: string;
  label: string;
  to: string;
  sectionId?: string;
}

const NAV_ITEMS: NavItem[] = [
  { id: "home", label: "Home", to: "/" },
  { id: "live", label: "Live Recognition", to: "/live" },
  { id: "how", label: "How It Works", to: "/#how-it-works", sectionId: "how-it-works" },
  { id: "tech", label: "Technology", to: "/#technology", sectionId: "technology" },
  { id: "about", label: "About", to: "/about" },
];

function SignAILogoMark() {
  return (
    <div className="relative flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-[#8B5CF6]/30 to-[#22D3EE]/25 p-[1px] shadow-[0_0_24px_-6px_rgba(139,92,246,0.55)] transition-transform duration-200 group-hover:scale-105">
      <div className="flex h-full w-full items-center justify-center rounded-[11px] bg-[#0D1424]">
        <svg
          width="19"
          height="19"
          viewBox="0 0 24 24"
          fill="none"
          aria-hidden="true"
          className="text-[#22D3EE]"
        >
          {/* Minimal hand-gesture inspired neural fingers */}
          <path
            d="M8.5 11.5V6.25a1.25 1.25 0 0 1 2.5 0V11M11 10.5V4.75a1.25 1.25 0 0 1 2.5 0V11M13.5 11V6.5a1.25 1.25 0 0 1 2.5 0v5.5M6 12.25V9.25a1.25 1.25 0 0 1 2.5 0v4.25"
            stroke="url(#navLogoGrad)"
            strokeWidth="1.7"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
          <path
            d="M6 13.5c0 4.1 2.7 6.5 6.2 6.5 3.4 0 5.8-2.3 5.8-6V12a1.25 1.25 0 0 0-2 0"
            stroke="url(#navLogoGrad)"
            strokeWidth="1.7"
            strokeLinecap="round"
          />
          <circle cx="12.25" cy="14.5" r="1.2" fill="#22D3EE" />
          <defs>
            <linearGradient id="navLogoGrad" x1="6" y1="4" x2="18" y2="20" gradientUnits="userSpaceOnUse">
              <stop stopColor="#22D3EE" />
              <stop offset="1" stopColor="#8B5CF6" />
            </linearGradient>
          </defs>
        </svg>
      </div>
    </div>
  );
}

export function Navbar() {
  const [mobileOpen, setMobileOpen] = useState(false);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState(false);
  const location = useLocation();
  const navigate = useNavigate();

  useEffect(() => {
    let active = true;
    const check = async () => {
      try {
        const res = await api.getHealth();
        if (active) {
          setHealth(res);
          setHealthError(false);
        }
      } catch {
        if (active) {
          setHealth(null);
          setHealthError(true);
        }
      }
    };
    check();
    const timer = window.setInterval(check, 20000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, []);

  const handleNavClick = (item: NavItem, closeMobile = false) => {
    if (closeMobile) setMobileOpen(false);
    if (item.sectionId) {
      if (location.pathname === "/") {
        const el = document.getElementById(item.sectionId);
        el?.scrollIntoView({ behavior: "smooth", block: "start" });
      } else {
        navigate(`/#${item.sectionId}`);
      }
      return;
    }
    if (item.to === "/" && location.pathname === "/" && location.hash) {
      navigate("/");
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
  };

  const isItemActive = (item: NavItem) => {
    if (item.sectionId) {
      return location.pathname === "/" && location.hash === `#${item.sectionId}`;
    }
    if (item.to === "/") {
      return location.pathname === "/" && !location.hash;
    }
    return location.pathname === item.to;
  };

  return (
    <header className="sticky top-0 z-40 px-3 pt-3 sm:px-6 lg:px-8">
      <div className="mx-auto flex h-14 max-w-7xl items-center justify-between gap-4 rounded-2xl border border-white/[0.09] bg-[#0D1424]/80 px-4 backdrop-blur-xl shadow-[0_18px_48px_-20px_rgba(2,6,23,0.92)]">
        <Link
          to="/"
          onClick={() => window.scrollTo({ top: 0, behavior: "smooth" })}
          className="flex items-center gap-2.5 group shrink-0"
        >
          <SignAILogoMark />
          <span className="font-display text-base font-bold tracking-tight text-[#F8FAFC]">
            Sign<span className="bg-gradient-to-r from-[#8B5CF6] to-[#22D3EE] bg-clip-text text-transparent">AI</span>
          </span>
        </Link>

        {/* Center Floating Nav */}
        <nav
          aria-label="Primary navigation"
          className="hidden lg:flex items-center gap-1 rounded-xl border border-white/[0.06] bg-[#070B14]/70 p-1"
        >
          {NAV_ITEMS.map((item) => {
            const active = isItemActive(item);
            if (item.sectionId) {
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => handleNavClick(item)}
                  className={cn(
                    "relative rounded-lg px-3.5 py-1.5 text-[13px] font-medium transition-colors whitespace-nowrap",
                    active ? "text-[#F8FAFC]" : "text-[#94A3B8] hover:text-[#F8FAFC]"
                  )}
                >
                  {active && (
                    <motion.span
                      layoutId="floatingNavActive"
                      transition={{ type: "spring", stiffness: 380, damping: 32 }}
                      className="absolute inset-0 rounded-lg border border-[#8B5CF6]/35 bg-gradient-to-r from-[#8B5CF6]/20 to-[#22D3EE]/15"
                    />
                  )}
                  <span className="relative z-10">{item.label}</span>
                </button>
              );
            }

            return (
              <NavLink
                key={item.id}
                to={item.to}
                end={item.to === "/"}
                onClick={() => handleNavClick(item)}
                className={cn(
                  "relative rounded-lg px-3.5 py-1.5 text-[13px] font-medium transition-colors whitespace-nowrap",
                  active ? "text-[#F8FAFC]" : "text-[#94A3B8] hover:text-[#F8FAFC]"
                )}
              >
                {active && (
                  <motion.span
                    layoutId="floatingNavActive"
                    transition={{ type: "spring", stiffness: 380, damping: 32 }}
                    className="absolute inset-0 rounded-lg border border-[#8B5CF6]/35 bg-gradient-to-r from-[#8B5CF6]/20 to-[#22D3EE]/15"
                  />
                )}
                <span className="relative z-10">{item.label}</span>
              </NavLink>
            );
          })}
        </nav>

        {/* Right Controls: Utility Routes + Live AI Status */}
        <div className="flex items-center gap-2 shrink-0">
          <Link
            to="/upload"
            title="Video Upload Inference"
            className={cn(
              "hidden md:inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition-colors",
              location.pathname === "/upload"
                ? "border-[#22D3EE]/40 bg-[#22D3EE]/15 text-[#22D3EE]"
                : "border-white/[0.08] bg-[#111B2E]/80 text-[#94A3B8] hover:border-white/[0.16] hover:text-[#F8FAFC]"
            )}
          >
            <FileVideo2 className="h-3.5 w-3.5" />
            <span className="hidden xl:inline">Upload</span>
          </Link>

          <Link
            to="/analytics"
            title="Analytics Dashboard"
            className={cn(
              "hidden md:inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition-colors",
              location.pathname === "/analytics"
                ? "border-[#8B5CF6]/45 bg-[#8B5CF6]/15 text-violet-200"
                : "border-white/[0.08] bg-[#111B2E]/80 text-[#94A3B8] hover:border-white/[0.16] hover:text-[#F8FAFC]"
            )}
          >
            <BarChart3 className="h-3.5 w-3.5" />
            <span className="hidden xl:inline">Analytics</span>
          </Link>

          <div
            className={cn(
              "hidden sm:flex items-center gap-2 rounded-full border px-3 py-1.5 text-[11px] font-medium whitespace-nowrap",
              health?.model_ready
                ? "border-emerald-400/25 bg-emerald-500/10 text-emerald-300"
                : healthError
                  ? "border-rose-400/25 bg-rose-500/10 text-rose-300"
                  : "border-amber-400/25 bg-amber-500/10 text-amber-300"
            )}
            title={health?.error ?? (health?.model_ready ? `Device: ${health.device}` : "Checking backend...")}
          >
            <span className="relative flex h-2 w-2">
              {health?.model_ready && (
                <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-emerald-400 opacity-60" />
              )}
              <span
                className={cn(
                  "relative inline-flex h-2 w-2 rounded-full",
                  health?.model_ready
                    ? "bg-emerald-400"
                    : healthError
                      ? "bg-rose-400"
                      : "bg-amber-400"
                )}
              />
            </span>
            {health?.model_ready
              ? `AI Online · ${health.device?.toUpperCase()}`
              : healthError
                ? "API Offline"
                : "Degraded"}
          </div>

          <button
            type="button"
            onClick={() => setMobileOpen((prev) => !prev)}
            className="inline-flex lg:hidden h-9 w-9 items-center justify-center rounded-xl border border-white/[0.08] bg-[#111B2E] text-[#94A3B8] transition-colors hover:text-[#F8FAFC]"
            aria-label="Toggle navigation menu"
            aria-expanded={mobileOpen}
          >
            {mobileOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
          </button>
        </div>
      </div>

      {/* Animated Mobile Navigation Drawer */}
      <AnimatePresence>
        {mobileOpen && (
          <motion.div
            initial={{ opacity: 0, y: -8, scale: 0.98 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: -6, scale: 0.98 }}
            transition={{ duration: 0.18, ease: [0.16, 1, 0.3, 1] }}
            className="mx-auto mt-2 max-w-7xl rounded-2xl border border-white/[0.09] bg-[#0D1424]/95 p-3 backdrop-blur-xl shadow-panel lg:hidden"
          >
            <div className="grid gap-1">
              {NAV_ITEMS.map((item) => {
                const active = isItemActive(item);
                if (item.sectionId) {
                  return (
                    <button
                      key={item.id}
                      type="button"
                      onClick={() => handleNavClick(item, true)}
                      className={cn(
                        "flex w-full items-center justify-between rounded-xl px-3.5 py-2.5 text-left text-sm font-medium transition-colors",
                        active
                          ? "border border-[#8B5CF6]/30 bg-gradient-to-r from-[#8B5CF6]/20 to-[#22D3EE]/15 text-[#F8FAFC]"
                          : "text-[#94A3B8] hover:bg-white/[0.04] hover:text-[#F8FAFC]"
                      )}
                    >
                      <span>{item.label}</span>
                    </button>
                  );
                }

                return (
                  <NavLink
                    key={item.id}
                    to={item.to}
                    end={item.to === "/"}
                    onClick={() => handleNavClick(item, true)}
                    className={cn(
                      "flex items-center justify-between rounded-xl px-3.5 py-2.5 text-sm font-medium transition-colors",
                      active
                        ? "border border-[#8B5CF6]/30 bg-gradient-to-r from-[#8B5CF6]/20 to-[#22D3EE]/15 text-[#F8FAFC]"
                        : "text-[#94A3B8] hover:bg-white/[0.04] hover:text-[#F8FAFC]"
                    )}
                  >
                    <span>{item.label}</span>
                  </NavLink>
                );
              })}

              <div className="mt-1.5 grid grid-cols-2 gap-2 border-t border-white/[0.07] pt-2.5">
                <Link
                  to="/upload"
                  onClick={() => setMobileOpen(false)}
                  className="flex items-center justify-center gap-1.5 rounded-xl border border-white/[0.08] bg-[#111B2E] py-2 text-xs font-medium text-[#F8FAFC]"
                >
                  <FileVideo2 className="h-3.5 w-3.5 text-[#22D3EE]" />
                  Video Upload
                </Link>
                <Link
                  to="/analytics"
                  onClick={() => setMobileOpen(false)}
                  className="flex items-center justify-center gap-1.5 rounded-xl border border-white/[0.08] bg-[#111B2E] py-2 text-xs font-medium text-[#F8FAFC]"
                >
                  <BarChart3 className="h-3.5 w-3.5 text-[#8B5CF6]" />
                  Analytics
                </Link>
              </div>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </header>
  );
}
