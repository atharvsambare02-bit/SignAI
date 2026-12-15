/** @type {import('tailwindcss').Config} */
export default {
  darkMode: ["class"],
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        background: "#070B14",
        secondary: {
          DEFAULT: "#0D1424",
          foreground: "#CBD5E1",
        },
        card: {
          DEFAULT: "#111B2E",
          foreground: "#F8FAFC",
        },
        popover: {
          DEFAULT: "#111B2E",
          foreground: "#F8FAFC",
        },
        foreground: "#F8FAFC",
        primary: {
          DEFAULT: "#8B5CF6",
          foreground: "#F8FAFC",
        },
        muted: {
          DEFAULT: "#0D1424",
          foreground: "#94A3B8",
        },
        accent: {
          DEFAULT: "#22D3EE",
          foreground: "#070B14",
        },
        border: "rgba(148, 163, 184, 0.14)",
        input: "rgba(148, 163, 184, 0.2)",
        ring: "#8B5CF6",
      },
      fontFamily: {
        sans: [
          "Inter",
          "-apple-system",
          "BlinkMacSystemFont",
          "Segoe UI",
          "Roboto",
          "sans-serif",
        ],
        display: [
          "Space Grotesk",
          "Inter",
          "-apple-system",
          "BlinkMacSystemFont",
          "sans-serif",
        ],
        grotesk: [
          "Space Grotesk",
          "Inter",
          "-apple-system",
          "BlinkMacSystemFont",
          "sans-serif",
        ],
        mono: [
          "JetBrains Mono",
          "SF Mono",
          "ui-monospace",
          "SFMono-Regular",
          "Menlo",
          "monospace",
        ],
      },
      borderRadius: {
        lg: "0.75rem",
        xl: "1rem",
        "2xl": "1.25rem",
        "3xl": "1.5rem",
      },
      boxShadow: {
        panel: "0 20px 50px -20px rgba(2, 6, 23, 0.9)",
        glow: "0 0 42px -14px rgba(139, 92, 246, 0.35)",
        "cyan-glow": "0 0 38px -14px rgba(34, 211, 238, 0.3)",
      },
      keyframes: {
        "float-slow": {
          "0%, 100%": { transform: "translateY(0px)" },
          "50%": { transform: "translateY(-8px)" },
        },
        "fade-up": {
          "0%": { opacity: "0", transform: "translateY(10px)" },
          "100%": { opacity: "1", transform: "translateY(0px)" },
        },
        "aurora-drift": {
          "0%, 100%": { opacity: "0.85", transform: "scale(1)" },
          "50%": { opacity: "1", transform: "scale(1.03)" },
        },
      },
      animation: {
        "float-slow": "float-slow 6s ease-in-out infinite",
        "fade-up": "fade-up 0.45s cubic-bezier(0.16, 1, 0.3, 1) both",
        "aurora-drift": "aurora-drift 12s ease-in-out infinite",
      },
    },
  },
  plugins: [],
};
