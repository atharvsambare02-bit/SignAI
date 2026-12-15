import { BrowserRouter, Route, Routes, useLocation } from "react-router-dom";
import { AnimatePresence, MotionConfig, motion } from "framer-motion";
import { Footer } from "@/components/Footer";
import { Navbar } from "@/components/Navbar";
import { AboutPage } from "@/pages/AboutPage";
import { AnalyticsPage } from "@/pages/AnalyticsPage";
import { HomePage } from "@/pages/HomePage";
import { LiveRecognitionPage } from "@/pages/LiveRecognitionPage";
import { ModelInfoPage } from "@/pages/ModelInfoPage";
import { VideoUploadPage } from "@/pages/VideoUploadPage";

function AnimatedRoutes() {
  const location = useLocation();

  return (
    <AnimatePresence mode="wait">
      <motion.div
        key={location.pathname}
        initial={{ opacity: 0, y: 8 }}
        animate={{ opacity: 1, y: 0 }}
        exit={{ opacity: 0, y: -4 }}
        transition={{ duration: 0.24, ease: [0.16, 1, 0.3, 1] }}
      >
        <Routes location={location}>
          <Route path="/" element={<HomePage />} />
          <Route path="/live" element={<LiveRecognitionPage />} />
          <Route path="/upload" element={<VideoUploadPage />} />
          <Route path="/model" element={<ModelInfoPage />} />
          <Route path="/analytics" element={<AnalyticsPage />} />
          <Route path="/about" element={<AboutPage />} />
        </Routes>
      </motion.div>
    </AnimatePresence>
  );
}

export function App() {
  return (
    <MotionConfig reducedMotion="user">
      <BrowserRouter>
        <div className="flex min-h-screen flex-col bg-[#070B14] bg-aurora-navy text-[#F8FAFC]">
          <Navbar />
          <main className="flex-1">
            <AnimatedRoutes />
          </main>
          <Footer />
        </div>
      </BrowserRouter>
    </MotionConfig>
  );
}

export default App;
