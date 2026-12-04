import { useState } from "react";
import { AnimatePresence, MotionConfig, motion } from "framer-motion";
import { AppProvider } from "./context/AppContext";
import DashboardLayout from "./layouts/DashboardLayout";
import AboutPage from "./pages/AboutPage";
import DriverAnalyticsPage from "./pages/DriverAnalyticsPage";
import DriverProfilesPage from "./pages/DriverProfilesPage";
import EventHistoryPage from "./pages/EventHistoryPage";
import LiveMonitoringPage from "./pages/LiveMonitoringPage";
import ModelPerformancePage from "./pages/ModelPerformancePage";
import OverviewPage from "./pages/OverviewPage";
import ReportsPage from "./pages/ReportsPage";
import SettingsPage from "./pages/SettingsPage";
import VideoAnalysisPage from "./pages/VideoAnalysisPage";

function MainRouter() {
  const [page, setPage] = useState("overview");

  const renderPage = () => {
    switch (page) {
      case "overview":
        return <OverviewPage onNavigate={setPage} />;
      case "live":
        return <LiveMonitoringPage />;
      case "video":
        return <VideoAnalysisPage />;
      case "events":
        return <EventHistoryPage />;
      case "analytics":
        return <DriverAnalyticsPage />;
      case "profiles":
        return <DriverProfilesPage />;
      case "reports":
        return <ReportsPage />;
      case "models":
        return <ModelPerformancePage />;
      case "settings":
        return <SettingsPage />;
      case "about":
        return <AboutPage />;
      default:
        return <OverviewPage onNavigate={setPage} />;
    }
  };

  return (
    <DashboardLayout activePage={page} onNavigate={setPage}>
      <AnimatePresence mode="wait">
        <motion.div
          key={page}
          initial={{ opacity: 0, y: 10, scale: 0.992 }}
          animate={{ opacity: 1, y: 0, scale: 1 }}
          exit={{ opacity: 0, y: -6, scale: 0.995 }}
          transition={{ duration: 0.2, ease: [0.22, 1, 0.36, 1] }}
        >
          {renderPage()}
        </motion.div>
      </AnimatePresence>
    </DashboardLayout>
  );
}

export default function App() {
  return (
    <MotionConfig reducedMotion="user">
      <AppProvider>
        <MainRouter />
      </AppProvider>
    </MotionConfig>
  );
}
