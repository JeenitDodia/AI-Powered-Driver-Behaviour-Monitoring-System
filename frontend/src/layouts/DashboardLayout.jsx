import { motion } from "framer-motion";
import {
  Activity,
  BarChart3,
  Cpu,
  FileText,
  Film,
  History,
  Info,
  LayoutDashboard,
  Radio,
  Settings,
  ShieldAlert,
  UserCheck,
} from "lucide-react";
import { useApp } from "../context/AppContext";

export const NAV_ITEMS = [
  { id: "overview", label: "Overview", icon: LayoutDashboard },
  { id: "live", label: "Live Monitoring", icon: Radio },
  { id: "video", label: "Video Analysis", icon: Film },
  { id: "events", label: "Event History", icon: History },
  { id: "analytics", label: "Driver Analytics", icon: BarChart3 },
  { id: "profiles", label: "Driver Profiles", icon: UserCheck },
  { id: "reports", label: "Reports", icon: FileText },
  { id: "models", label: "Model Performance", icon: Cpu },
  { id: "settings", label: "Settings", icon: Settings },
  { id: "about", label: "About System", icon: Info },
];

export default function DashboardLayout({ activePage, onNavigate, children }) {
  const { systemStatus, telemetry, wsConnected } = useApp();
  const isRunning = telemetry?.active || systemStatus?.monitoring_active;
  const isDemo = telemetry?.monitoring_mode === "demo_simulation";
  const accel = systemStatus?.cuda?.available ? `GPU: ${systemStatus.cuda.device_name}` : "CPU Inference";

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <motion.div
          className="brand-box"
          initial={{ opacity: 0, y: -6 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.3 }}
        >
          <div className="brand-icon">
            <ShieldAlert size={20} />
          </div>
          <div>
            <div className="brand-title">DMS Sentinel</div>
            <div className="brand-sub">Driver Behaviour AI</div>
          </div>
        </motion.div>

        <nav className="nav-list" aria-label="Primary Navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = activePage === item.id;
            return (
              <button
                key={item.id}
                type="button"
                className={`nav-item ${isActive ? "active" : ""}`}
                onClick={() => onNavigate(item.id)}
              >
                {isActive && (
                  <motion.span
                    layoutId="activeNavPill"
                    className="nav-active-pill"
                    transition={{ type: "spring", stiffness: 380, damping: 32 }}
                  />
                )}
                <Icon size={17} color={isActive ? "#B9E4E8" : undefined} />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div
          style={{
            marginTop: "auto",
            padding: "13px",
            borderRadius: "var(--radius-md)",
            background: "rgba(22, 125, 141, 0.12)",
            border: "1px solid var(--border-subtle)",
            backdropFilter: "blur(12px)",
            fontSize: "0.75rem",
            color: "var(--text-secondary)",
            display: "flex",
            flexDirection: "column",
            gap: 6,
          }}
        >
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <span>Telemetry WS</span>
            <span className={`badge ${wsConnected ? "badge-ok" : "badge-warn"}`}>
              {wsConnected && <span className="pulse-dot" />}
              {wsConnected ? "Connected" : "Reconnecting"}
            </span>
          </div>
          <div style={{ color: "var(--accent-ice)", opacity: 0.85, wordBreak: "break-word" }}>{accel}</div>
          <div style={{ color: "var(--text-muted)" }}>Local Offline Processing</div>
        </div>
      </aside>

      <div className="main-area">
        <header className="topbar">
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <Activity size={18} color="#B9E4E8" />
            <span style={{ fontWeight: 600, letterSpacing: "0.01em" }}>
              {NAV_ITEMS.find((n) => n.id === activePage)?.label || "Dashboard"}
            </span>
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            {isDemo && (
              <span className="badge badge-warn">DEMONSTRATION MODE — SIMULATED DATA</span>
            )}
            <span className={`badge ${isRunning ? "badge-ok" : "badge-info"}`}>
              {isRunning && <span className="pulse-dot" />}
              {isRunning ? "Monitoring Active" : "System Standby"}
            </span>
          </div>
        </header>

        <main className="page-content">{children}</main>
      </div>
    </div>
  );
}
