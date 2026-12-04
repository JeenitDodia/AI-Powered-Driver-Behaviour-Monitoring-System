import { useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  AlertTriangle,
  Camera,
  Eye,
  Maximize2,
  Play,
  Sliders,
  Square,
  Volume2,
  VolumeX,
} from "lucide-react";
import RiskGauge from "../components/RiskGauge";
import { useApp } from "../context/AppContext";
import { api } from "../services/api";
import { formatDuration, humanEventName, severityBadgeClass } from "../utils/formatters";

export default function LiveMonitoringPage() {
  const {
    drivers,
    selectedDriverId,
    setSelectedDriverId,
    settings,
    setSettings,
    telemetry,
    refreshCore,
  } = useApp();

  const [devices, setDevices] = useState([]);
  const [cameraIndex, setCameraIndex] = useState(0);
  const [demoScenario, setDemoScenario] = useState("mixed");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [calStatus, setCalStatus] = useState(null);
  const [streamKey, setStreamKey] = useState(0);
  const stageRef = useRef(null);

  useEffect(() => {
    api
      .getDevices()
      .then((res) => {
        const list = res.cameras || [];
        setDevices(list);
        if (list.length > 0) setCameraIndex(list[0].index);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (!calStatus || calStatus.status !== "in_progress") return undefined;
    const timer = setInterval(async () => {
      try {
        const st = await api.getCalibrationStatus();
        setCalStatus(st);
        if (st.status !== "in_progress") {
          clearInterval(timer);
          refreshCore();
        }
      } catch {
        clearInterval(timer);
      }
    }, 500);
    return () => clearInterval(timer);
  }, [calStatus, refreshCore]);

  const isRunning = Boolean(telemetry?.active);

  const handleStart = async (mode) => {
    setBusy(true);
    setError("");
    try {
      await api.startMonitoring({
        driver_id: selectedDriverId || null,
        camera_index: cameraIndex,
        mode,
        demo_scenario: demoScenario,
      });
      setStreamKey((k) => k + 1);
      await refreshCore();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleStop = async () => {
    setBusy(true);
    setError("");
    try {
      await api.stopMonitoring();
      await refreshCore();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleCalibrate = async () => {
    if (!selectedDriverId) {
      setError("Select a driver profile before running calibration.");
      return;
    }
    setError("");
    try {
      const st = await api.startCalibration({
        driver_id: selectedDriverId,
        camera_index: cameraIndex,
        duration_seconds: 6.0,
      });
      setCalStatus(st);
    } catch (err) {
      setError(err.message);
    }
  };

  const toggleUiSetting = async (field) => {
    if (!settings) return;
    const updatedUi = { ...settings.ui, [field]: !settings.ui[field] };
    try {
      const saved = await api.updateSettings({ ui: updatedUi });
      setSettings(saved);
    } catch (err) {
      setError(err.message);
    }
  };

  const toggleAudio = async () => {
    if (!settings) return;
    const updatedAlerts = { ...settings.alerts, audio_enabled: !settings.alerts.audio_enabled };
    try {
      const saved = await api.updateSettings({ alerts: updatedAlerts });
      setSettings(saved);
    } catch (err) {
      setError(err.message);
    }
  };

  const toggleFullscreen = () => {
    if (stageRef.current?.requestFullscreen) {
      stageRef.current.requestFullscreen().catch(() => {});
    }
  };

  const frame = telemetry?.frame || null;
  const activeBanner = (telemetry?.recent_alerts || [])[0] || null;
  const driverStatus = frame?.driver_status || (isRunning ? "Initializing" : "Standby");
  const drowsyStatus = frame?.drowsiness_status || "Unable to Assess";

  const statusTone = (val) => {
    if (["Driver Detected", "Alert", "Seat Belt Detected", "Not Detected"].includes(val)) return "badge-ok";
    if (["Critical Eye Closure", "Seat Belt Not Detected"].includes(val)) return "badge-crit";
    if (["Unable to Assess", "Custom Model Required", "Disabled", "Standby"].includes(val)) return "badge-muted";
    return "badge-warn";
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      {/* Control Toolbar */}
      <div className="panel" style={{ display: "flex", flexWrap: "wrap", gap: 12, alignItems: "end" }}>
        <div style={{ minWidth: 190, flex: "1 1 190px" }}>
          <label style={{ fontSize: "0.75rem", color: "var(--text-secondary)", display: "block", marginBottom: 4 }}>
            Driver Profile (Manual Selection)
          </label>
          <select
            className="select"
            value={selectedDriverId}
            disabled={isRunning}
            onChange={(e) => setSelectedDriverId(e.target.value)}
          >
            <option value="">Anonymous / Unassigned</option>
            {drivers.map((d) => (
              <option key={d.id} value={d.id}>
                {d.name} {d.calibration_data ? "(Calibrated)" : ""}
              </option>
            ))}
          </select>
        </div>

        <div style={{ minWidth: 170, flex: "1 1 170px" }}>
          <label style={{ fontSize: "0.75rem", color: "var(--text-secondary)", display: "block", marginBottom: 4 }}>
            Camera Device
          </label>
          <select
            className="select"
            value={cameraIndex}
            disabled={isRunning}
            onChange={(e) => setCameraIndex(Number(e.target.value))}
          >
            {devices.length === 0 ? (
              <option value={0}>Default Camera (0)</option>
            ) : (
              devices.map((cam) => (
                <option key={cam.index} value={cam.index}>
                  {cam.label} ({cam.resolution})
                </option>
              ))
            )}
          </select>
        </div>

        <div style={{ minWidth: 150 }}>
          <label style={{ fontSize: "0.75rem", color: "var(--text-secondary)", display: "block", marginBottom: 4 }}>
            Demo Scenario
          </label>
          <select
            className="select"
            value={demoScenario}
            disabled={isRunning}
            onChange={(e) => setDemoScenario(e.target.value)}
          >
            <option value="mixed">Mixed Demo Sequence</option>
            <option value="drowsy">Drowsiness & Eye Closure</option>
            <option value="distracted">Sustained Distraction</option>
            <option value="phone_and_yawn">Phone & Yawning</option>
            <option value="normal">Alert Baseline</option>
          </select>
        </div>

        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          {!isRunning ? (
            <>
              <button
                className="btn btn-primary"
                type="button"
                disabled={busy}
                onClick={() => handleStart("live_webcam")}
              >
                <Play size={15} /> Start Webcam
              </button>
              <button
                className="btn"
                type="button"
                disabled={busy}
                onClick={() => handleStart("demo_simulation")}
              >
                <Sliders size={15} /> Demonstration Mode
              </button>
            </>
          ) : (
            <button className="btn btn-danger" type="button" disabled={busy} onClick={handleStop}>
              <Square size={15} /> Stop Monitoring
            </button>
          )}
          <button
            className="btn"
            type="button"
            disabled={!isRunning || telemetry?.monitoring_mode === "demo_simulation"}
            onClick={handleCalibrate}
          >
            <Eye size={15} /> Calibrate Driver
          </button>
        </div>
      </div>

      {error && <div className="alert-banner critical">{error}</div>}

      {telemetry?.monitoring_mode === "demo_simulation" && isRunning && (
        <div className="alert-banner warning">
          <div>
            <strong>DEMONSTRATION MODE ACTIVE (SIMULATED DATA):</strong> Synthetic telemetry and annotated preview frames are generated strictly for UI demonstration and segregated from real driving records.
          </div>
        </div>
      )}

      {calStatus && calStatus.status !== "idle" && (
        <div className={`alert-banner ${calStatus.status === "failed" ? "critical" : "info"}`}>
          <div>
            <strong>Calibration ({calStatus.status}):</strong> {calStatus.message} ({calStatus.progress_pct}% — Valid:{" "}
            {calStatus.valid_samples}, Rejected: {calStatus.rejected_samples})
          </div>
        </div>
      )}

      <AnimatePresence>
        {activeBanner && isRunning && (
          <motion.div
            key={`${activeBanner.event_type}-${activeBanner.severity}-${activeBanner.timestamp}`}
            initial={{ opacity: 0, y: -10, scale: 0.985 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: -8 }}
            transition={{ type: "spring", stiffness: 320, damping: 26 }}
            className={`alert-banner ${activeBanner.severity}`}
          >
            <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
              <AlertTriangle size={18} />
              <div>
                <strong>{humanEventName(activeBanner.event_type)}:</strong> {activeBanner.message}
              </div>
            </div>
            <span className={severityBadgeClass(activeBanner.severity)}>Level {activeBanner.level}</span>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Main Stage + Gauge */}
      <div className="grid-live">
        <div className="panel" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <div className="panel-header" style={{ marginBottom: 0 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
              <h3 className="panel-title">
                <Camera size={17} color="var(--accent-cyan)" /> Live Camera Feed
              </h3>
              <span className={statusTone(driverStatus)}>{driverStatus}</span>
              <span className="badge badge-info mono">
                FPS: {telemetry?.fps ?? 0} | Latency: {telemetry?.inference_latency_ms ?? 0}ms
              </span>
              <span className="badge badge-muted mono">
                Session: {formatDuration(telemetry?.session_duration_seconds || 0)}
              </span>
            </div>
            <button className="btn" type="button" onClick={toggleFullscreen} title="Fullscreen">
              <Maximize2 size={15} />
            </button>
          </div>

          <div className="video-stage" ref={stageRef}>
            {isRunning ? (
              <img
                key={streamKey}
                src={api.streamUrl()}
                alt="Live Driver Monitoring Stream"
              />
            ) : (
              <div className="empty-state">
                <Camera size={40} color="var(--text-muted)" />
                <div style={{ fontWeight: 600 }}>Monitoring Stopped</div>
                <div style={{ fontSize: "0.82rem", maxWidth: 380 }}>
                  Select a driver profile and camera device above, then start Live Webcam or Demonstration Mode.
                </div>
              </div>
            )}
          </div>

          {/* Overlay & Audio Toggles */}
          <div style={{ display: "flex", flexWrap: "wrap", gap: 8, alignItems: "center" }}>
            {[
              ["show_landmarks", "Landmarks"],
              ["show_boxes", "Boxes"],
              ["show_labels", "Labels"],
              ["show_confidence", "Confidence"],
              ["show_driver_roi", "Driver ROI"],
            ].map(([key, label]) => (
              <button
                key={key}
                type="button"
                className={`btn ${settings?.ui?.[key] ? "btn-primary" : ""}`}
                style={{ padding: "6px 11px", fontSize: "0.78rem" }}
                onClick={() => toggleUiSetting(key)}
              >
                {label}
              </button>
            ))}
            <button
              type="button"
              className={`btn ${settings?.alerts?.audio_enabled ? "btn-primary" : ""}`}
              style={{ padding: "6px 11px", fontSize: "0.78rem", marginLeft: "auto" }}
              onClick={toggleAudio}
            >
              {settings?.alerts?.audio_enabled ? <Volume2 size={14} /> : <VolumeX size={14} />}
              Audio {settings?.alerts?.audio_enabled ? "On" : "Muted"}
            </button>
          </div>
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
          <RiskGauge risk={frame?.risk} />

          <div className="panel">
            <div className="panel-header" style={{ marginBottom: 8 }}>
              <h3 className="panel-title">Quality & Telemetry</h3>
              <span className="mono" style={{ fontSize: "0.82rem", color: "var(--accent-cyan)" }}>
                Quality: {frame?.monitoring_quality ?? 0}%
              </span>
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8, fontSize: "0.82rem" }}>
              <div>Brightness: <span className="mono">{frame?.brightness ?? "—"}</span></div>
              <div>Total Events: <span className="mono">{frame?.total_events ?? 0}</span></div>
              <div>Blink Rate: <span className="mono">{frame?.ear?.blink_rate_per_min ?? 0}/min</span></div>
              <div>Blink Count: <span className="mono">{frame?.ear?.blink_count ?? 0}</span></div>
              <div>Head Pitch: <span className="mono">{frame?.distraction?.pitch_deg ?? "—"}°</span></div>
              <div>Head Yaw: <span className="mono">{frame?.distraction?.yaw_deg ?? "—"}°</span></div>
              <div>Head Roll: <span className="mono">{frame?.distraction?.roll_deg ?? "—"}°</span></div>
              <div>Distraction: <span className="mono">{frame?.distraction?.distraction_duration ?? 0}s</span></div>
            </div>
          </div>
        </div>
      </div>

      {/* 8 Behaviour Monitoring Cards */}
      <div className="kpi-grid">
        <div className="kpi-card">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <span className="kpi-label">Drowsiness</span>
            <span className={statusTone(drowsyStatus)}>{drowsyStatus}</span>
          </div>
          <div className="mono" style={{ fontSize: "0.88rem" }}>
            PERCLOS: {frame?.ear?.perclos != null ? `${(frame.ear.perclos * 100).toFixed(1)}%` : "—"}
          </div>
          <div style={{ fontSize: "0.76rem", color: "var(--text-muted)" }}>
            Nodding: {frame?.ear?.nodding_detected ? "Detected" : "None"}
          </div>
        </div>

        <div className="kpi-card">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <span className="kpi-label">Eye Closure</span>
            <span className="mono" style={{ fontSize: "0.8rem" }}>
              Thr: {frame?.ear?.threshold ?? "0.21"}
            </span>
          </div>
          <div className="kpi-value mono" style={{ fontSize: "1.35rem" }}>
            EAR: {frame?.ear?.avg ?? "—"}
          </div>
          <div style={{ fontSize: "0.76rem", color: "var(--text-muted)" }}>
            Continuous Closure: <span className="mono">{frame?.ear?.eye_closure_duration ?? 0}s</span>
          </div>
        </div>

        <div className="kpi-card">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <span className="kpi-label">Yawning</span>
            <span className={`badge ${frame?.yawn?.is_yawning ? "badge-warn" : "badge-ok"}`}>
              {frame?.yawn?.is_yawning ? "Active Yawn" : "Normal"}
            </span>
          </div>
          <div className="kpi-value mono" style={{ fontSize: "1.35rem" }}>
            MAR: {frame?.yawn?.mar ?? "—"} <span style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>(Thr: {frame?.yawn?.threshold ?? "0.46"})</span>
          </div>
          <div style={{ fontSize: "0.76rem", color: "var(--text-muted)" }}>
            Yawn Count: <span className="mono">{frame?.yawn?.yawn_count ?? 0}</span> · Hold: <span className="mono">{frame?.yawn?.yawn_duration ?? 0}s</span> (Recent: {frame?.yawn?.recent_yawn_count ?? 0})
          </div>
        </div>

        <div className="kpi-card">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <span className="kpi-label">Distraction</span>
            <span className={`badge ${frame?.distraction?.is_distracted ? "badge-warn" : "badge-ok"}`}>
              {humanEventName(frame?.distraction?.direction || "forward")}
            </span>
          </div>
          <div className="mono" style={{ fontSize: "0.9rem" }}>
            Duration: {frame?.distraction?.distraction_duration ?? 0}s (Count: {frame?.distraction?.distraction_count ?? 0})
          </div>
          <div style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>
            Estimated head pose & iris offset
          </div>
        </div>

        <div className="kpi-card">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <span className="kpi-label">Mobile Phone</span>
            <span className={`badge ${frame?.objects?.phone_status === "Probable Phone Usage" ? "badge-crit" : "badge-ok"}`}>
              {frame?.objects?.phone_status || "Not Detected"}
            </span>
          </div>
          <div style={{ fontSize: "0.8rem", color: "var(--text-secondary)" }}>
            Confidence: <span className="mono">{frame?.objects?.phone_confidence ?? "—"}</span> · Hold:{" "}
            <span className="mono">{frame?.objects?.phone_usage_duration ?? 0}s</span>
          </div>
          <div style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>
            Critical alarm after 6s continuous use inside driver ROI
          </div>
        </div>

        <div className="kpi-card">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <span className="kpi-label">Seat Belt</span>
            <span className={statusTone(frame?.objects?.seatbelt_status || "Custom Model Required")}>
              {frame?.objects?.seatbelt_status || "Custom Model Required"}
            </span>
          </div>
          <div style={{ fontSize: "0.8rem", color: "var(--text-secondary)" }}>
            Confidence: <span className="mono">{frame?.objects?.seatbelt_confidence ?? "—"}</span>
          </div>
          <div style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>
            Requires custom-trained seatbelt_detector.pt
          </div>
        </div>

        <div className="kpi-card">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <span className="kpi-label">Smoking</span>
            <span className={statusTone(frame?.objects?.smoking_status || "Custom Model Required")}>
              {frame?.objects?.smoking_status || "Custom Model Required"}
            </span>
          </div>
          <div style={{ fontSize: "0.8rem", color: "var(--text-secondary)" }}>
            Confidence: <span className="mono">{frame?.objects?.smoking_confidence ?? "—"}</span>
          </div>
          <div style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>
            Optional custom smoking_detector.pt
          </div>
        </div>

        <div className="kpi-card">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <span className="kpi-label">Eating & Drinking</span>
            <span className={`badge ${frame?.objects?.eating_drinking_status === "Probable Eating/Drinking" ? "badge-warn" : "badge-ok"}`}>
              {frame?.objects?.eating_drinking_status || "Not Detected"}
            </span>
          </div>
          <div style={{ fontSize: "0.8rem", color: "var(--text-secondary)" }}>
            Confidence: <span className="mono">{frame?.objects?.eating_confidence ?? "—"}</span>
          </div>
          <div style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>
            Requires bottle/cup near mouth proximity
          </div>
        </div>
      </div>
    </div>
  );
}
