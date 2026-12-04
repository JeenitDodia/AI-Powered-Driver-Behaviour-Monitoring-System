import { useEffect, useState } from "react";
import { RotateCcw, Save } from "lucide-react";
import { useApp } from "../context/AppContext";
import { api } from "../services/api";

export default function SettingsPage() {
  const { settings, setSettings, setTheme, refreshCore } = useApp();
  const [draft, setDraft] = useState(null);
  const [saving, setSaving] = useState(false);
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");

  useEffect(() => {
    if (settings) setDraft(structuredClone(settings));
  }, [settings]);

  if (!draft) return <div className="panel">Loading settings...</div>;

  const updateField = (section, key, value) => {
    setDraft((prev) => ({
      ...prev,
      [section]: {
        ...prev[section],
        [key]: value,
      },
    }));
  };

  const handlePresetChange = (preset) => {
    const map = {
      lightweight: { width: 480, height: 360, fps: 15, skip: 4, imgsz: 320 },
      balanced: { width: 640, height: 480, fps: 20, skip: 1, imgsz: 640 },
      high_accuracy: { width: 960, height: 720, fps: 25, skip: 1, imgsz: 640 },
    };
    const p = map[preset];
    setDraft((prev) => ({
      ...prev,
      performance_preset: preset,
      camera: { ...prev.camera, frame_width: p.width, frame_height: p.height, target_fps: p.fps, yolo_frame_skip: p.skip },
      inference: { ...prev.inference, yolo_imgsz: p.imgsz },
    }));
  };

  const handleSave = async (e) => {
    e.preventDefault();
    setSaving(true);
    setMessage("");
    setError("");
    try {
      const saved = await api.updateSettings(draft);
      setSettings(saved);
      setTheme(saved.ui?.theme || "dark");
      setMessage("Settings validated and saved.");
      await refreshCore();
    } catch (err) {
      setError(err.message);
    } finally {
      setSaving(false);
    }
  };

  const handleReset = async () => {
    setSaving(true);
    setMessage("");
    setError("");
    try {
      const defaults = await api.resetSettings();
      setDraft(structuredClone(defaults));
      setSettings(defaults);
      setTheme(defaults.ui?.theme || "dark");
      setMessage("Restored default settings.");
    } catch (err) {
      setError(err.message);
    } finally {
      setSaving(false);
    }
  };

  return (
    <form onSubmit={handleSave} style={{ display: "flex", flexDirection: "column", gap: 18 }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 10 }}>
        <div>
          <h2 style={{ margin: 0, fontSize: "1.35rem" }}>System Settings & Thresholds</h2>
          <div style={{ fontSize: "0.84rem", color: "var(--text-secondary)" }}>
            Configure camera presets, inference hardware, CV thresholds, alert behavior, risk weights, and privacy controls
          </div>
        </div>
        <div style={{ display: "flex", gap: 8 }}>
          <button className="btn" type="button" disabled={saving} onClick={handleReset}>
            <RotateCcw size={15} /> Reset Defaults
          </button>
          <button className="btn btn-primary" type="submit" disabled={saving}>
            <Save size={15} /> {saving ? "Saving..." : "Save Settings"}
          </button>
        </div>
      </div>

      {message && <div className="alert-banner info">{message}</div>}
      {error && <div className="alert-banner critical">{error}</div>}

      <div className="grid-2">
        <div className="panel" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          <h3 className="panel-title">Camera & Performance Preset</h3>
          <div>
            <label style={{ fontSize: "0.75rem", color: "var(--text-secondary)" }}>Preset</label>
            <select
              className="select"
              value={draft.performance_preset || "balanced"}
              onChange={(e) => handlePresetChange(e.target.value)}
            >
              <option value="lightweight">Lightweight (480x360 @ 15 FPS, skip 4)</option>
              <option value="balanced">Balanced (640x480 @ 20 FPS, skip 1, imgsz 640)</option>
              <option value="high_accuracy">High Accuracy (960x720 @ 25 FPS, skip 1)</option>
            </select>
          </div>
          <div className="grid-2">
            <div>
              <label style={{ fontSize: "0.75rem", color: "var(--text-secondary)" }}>Camera Device Index</label>
              <input
                type="number"
                min={0}
                max={16}
                className="input"
                value={draft.camera.device_index}
                onChange={(e) => updateField("camera", "device_index", Number(e.target.value))}
              />
            </div>
            <div>
              <label style={{ fontSize: "0.75rem", color: "var(--text-secondary)" }}>Target FPS</label>
              <input
                type="number"
                min={5}
                max={60}
                className="input"
                value={draft.camera.target_fps}
                onChange={(e) => updateField("camera", "target_fps", Number(e.target.value))}
              />
            </div>
            <div>
              <label style={{ fontSize: "0.75rem", color: "var(--text-secondary)" }}>Width (px)</label>
              <input
                type="number"
                min={320}
                max={1920}
                className="input"
                value={draft.camera.frame_width}
                onChange={(e) => updateField("camera", "frame_width", Number(e.target.value))}
              />
            </div>
            <div>
              <label style={{ fontSize: "0.75rem", color: "var(--text-secondary)" }}>Height (px)</label>
              <input
                type="number"
                min={240}
                max={1080}
                className="input"
                value={draft.camera.frame_height}
                onChange={(e) => updateField("camera", "frame_height", Number(e.target.value))}
              />
            </div>
          </div>
        </div>

        <div className="panel" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          <h3 className="panel-title">Inference & Model Settings</h3>
          <div className="grid-2">
            <div>
              <label style={{ fontSize: "0.75rem", color: "var(--text-secondary)" }}>Inference Device</label>
              <select
                className="select"
                value={draft.inference.device}
                onChange={(e) => updateField("inference", "device", e.target.value)}
              >
                <option value="auto">Auto (CUDA GPU with CPU Fallback)</option>
                <option value="cuda">Force CUDA GPU</option>
                <option value="cpu">Force CPU</option>
              </select>
            </div>
            <div>
              <label style={{ fontSize: "0.75rem", color: "var(--text-secondary)" }}>YOLO Confidence</label>
              <input
                type="number"
                step="0.05"
                min={0.1}
                max={0.95}
                className="input"
                value={draft.inference.yolo_confidence}
                onChange={(e) => updateField("inference", "yolo_confidence", Number(e.target.value))}
              />
            </div>
            <div>
              <label style={{ fontSize: "0.75rem", color: "var(--text-secondary)" }}>YOLO Input Size</label>
              <input
                type="number"
                step={32}
                min={256}
                max={1280}
                className="input"
                value={draft.inference.yolo_imgsz}
                onChange={(e) => updateField("inference", "yolo_imgsz", Number(e.target.value))}
              />
            </div>
            <div>
              <label style={{ fontSize: "0.75rem", color: "var(--text-secondary)" }}>UI Theme</label>
              <select
                className="select"
                value={draft.ui.theme || "dark"}
                onChange={(e) => updateField("ui", "theme", e.target.value)}
              >
                <option value="dark">Dark Graphite</option>
                <option value="light">Light Slate</option>
              </select>
            </div>
          </div>
        </div>
      </div>

      <div className="grid-2">
        <div className="panel" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          <h3 className="panel-title">Detection & Temporal Thresholds</h3>
          <div className="grid-2">
            <div>
              <label style={{ fontSize: "0.75rem", color: "var(--text-secondary)" }}>Default EAR Threshold</label>
              <input
                type="number"
                step="0.01"
                min={0.1}
                max={0.4}
                className="input"
                value={draft.thresholds.ear_threshold}
                onChange={(e) => updateField("thresholds", "ear_threshold", Number(e.target.value))}
              />
            </div>
            <div>
              <label style={{ fontSize: "0.75rem", color: "var(--text-secondary)" }}>MAR Yawn Threshold</label>
              <input
                type="number"
                step="0.02"
                min={0.3}
                max={1.2}
                className="input"
                value={draft.thresholds.mar_threshold}
                onChange={(e) => updateField("thresholds", "mar_threshold", Number(e.target.value))}
              />
            </div>
            <div>
              <label style={{ fontSize: "0.75rem", color: "var(--text-secondary)" }}>PERCLOS Warning (0–1)</label>
              <input
                type="number"
                step="0.02"
                min={0.05}
                max={0.9}
                className="input"
                value={draft.thresholds.perclos_warning_threshold}
                onChange={(e) => updateField("thresholds", "perclos_warning_threshold", Number(e.target.value))}
              />
            </div>
            <div>
              <label style={{ fontSize: "0.75rem", color: "var(--text-secondary)" }}>Eye Closure Warning (s)</label>
              <input
                type="number"
                step="0.1"
                min={0.4}
                max={10}
                className="input"
                value={draft.thresholds.eye_closure_warning_seconds}
                onChange={(e) => updateField("thresholds", "eye_closure_warning_seconds", Number(e.target.value))}
              />
            </div>
            <div>
              <label style={{ fontSize: "0.75rem", color: "var(--text-secondary)" }}>Sustained Eye Alarm (s)</label>
              <input
                type="number"
                step="0.5"
                min={2}
                max={30}
                className="input"
                value={draft.thresholds.sustained_eye_closure_alarm_seconds ?? 6.0}
                onChange={(e) => updateField("thresholds", "sustained_eye_closure_alarm_seconds", Number(e.target.value))}
              />
            </div>
            <div>
              <label style={{ fontSize: "0.75rem", color: "var(--text-secondary)" }}>Phone Critical Alarm (s)</label>
              <input
                type="number"
                step="0.5"
                min={2}
                max={30}
                className="input"
                value={draft.thresholds.phone_critical_seconds ?? 6.0}
                onChange={(e) => updateField("thresholds", "phone_critical_seconds", Number(e.target.value))}
              />
            </div>
            <div>
              <label style={{ fontSize: "0.75rem", color: "var(--text-secondary)" }}>Distraction Duration (s)</label>
              <input
                type="number"
                step="0.2"
                min={0.5}
                max={15}
                className="input"
                value={draft.thresholds.distraction_duration_seconds}
                onChange={(e) => updateField("thresholds", "distraction_duration_seconds", Number(e.target.value))}
              />
            </div>
            <div>
              <label style={{ fontSize: "0.75rem", color: "var(--text-secondary)" }}>Head Yaw Threshold (deg)</label>
              <input
                type="number"
                step="1"
                min={8}
                max={60}
                className="input"
                value={draft.thresholds.head_yaw_threshold_deg}
                onChange={(e) => updateField("thresholds", "head_yaw_threshold_deg", Number(e.target.value))}
              />
            </div>
          </div>
        </div>

        <div className="panel" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          <h3 className="panel-title">Alerts, Modules & Privacy</h3>
          <div className="grid-2">
            <div>
              <label style={{ fontSize: "0.75rem", color: "var(--text-secondary)" }}>Alert Cooldown (s)</label>
              <input
                type="number"
                step="1"
                min={2}
                max={120}
                className="input"
                value={draft.alerts.cooldown_seconds}
                onChange={(e) => updateField("alerts", "cooldown_seconds", Number(e.target.value))}
              />
            </div>
            <div>
              <label style={{ fontSize: "0.75rem", color: "var(--text-secondary)" }}>Audio Volume (0–1)</label>
              <input
                type="number"
                step="0.1"
                min={0}
                max={1}
                className="input"
                value={draft.alerts.volume}
                onChange={(e) => updateField("alerts", "volume", Number(e.target.value))}
              />
            </div>
            <div>
              <label style={{ fontSize: "0.75rem", color: "var(--text-secondary)" }}>Retention Period (days)</label>
              <input
                type="number"
                min={1}
                max={3650}
                className="input"
                value={draft.privacy.retention_days}
                onChange={(e) => updateField("privacy", "retention_days", Number(e.target.value))}
              />
            </div>
          </div>

          <div style={{ display: "flex", flexWrap: "wrap", gap: 14, marginTop: 6, fontSize: "0.84rem" }}>
            <label style={{ display: "flex", alignItems: "center", gap: 6 }}>
              <input
                type="checkbox"
                checked={draft.alerts.voice_enabled}
                onChange={(e) => updateField("alerts", "voice_enabled", e.target.checked)}
              />
              Offline Voice Alerts (pyttsx3)
            </label>
            <label style={{ display: "flex", alignItems: "center", gap: 6 }}>
              <input
                type="checkbox"
                checked={draft.alerts.stationary_mute}
                onChange={(e) => updateField("alerts", "stationary_mute", e.target.checked)}
              />
              Mute Audio (Stationary Test)
            </label>
            <label style={{ display: "flex", alignItems: "center", gap: 6 }}>
              <input
                type="checkbox"
                checked={draft.privacy.save_event_screenshots}
                onChange={(e) => updateField("privacy", "save_event_screenshots", e.target.checked)}
              />
              Capture Event Screenshots
            </label>
          </div>

          <div style={{ borderTop: "1px solid var(--border-subtle)", paddingTop: 8 }}>
            <div style={{ fontSize: "0.78rem", color: "var(--text-secondary)", marginBottom: 6 }}>Enabled Detection Modules</div>
            <div style={{ display: "flex", flexWrap: "wrap", gap: 12, fontSize: "0.82rem" }}>
              {Object.entries(draft.modules || {}).map(([modKey, enabled]) => (
                <label key={modKey} style={{ display: "flex", alignItems: "center", gap: 5, textTransform: "capitalize" }}>
                  <input
                    type="checkbox"
                    checked={Boolean(enabled)}
                    onChange={(e) => updateField("modules", modKey, e.target.checked)}
                  />
                  {modKey.replace(/_/g, " ")}
                </label>
              ))}
            </div>
          </div>
        </div>
      </div>

      <div className="panel">
        <h3 className="panel-title">Heuristic Risk Score Weights</h3>
        <div className="kpi-grid" style={{ marginTop: 10 }}>
          {Object.entries(draft.risk_weights || {}).map(([wKey, wVal]) => (
            <div key={wKey}>
              <label style={{ fontSize: "0.75rem", color: "var(--text-secondary)", textTransform: "capitalize" }}>
                {wKey.replace(/_/g, " ")}
              </label>
              <input
                type="number"
                step="0.5"
                min={0}
                max={100}
                className="input"
                value={wVal}
                onChange={(e) => updateField("risk_weights", wKey, Number(e.target.value))}
              />
            </div>
          ))}
        </div>
      </div>
    </form>
  );
}
