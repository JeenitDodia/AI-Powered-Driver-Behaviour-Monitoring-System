import { useCallback, useEffect, useState } from "react";
import {
  AlertTriangle,
  Camera,
  Clock,
  Cpu,
  Database,
  RefreshCw,
  ShieldCheck,
  TrendingUp,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { useApp } from "../context/AppContext";
import { api } from "../services/api";
import { formatDateTime, formatDuration, humanEventName, severityBadgeClass } from "../utils/formatters";

export default function OverviewPage({ onNavigate }) {
  const { systemStatus, modelsStatus, telemetry, refreshCore } = useApp();
  const [overview, setOverview] = useState(null);
  const [includeDemo, setIncludeDemo] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const loadOverview = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const data = await api.getAnalyticsOverview(includeDemo);
      setOverview(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }, [includeDemo]);

  useEffect(() => {
    loadOverview();
  }, [loadOverview]);

  const handleRefresh = async () => {
    await Promise.all([refreshCore(), loadOverview()]);
  };

  const cuda = systemStatus?.cuda;
  const models = modelsStatus?.models || [];

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 10 }}>
        <div>
          <h2 style={{ margin: 0, fontSize: "1.35rem" }}>System Overview</h2>
          <div style={{ fontSize: "0.84rem", color: "var(--text-secondary)" }}>
            Real-time operational status and historical analytics stored in SQLite
          </div>
        </div>
        <div style={{ display: "flex", gap: 10, alignItems: "center" }}>
          <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: "0.82rem", color: "var(--text-secondary)", cursor: "pointer" }}>
            <input
              type="checkbox"
              checked={includeDemo}
              onChange={(e) => setIncludeDemo(e.target.checked)}
            />
            Include demo sessions
          </label>
          <button className="btn" type="button" onClick={handleRefresh}>
            <RefreshCw size={15} /> Refresh
          </button>
          <button className="btn btn-primary" type="button" onClick={() => onNavigate("live")}>
            Open Live Monitor
          </button>
        </div>
      </div>

      {error && <div className="alert-banner critical">{error}</div>}

      <div className="kpi-grid">
        <div className="kpi-card">
          <span className="kpi-label">System Status</span>
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <ShieldCheck size={20} color="var(--status-ok)" />
            <span className="kpi-value" style={{ fontSize: "1.2rem" }}>
              {telemetry?.active ? "Monitoring Live" : "Ready / Standby"}
            </span>
          </div>
          <span style={{ fontSize: "0.78rem", color: "var(--text-muted)" }}>
            {cuda?.available ? `${cuda.device_name} (${cuda.vram_gb} GB)` : "CPU Inference Mode"}
          </span>
        </div>

        <div className="kpi-card">
          <span className="kpi-label">Total Sessions</span>
          <span className="kpi-value mono">{loading ? "—" : overview?.total_sessions ?? 0}</span>
          <span style={{ fontSize: "0.78rem", color: "var(--text-muted)" }}>
            Availability: {overview?.availability_pct != null ? `${overview.availability_pct}%` : "N/A"}
          </span>
        </div>

        <div className="kpi-card">
          <span className="kpi-label">Monitored Duration</span>
          <span className="kpi-value mono">
            {loading ? "—" : formatDuration(overview?.monitored_duration_seconds || 0)}
          </span>
          <span style={{ fontSize: "0.78rem", color: "var(--text-muted)" }}>
            Valid: {formatDuration(overview?.valid_monitoring_duration_seconds || 0)}
          </span>
        </div>

        <div className="kpi-card">
          <span className="kpi-label">Total Events</span>
          <span className="kpi-value mono">{loading ? "—" : overview?.total_events ?? 0}</span>
          <span style={{ fontSize: "0.78rem", color: "var(--status-crit)" }}>
            Critical alerts: {overview?.critical_count ?? 0}
          </span>
        </div>

        <div className="kpi-card">
          <span className="kpi-label">Avg Historical Risk</span>
          <span className="kpi-value mono">
            {overview?.average_historical_risk != null ? overview.average_historical_risk : "—"}
          </span>
          <span style={{ fontSize: "0.78rem", color: "var(--text-muted)" }}>
            Heuristic metric (0–100)
          </span>
        </div>
      </div>

      <div className="grid-2">
        <div className="panel">
          <div className="panel-header">
            <h3 className="panel-title">
              <TrendingUp size={17} color="var(--accent-cyan)" /> Risk Score Trend (Recent Sessions)
            </h3>
          </div>
          {overview?.risk_trend?.length ? (
            <ResponsiveContainer width="100%" height={240}>
              <LineChart data={overview.risk_trend}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(185,228,232,0.14)" />
                <XAxis dataKey="label" stroke="#B9E4E8" fontSize={11} />
                <YAxis domain={[0, 100]} stroke="#B9E4E8" fontSize={11} />
                <Tooltip
                  contentStyle={{
                    background: "rgba(7, 27, 43, 0.9)",
                    backdropFilter: "blur(12px)",
                    border: "1px solid rgba(185, 228, 232, 0.3)",
                    borderRadius: 10,
                    color: "#EEEEEE",
                  }}
                />
                <Line type="monotone" dataKey="average_risk" name="Avg Risk" stroke="#B9E4E8" strokeWidth={2.5} dot />
                <Line type="monotone" dataKey="max_risk" name="Peak Risk" stroke="#167D8D" strokeWidth={2.5} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          ) : (
            <div className="empty-state">
              <Clock size={28} />
              <div>No recorded sessions yet. Start live monitoring or analyse a video to see trends.</div>
            </div>
          )}
        </div>

        <div className="panel">
          <div className="panel-header">
            <h3 className="panel-title">
              <AlertTriangle size={17} color="var(--status-warn)" /> Behaviour Event Distribution
            </h3>
          </div>
          {overview?.behaviour_distribution?.length ? (
            <ResponsiveContainer width="100%" height={240}>
              <BarChart data={overview.behaviour_distribution}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(185,228,232,0.14)" />
                <XAxis
                  dataKey="name"
                  stroke="#B9E4E8"
                  fontSize={10}
                  tickFormatter={(v) => humanEventName(v).slice(0, 14)}
                />
                <YAxis allowDecimals={false} stroke="#B9E4E8" fontSize={11} />
                <Tooltip
                  contentStyle={{
                    background: "rgba(7, 27, 43, 0.9)",
                    backdropFilter: "blur(12px)",
                    border: "1px solid rgba(185, 228, 232, 0.3)",
                    borderRadius: 10,
                    color: "#EEEEEE",
                  }}
                />
                <Bar dataKey="count" name="Events" fill="#167D8D" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          ) : (
            <div className="empty-state">
              <Database size={28} />
              <div>No behaviour events recorded yet.</div>
            </div>
          )}
        </div>
      </div>

      <div className="grid-2">
        <div className="panel">
          <div className="panel-header">
            <h3 className="panel-title">
              <Cpu size={17} color="var(--accent-cyan)" /> Hardware & Model Availability
            </h3>
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.85rem" }}>
              <span style={{ color: "var(--text-secondary)" }}>Detected Cameras</span>
              <span className="mono">{systemStatus?.cameras_count ?? "—"}</span>
            </div>
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.85rem" }}>
              <span style={{ color: "var(--text-secondary)" }}>System RAM / Usage</span>
              <span className="mono">
                {systemStatus?.memory_used_gb ?? "—"} / {systemStatus?.memory_total_gb ?? "—"} GB
              </span>
            </div>
            <div style={{ borderTop: "1px solid var(--border-subtle)", paddingTop: 8, display: "flex", flexDirection: "column", gap: 6 }}>
              {models.map((m) => (
                <div key={m.key} style={{ display: "flex", justifyContent: "space-between", alignItems: "center", fontSize: "0.83rem" }}>
                  <span>{m.display_name}</span>
                  <span className={`badge ${m.available ? "badge-ok" : m.required ? "badge-crit" : "badge-warn"}`}>
                    {m.available ? `Ready (${m.size_mb} MB)` : m.required ? "Missing" : "Custom Model Required"}
                  </span>
                </div>
              ))}
            </div>
          </div>
        </div>

        <div className="panel">
          <div className="panel-header">
            <h3 className="panel-title">
              <Camera size={17} color="var(--accent-cyan)" /> Recent Alerts
            </h3>
            <button className="btn" type="button" onClick={() => onNavigate("events")}>
              View All
            </button>
          </div>
          {overview?.recent_alerts?.length ? (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Event</th>
                    <th>Severity</th>
                    <th>Duration</th>
                    <th>Time</th>
                  </tr>
                </thead>
                <tbody>
                  {overview.recent_alerts.slice(0, 6).map((ev) => (
                    <tr key={ev.id}>
                      <td>{humanEventName(ev.event_type)}</td>
                      <td>
                        <span className={severityBadgeClass(ev.severity)}>{ev.severity}</span>
                      </td>
                      <td className="mono">{ev.duration}s</td>
                      <td style={{ fontSize: "0.78rem", color: "var(--text-secondary)" }}>
                        {formatDateTime(ev.start_time)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="empty-state">No recent alerts stored.</div>
          )}
        </div>
      </div>

      <div className="panel">
        <div className="panel-header">
          <h3 className="panel-title">Recent Monitoring Sessions</h3>
        </div>
        {overview?.recent_sessions?.length ? (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Session ID</th>
                  <th>Driver</th>
                  <th>Mode</th>
                  <th>Start Time</th>
                  <th>Duration</th>
                  <th>Avg Risk</th>
                  <th>Events</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                {overview.recent_sessions.map((s) => (
                  <tr key={s.id}>
                    <td className="mono">{s.id}</td>
                    <td>{s.driver_name}</td>
                    <td>{humanEventName(s.monitoring_mode)}</td>
                    <td style={{ fontSize: "0.8rem" }}>{formatDateTime(s.start_time)}</td>
                    <td className="mono">{formatDuration(s.duration)}</td>
                    <td className="mono">{s.average_risk_score ?? "—"}</td>
                    <td className="mono">{s.total_events}</td>
                    <td>
                      <span className="badge badge-info">{s.session_status}</span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="empty-state">No monitoring sessions saved in database yet.</div>
        )}
      </div>
    </div>
  );
}
