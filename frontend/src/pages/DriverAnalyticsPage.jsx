import { useCallback, useEffect, useState } from "react";
import { BarChart3 } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { useApp } from "../context/AppContext";
import { api } from "../services/api";
import { formatDuration, humanEventName } from "../utils/formatters";

const COLORS = ["#167D8D", "#B9E4E8", "#34d399", "#fbbf24", "#f87171", "#EEEEEE"];

export default function DriverAnalyticsPage() {
  const { drivers } = useApp();
  const [driverId, setDriverId] = useState("");
  const [days, setDays] = useState(30);
  const [includeDemo, setIncludeDemo] = useState(false);
  const [behaviour, setBehaviour] = useState(null);
  const [trends, setTrends] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const loadAnalytics = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const params = { days, include_demo: includeDemo };
      if (driverId) params.driver_id = driverId;
      const [beh, tr] = await Promise.all([
        api.getBehaviourAnalytics(params),
        api.getRiskTrends(params),
      ]);
      setBehaviour(beh);
      setTrends(tr.points || []);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }, [driverId, days, includeDemo]);

  useEffect(() => {
    loadAnalytics();
  }, [loadAnalytics]);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
      <div style={{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: 12, alignItems: "center" }}>
        <div>
          <h2 style={{ margin: 0, fontSize: "1.35rem" }}>Driver Behaviour Analytics</h2>
          <div style={{ fontSize: "0.84rem", color: "var(--text-secondary)" }}>
            Aggregated fatigue, distraction, phone usage, risk trends, and monitoring availability
          </div>
        </div>

        <div style={{ display: "flex", gap: 10, alignItems: "center", flexWrap: "wrap" }}>
          <select className="select" style={{ width: 190 }} value={driverId} onChange={(e) => setDriverId(e.target.value)}>
            <option value="">All Drivers</option>
            {drivers.map((d) => (
              <option key={d.id} value={d.id}>
                {d.name}
              </option>
            ))}
          </select>

          <select className="select" style={{ width: 130 }} value={days} onChange={(e) => setDays(Number(e.target.value))}>
            <option value={7}>Last 7 Days</option>
            <option value={30}>Last 30 Days</option>
            <option value={90}>Last 90 Days</option>
            <option value={365}>Last Year</option>
          </select>

          <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: "0.82rem", color: "var(--text-secondary)" }}>
            <input type="checkbox" checked={includeDemo} onChange={(e) => setIncludeDemo(e.target.checked)} />
            Include demo
          </label>
        </div>
      </div>

      {error && <div className="alert-banner critical">{error}</div>}

      <div className="kpi-grid">
        <div className="kpi-card">
          <span className="kpi-label">Sessions Analysed</span>
          <span className="kpi-value mono">{loading ? "—" : behaviour?.total_sessions ?? 0}</span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Total Duration</span>
          <span className="kpi-value mono">{formatDuration(behaviour?.total_duration_seconds || 0)}</span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Events / Monitoring Hour</span>
          <span className="kpi-value mono">{behaviour?.events_per_hour ?? "—"}</span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Monitoring Availability</span>
          <span className="kpi-value mono">
            {behaviour?.availability_pct != null ? `${behaviour.availability_pct}%` : "—"}
          </span>
        </div>
      </div>

      <div className="grid-2">
        <div className="panel">
          <div className="panel-header">
            <h3 className="panel-title">Heuristic Risk Trends</h3>
          </div>
          {trends.length ? (
            <ResponsiveContainer width="100%" height={250}>
              <LineChart data={trends}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(185,228,232,0.14)" />
                <XAxis dataKey="label" stroke="#B9E4E8" fontSize={11} />
                <YAxis domain={[0, 100]} stroke="#B9E4E8" fontSize={11} />
                <Tooltip contentStyle={{ background: "rgba(7, 27, 43, 0.9)", border: "1px solid rgba(185, 228, 232, 0.3)", borderRadius: 10 }} />
                <Legend />
                <Line type="monotone" dataKey="average_risk" name="Average Risk" stroke="#B9E4E8" strokeWidth={2.5} />
                <Line type="monotone" dataKey="maximum_risk" name="Max Risk" stroke="#f87171" strokeWidth={2.5} />
              </LineChart>
            </ResponsiveContainer>
          ) : (
            <div className="empty-state">
              <BarChart3 size={28} />
              <div>No risk trend data available for the selected filters.</div>
            </div>
          )}
        </div>

        <div className="panel">
          <div className="panel-header">
            <h3 className="panel-title">Daily Fatigue, Distraction, Phone & Yawn Trends</h3>
          </div>
          {behaviour?.daily_trends?.length ? (
            <ResponsiveContainer width="100%" height={250}>
              <BarChart data={behaviour.daily_trends}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(185,228,232,0.14)" />
                <XAxis dataKey="date" stroke="#B9E4E8" fontSize={11} />
                <YAxis allowDecimals={false} stroke="#B9E4E8" fontSize={11} />
                <Tooltip contentStyle={{ background: "rgba(7, 27, 43, 0.9)", border: "1px solid rgba(185, 228, 232, 0.3)", borderRadius: 10 }} />
                <Legend />
                <Bar dataKey="fatigue" name="Fatigue" fill="#f87171" />
                <Bar dataKey="distraction" name="Distraction" fill="#fbbf24" />
                <Bar dataKey="phone_usage" name="Phone" fill="#167D8D" />
                <Bar dataKey="yawning" name="Yawning" fill="#B9E4E8" />
              </BarChart>
            </ResponsiveContainer>
          ) : (
            <div className="empty-state">No daily behaviour trends available yet.</div>
          )}
        </div>
      </div>

      <div className="grid-2">
        <div className="panel">
          <div className="panel-header">
            <h3 className="panel-title">Behaviour Distribution</h3>
          </div>
          {behaviour?.behaviour_distribution?.length ? (
            <ResponsiveContainer width="100%" height={250}>
              <BarChart data={behaviour.behaviour_distribution}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(185,228,232,0.14)" />
                <XAxis dataKey="name" stroke="#B9E4E8" fontSize={10} tickFormatter={(v) => humanEventName(v).slice(0, 12)} />
                <YAxis allowDecimals={false} stroke="#B9E4E8" fontSize={11} />
                <Tooltip contentStyle={{ background: "rgba(7, 27, 43, 0.9)", border: "1px solid rgba(185, 228, 232, 0.3)", borderRadius: 10 }} />
                <Bar dataKey="count" name="Events" fill="#167D8D" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          ) : (
            <div className="empty-state">No behaviour events recorded yet.</div>
          )}
        </div>

        <div className="panel">
          <div className="panel-header">
            <h3 className="panel-title">Severity Distribution</h3>
          </div>
          {behaviour?.severity_distribution?.length ? (
            <ResponsiveContainer width="100%" height={250}>
              <PieChart>
                <Pie
                  data={behaviour.severity_distribution}
                  dataKey="count"
                  nameKey="name"
                  cx="50%"
                  cy="50%"
                  outerRadius={85}
                  label
                >
                  {behaviour.severity_distribution.map((entry, idx) => (
                    <Cell key={entry.name} fill={COLORS[idx % COLORS.length]} />
                  ))}
                </Pie>
                <Tooltip contentStyle={{ background: "rgba(7, 27, 43, 0.9)", border: "1px solid rgba(185, 228, 232, 0.3)", borderRadius: 10 }} />
                <Legend />
              </PieChart>
            </ResponsiveContainer>
          ) : (
            <div className="empty-state">No severity statistics recorded yet.</div>
          )}
        </div>
      </div>
    </div>
  );
}
