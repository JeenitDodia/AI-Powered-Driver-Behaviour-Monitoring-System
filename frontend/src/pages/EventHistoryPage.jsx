import { useCallback, useEffect, useState } from "react";
import { Download, Eye, Search, Trash2 } from "lucide-react";
import Modal from "../components/Modal";
import { useApp } from "../context/AppContext";
import { api, apiUrl } from "../services/api";
import { formatDateTime, humanEventName, severityBadgeClass } from "../utils/formatters";

export default function EventHistoryPage() {
  const { drivers } = useApp();
  const [events, setEvents] = useState([]);
  const [total, setTotal] = useState(0);
  const [page, setPage] = useState(0);
  const limit = 25;

  const [filters, setFilters] = useState({
    search: "",
    driver_id: "",
    event_type: "",
    severity: "",
    start_date: "",
    end_date: "",
    include_demo: "false",
  });
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [detailEvent, setDetailEvent] = useState(null);
  const [deleteTarget, setDeleteTarget] = useState(null);

  const loadEvents = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const res = await api.getEvents({
        ...filters,
        limit,
        offset: page * limit,
      });
      setEvents(res.items || []);
      setTotal(res.total || 0);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }, [filters, page]);

  useEffect(() => {
    loadEvents();
  }, [loadEvents]);

  const confirmDelete = async () => {
    if (!deleteTarget) return;
    try {
      await api.deleteEvent(deleteTarget.id);
      setDeleteTarget(null);
      loadEvents();
    } catch (err) {
      setError(err.message);
    }
  };

  const driverMap = Object.fromEntries(drivers.map((d) => [d.id, d.name]));
  const totalPages = Math.max(1, Math.ceil(total / limit));

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 10 }}>
        <div>
          <h2 style={{ margin: 0, fontSize: "1.35rem" }}>Behaviour Event History</h2>
          <div style={{ fontSize: "0.84rem", color: "var(--text-secondary)" }}>
            Searchable log of confirmed driving behaviour events stored in SQLite
          </div>
        </div>
        <a className="btn btn-primary" href={api.exportEventsCsvUrl(filters)} download>
          <Download size={15} /> Export CSV
        </a>
      </div>

      {error && <div className="alert-banner critical">{error}</div>}

      <div className="panel" style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(160px, 1fr))", gap: 10 }}>
        <div>
          <label style={{ fontSize: "0.72rem", color: "var(--text-secondary)" }}>Search ID / Session</label>
          <div style={{ position: "relative" }}>
            <input
              className="input"
              placeholder="evt_... or ses_..."
              value={filters.search}
              onChange={(e) => {
                setPage(0);
                setFilters((f) => ({ ...f, search: e.target.value }));
              }}
            />
          </div>
        </div>

        <div>
          <label style={{ fontSize: "0.72rem", color: "var(--text-secondary)" }}>Driver</label>
          <select
            className="select"
            value={filters.driver_id}
            onChange={(e) => {
              setPage(0);
              setFilters((f) => ({ ...f, driver_id: e.target.value }));
            }}
          >
            <option value="">All Drivers</option>
            {drivers.map((d) => (
              <option key={d.id} value={d.id}>
                {d.name}
              </option>
            ))}
          </select>
        </div>

        <div>
          <label style={{ fontSize: "0.72rem", color: "var(--text-secondary)" }}>Event Type</label>
          <select
            className="select"
            value={filters.event_type}
            onChange={(e) => {
              setPage(0);
              setFilters((f) => ({ ...f, event_type: e.target.value }));
            }}
          >
            <option value="">All Types</option>
            {[
              "prolonged_eye_closure",
              "drowsiness_perclos",
              "head_nodding",
              "yawn_detected",
              "repeated_yawning",
              "distraction",
              "phone_usage",
              "seatbelt_absent",
              "smoking",
              "eating_drinking",
              "monitoring_unavailable",
            ].map((t) => (
              <option key={t} value={t}>
                {humanEventName(t)}
              </option>
            ))}
          </select>
        </div>

        <div>
          <label style={{ fontSize: "0.72rem", color: "var(--text-secondary)" }}>Severity</label>
          <select
            className="select"
            value={filters.severity}
            onChange={(e) => {
              setPage(0);
              setFilters((f) => ({ ...f, severity: e.target.value }));
            }}
          >
            <option value="">All Severities</option>
            <option value="info">Info (Level 1)</option>
            <option value="warning">Warning (Level 2)</option>
            <option value="critical">Critical (Level 3)</option>
          </select>
        </div>

        <div>
          <label style={{ fontSize: "0.72rem", color: "var(--text-secondary)" }}>From Date</label>
          <input
            type="date"
            className="input"
            value={filters.start_date}
            onChange={(e) => {
              setPage(0);
              setFilters((f) => ({ ...f, start_date: e.target.value }));
            }}
          />
        </div>

        <div>
          <label style={{ fontSize: "0.72rem", color: "var(--text-secondary)" }}>To Date</label>
          <input
            type="date"
            className="input"
            value={filters.end_date}
            onChange={(e) => {
              setPage(0);
              setFilters((f) => ({ ...f, end_date: e.target.value }));
            }}
          />
        </div>

        <div>
          <label style={{ fontSize: "0.72rem", color: "var(--text-secondary)" }}>Demo Records</label>
          <select
            className="select"
            value={filters.include_demo}
            onChange={(e) => {
              setPage(0);
              setFilters((f) => ({ ...f, include_demo: e.target.value }));
            }}
          >
            <option value="false">Exclude Simulated Demo</option>
            <option value="true">Include Simulated Demo</option>
          </select>
        </div>
      </div>

      <div className="panel">
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Event ID</th>
                <th>Driver</th>
                <th>Session</th>
                <th>Type</th>
                <th>Start Time</th>
                <th>Duration</th>
                <th>Severity</th>
                <th>Conf.</th>
                <th>Risk</th>
                <th>Status</th>
                <th>Actions</th>
              </tr>
            </thead>
            <tbody>
              {loading ? (
                <tr>
                  <td colSpan={11} style={{ textAlign: "center", padding: 28 }}>
                    Loading events...
                  </td>
                </tr>
              ) : events.length === 0 ? (
                <tr>
                  <td colSpan={11}>
                    <div className="empty-state">
                      <Search size={26} />
                      <div>No events match the current filters.</div>
                    </div>
                  </td>
                </tr>
              ) : (
                events.map((ev) => (
                  <tr key={ev.id}>
                    <td className="mono">{ev.id}</td>
                    <td>{ev.driver_id ? driverMap[ev.driver_id] || ev.driver_id : "Unassigned"}</td>
                    <td className="mono">{ev.session_id}</td>
                    <td>{humanEventName(ev.event_type)}</td>
                    <td style={{ fontSize: "0.78rem" }}>{formatDateTime(ev.start_time)}</td>
                    <td className="mono">{ev.duration}s</td>
                    <td>
                      <span className={severityBadgeClass(ev.severity)}>{ev.severity}</span>
                    </td>
                    <td className="mono">{ev.confidence ?? "—"}</td>
                    <td className="mono">{ev.risk_contribution}</td>
                    <td>
                      <span className="badge badge-muted">{ev.status}</span>
                    </td>
                    <td>
                      <div style={{ display: "flex", gap: 6 }}>
                        <button
                          type="button"
                          className="btn"
                          style={{ padding: "5px 8px" }}
                          onClick={() => setDetailEvent(ev)}
                          title="Inspect Details"
                        >
                          <Eye size={14} />
                        </button>
                        <button
                          type="button"
                          className="btn btn-danger"
                          style={{ padding: "5px 8px" }}
                          onClick={() => setDeleteTarget(ev)}
                          title="Delete Event"
                        >
                          <Trash2 size={14} />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>

        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginTop: 14 }}>
          <span style={{ fontSize: "0.82rem", color: "var(--text-secondary)" }}>
            Showing page {page + 1} of {totalPages} ({total} total events)
          </span>
          <div style={{ display: "flex", gap: 8 }}>
            <button className="btn" type="button" disabled={page === 0} onClick={() => setPage((p) => p - 1)}>
              Previous
            </button>
            <button
              className="btn"
              type="button"
              disabled={page + 1 >= totalPages}
              onClick={() => setPage((p) => p + 1)}
            >
              Next
            </button>
          </div>
        </div>
      </div>

      <Modal open={Boolean(detailEvent)} title={`Event Details — ${detailEvent?.id}`} onClose={() => setDetailEvent(null)}>
        {detailEvent && (
          <div style={{ display: "flex", flexDirection: "column", gap: 12, fontSize: "0.86rem" }}>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
              <div><strong>Type:</strong> {humanEventName(detailEvent.event_type)}</div>
              <div><strong>Severity:</strong> {detailEvent.severity}</div>
              <div><strong>Start:</strong> {formatDateTime(detailEvent.start_time)}</div>
              <div><strong>End:</strong> {formatDateTime(detailEvent.end_time)}</div>
              <div><strong>Duration:</strong> {detailEvent.duration}s</div>
              <div><strong>Risk Contribution:</strong> {detailEvent.risk_contribution} pts</div>
            </div>
            {detailEvent.screenshot_path && (
              <img
                src={apiUrl(`/api/events/${detailEvent.id}/screenshot`)}
                alt="Event Capture"
                style={{ width: "100%", borderRadius: 8, border: "1px solid var(--border-subtle)" }}
              />
            )}
            <pre
              className="mono"
              style={{
                background: "var(--bg-input)",
                padding: 12,
                borderRadius: 8,
                overflowX: "auto",
                fontSize: "0.78rem",
              }}
            >
              {JSON.stringify(detailEvent.metadata || {}, null, 2)}
            </pre>
          </div>
        )}
      </Modal>

      <Modal open={Boolean(deleteTarget)} title="Confirm Event Deletion" onClose={() => setDeleteTarget(null)}>
        <p style={{ color: "var(--text-secondary)", fontSize: "0.9rem" }}>
          Permanently delete event <strong className="mono">{deleteTarget?.id}</strong> ({humanEventName(deleteTarget?.event_type)})?
        </p>
        <div style={{ display: "flex", justifyContent: "flex-end", gap: 10 }}>
          <button className="btn" type="button" onClick={() => setDeleteTarget(null)}>
            Cancel
          </button>
          <button className="btn btn-danger" type="button" onClick={confirmDelete}>
            Delete Permanently
          </button>
        </div>
      </Modal>
    </div>
  );
}
