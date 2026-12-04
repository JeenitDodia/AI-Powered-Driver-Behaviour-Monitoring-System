import { useCallback, useEffect, useState } from "react";
import { Download, FilePlus, FileText } from "lucide-react";
import { useApp } from "../context/AppContext";
import { api } from "../services/api";
import { formatDateTime, humanEventName } from "../utils/formatters";

export default function ReportsPage() {
  const { drivers } = useApp();
  const [reports, setReports] = useState([]);
  const [sessions, setSessions] = useState([]);
  const [form, setForm] = useState({
    report_type: "daily",
    file_format: "pdf",
    session_id: "",
    driver_id: "",
    start_date: "",
    end_date: "",
    include_demo: false,
  });
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const loadData = useCallback(async () => {
    try {
      const [repList, sesRes] = await Promise.all([api.getReports(), api.getSessions({ limit: 40 })]);
      setReports(repList || []);
      setSessions(sesRes.items || []);
    } catch (err) {
      setError(err.message);
    }
  }, []);

  useEffect(() => {
    loadData();
  }, [loadData]);

  const handleGenerate = async (e) => {
    e.preventDefault();
    setBusy(true);
    setError("");
    try {
      const payload = {
        report_type: form.report_type,
        file_format: form.file_format,
        session_id: form.report_type === "session" && form.session_id ? form.session_id : null,
        driver_id: form.driver_id || null,
        start_date: form.start_date ? new Date(form.start_date).toISOString() : null,
        end_date: form.end_date ? new Date(form.end_date).toISOString() : null,
        include_demo: form.include_demo,
      };
      await api.generateReport(payload);
      await loadData();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
      <div>
        <h2 style={{ margin: 0, fontSize: "1.35rem" }}>Reports & Exports</h2>
        <div style={{ fontSize: "0.84rem", color: "var(--text-secondary)" }}>
          Generate PDF reports (with charts, event summary, and research disclaimer), CSV tables, or structured JSON exports
        </div>
      </div>

      {error && <div className="alert-banner critical">{error}</div>}

      <form onSubmit={handleGenerate} className="panel" style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(180px, 1fr))", gap: 12, alignItems: "end" }}>
        <div>
          <label style={{ fontSize: "0.75rem", color: "var(--text-secondary)" }}>Report Scope</label>
          <select
            className="select"
            value={form.report_type}
            onChange={(e) => setForm((f) => ({ ...f, report_type: e.target.value }))}
          >
            <option value="session">Individual Session</option>
            <option value="daily">Daily Summary</option>
            <option value="weekly">Weekly Summary</option>
            <option value="monthly">Monthly Summary</option>
            <option value="driver">Driver-Specific</option>
            <option value="custom">Custom Date Range</option>
          </select>
        </div>

        <div>
          <label style={{ fontSize: "0.75rem", color: "var(--text-secondary)" }}>Format</label>
          <select
            className="select"
            value={form.file_format}
            onChange={(e) => setForm((f) => ({ ...f, file_format: e.target.value }))}
          >
            <option value="pdf">PDF (ReportLab)</option>
            <option value="csv">CSV</option>
            <option value="json">JSON</option>
          </select>
        </div>

        {form.report_type === "session" && (
          <div>
            <label style={{ fontSize: "0.75rem", color: "var(--text-secondary)" }}>Session</label>
            <select
              className="select"
              value={form.session_id}
              onChange={(e) => setForm((f) => ({ ...f, session_id: e.target.value }))}
            >
              <option value="">Select Session...</option>
              {sessions.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.id} ({humanEventName(s.monitoring_mode)})
                </option>
              ))}
            </select>
          </div>
        )}

        <div>
          <label style={{ fontSize: "0.75rem", color: "var(--text-secondary)" }}>Driver Filter</label>
          <select
            className="select"
            value={form.driver_id}
            onChange={(e) => setForm((f) => ({ ...f, driver_id: e.target.value }))}
          >
            <option value="">All Drivers</option>
            {drivers.map((d) => (
              <option key={d.id} value={d.id}>{d.name}</option>
            ))}
          </select>
        </div>

        {form.report_type === "custom" && (
          <>
            <div>
              <label style={{ fontSize: "0.75rem", color: "var(--text-secondary)" }}>Start Date</label>
              <input
                type="date"
                className="input"
                value={form.start_date}
                onChange={(e) => setForm((f) => ({ ...f, start_date: e.target.value }))}
              />
            </div>
            <div>
              <label style={{ fontSize: "0.75rem", color: "var(--text-secondary)" }}>End Date</label>
              <input
                type="date"
                className="input"
                value={form.end_date}
                onChange={(e) => setForm((f) => ({ ...f, end_date: e.target.value }))}
              />
            </div>
          </>
        )}

        <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: "0.82rem", color: "var(--text-secondary)" }}>
          <input
            type="checkbox"
            checked={form.include_demo}
            onChange={(e) => setForm((f) => ({ ...f, include_demo: e.target.checked }))}
          />
          Include demo
        </label>

        <button className="btn btn-primary" type="submit" disabled={busy}>
          <FilePlus size={15} /> {busy ? "Generating..." : "Generate Report"}
        </button>
      </form>

      <div className="panel">
        <div className="panel-header">
          <h3 className="panel-title">Generated Reports</h3>
        </div>
        {reports.length === 0 ? (
          <div className="empty-state">
            <FileText size={28} />
            <div>No reports generated yet. Use the form above to generate PDF, CSV, or JSON reports.</div>
          </div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Report ID</th>
                  <th>Title</th>
                  <th>Scope</th>
                  <th>Format</th>
                  <th>Generated</th>
                  <th>Download</th>
                </tr>
              </thead>
              <tbody>
                {reports.map((rep) => (
                  <tr key={rep.id}>
                    <td className="mono">{rep.id}</td>
                    <td>{rep.title}</td>
                    <td>{humanEventName(rep.report_type)}</td>
                    <td className="mono">{rep.file_format.toUpperCase()}</td>
                    <td style={{ fontSize: "0.8rem" }}>{formatDateTime(rep.created_at)}</td>
                    <td>
                      <a className="btn" href={api.downloadReportUrl(rep.id)} download>
                        <Download size={14} /> Download
                      </a>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
