import { useEffect, useState } from "react";
import { Download, FileCheck, Film, Play, StopCircle, Upload } from "lucide-react";
import { useApp } from "../context/AppContext";
import { api } from "../services/api";
import { formatDuration, humanEventName, severityBadgeClass } from "../utils/formatters";

export default function VideoAnalysisPage() {
  const { drivers } = useApp();
  const [file, setFile] = useState(null);
  const [uploadInfo, setUploadInfo] = useState(null);
  const [driverId, setDriverId] = useState("");
  const [exportAnnotated, setExportAnnotated] = useState(true);
  const [job, setJob] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [dragging, setDragging] = useState(false);

  useEffect(() => {
    if (!job || !["queued", "running"].includes(job.status)) return undefined;
    const timer = setInterval(async () => {
      try {
        const updated = await api.getVideoStatus(job.job_id);
        setJob(updated);
        if (!["queued", "running"].includes(updated.status)) {
          clearInterval(timer);
        }
      } catch {
        clearInterval(timer);
      }
    }, 800);
    return () => clearInterval(timer);
  }, [job]);

  const handleFilePick = async (pickedFile) => {
    if (!pickedFile) return;
    setError("");
    setFile(pickedFile);
    setJob(null);
    setBusy(true);
    try {
      const uploaded = await api.uploadVideo(pickedFile);
      setUploadInfo(uploaded);
    } catch (err) {
      setError(err.message);
      setUploadInfo(null);
    } finally {
      setBusy(false);
    }
  };

  const handleAnalyse = async () => {
    if (!uploadInfo?.file_id) return;
    setError("");
    setBusy(true);
    try {
      const started = await api.analyseVideo({
        file_id: uploadInfo.file_id,
        driver_id: driverId || null,
        export_annotated: exportAnnotated,
      });
      setJob(started);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleCancel = async () => {
    if (!job?.job_id) return;
    try {
      const res = await api.cancelVideo(job.job_id);
      setJob(res);
    } catch (err) {
      setError(err.message);
    }
  };

  const handleGenerateSessionReport = async () => {
    if (!job?.session_id) return;
    try {
      const rep = await api.generateReport({
        report_type: "session",
        file_format: "pdf",
        session_id: job.session_id,
      });
      window.open(api.downloadReportUrl(rep.id), "_blank");
    } catch (err) {
      setError(err.message);
    }
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
      <div>
        <h2 style={{ margin: 0, fontSize: "1.35rem" }}>Recorded Video Analysis</h2>
        <div style={{ fontSize: "0.84rem", color: "var(--text-secondary)" }}>
          Process MP4, AVI, MOV, or MKV dashcam/cabin recordings offline through the full CV pipeline using media timestamps
        </div>
      </div>

      {error && <div className="alert-banner critical">{error}</div>}

      <div className="grid-2">
        <div
          className="panel"
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            const dropped = e.dataTransfer.files?.[0];
            if (dropped) handleFilePick(dropped);
          }}
          style={{
            borderStyle: "dashed",
            borderWidth: 2,
            borderColor: dragging ? "var(--accent-cyan)" : "var(--border-subtle)",
            display: "flex",
            flexDirection: "column",
            alignItems: "center",
            justifyContent: "center",
            gap: 12,
            minHeight: 220,
            textAlign: "center",
          }}
        >
          <Upload size={34} color="var(--accent-cyan)" />
          <div style={{ fontWeight: 600 }}>Drag & drop driving video here</div>
          <div style={{ fontSize: "0.8rem", color: "var(--text-secondary)" }}>
            Supported formats: MP4, AVI, MOV, MKV
          </div>
          <label className="btn btn-primary" style={{ cursor: "pointer" }}>
            Choose Video File
            <input
              type="file"
              accept=".mp4,.avi,.mov,.mkv,video/*"
              style={{ display: "none" }}
              onChange={(e) => handleFilePick(e.target.files?.[0])}
            />
          </label>
          {file && (
            <div style={{ fontSize: "0.82rem", color: "var(--accent-cyan)" }}>
              <FileCheck size={14} style={{ verticalAlign: "middle", marginRight: 5 }} />
              {file.name} ({(file.size / (1024 * 1024)).toFixed(2)} MB)
            </div>
          )}
        </div>

        <div className="panel" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
          <h3 className="panel-title">
            <Film size={17} color="var(--accent-cyan)" /> Analysis Configuration
          </h3>

          {uploadInfo && (
            <div style={{ fontSize: "0.82rem", color: "var(--text-secondary)", background: "var(--bg-input)", padding: 10, borderRadius: 8 }}>
              <div>Duration: <span className="mono">{formatDuration(uploadInfo.duration_seconds)}</span></div>
              <div>Resolution: <span className="mono">{uploadInfo.width}x{uploadInfo.height}</span> @ <span className="mono">{uploadInfo.fps} FPS</span></div>
              <div>Total Frames: <span className="mono">{uploadInfo.frame_count}</span></div>
            </div>
          )}

          <div>
            <label style={{ fontSize: "0.78rem", color: "var(--text-secondary)", display: "block", marginBottom: 4 }}>
              Driver Profile
            </label>
            <select className="select" value={driverId} onChange={(e) => setDriverId(e.target.value)}>
              <option value="">Unassigned</option>
              {drivers.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name}
                </option>
              ))}
            </select>
          </div>

          <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: "0.84rem", cursor: "pointer" }}>
            <input
              type="checkbox"
              checked={exportAnnotated}
              onChange={(e) => setExportAnnotated(e.target.checked)}
            />
            Export annotated output video with landmarks & bounding boxes
          </label>

          <div style={{ display: "flex", gap: 10, marginTop: "auto" }}>
            <button
              type="button"
              className="btn btn-primary"
              disabled={!uploadInfo || busy || ["queued", "running"].includes(job?.status)}
              onClick={handleAnalyse}
            >
              <Play size={15} /> Start Analysis
            </button>
            {["queued", "running"].includes(job?.status) && (
              <button type="button" className="btn btn-danger" onClick={handleCancel}>
                <StopCircle size={15} /> Cancel
              </button>
            )}
          </div>
        </div>
      </div>

      {job && (
        <div className="panel" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
          <div className="panel-header">
            <h3 className="panel-title">Job Status: {humanEventName(job.status)}</h3>
            <div style={{ display: "flex", gap: 10 }}>
              {job.status === "completed" && job.session_id && (
                <button type="button" className="btn" onClick={handleGenerateSessionReport}>
                  <Download size={14} /> Download PDF Report
                </button>
              )}
              {job.status === "completed" && job.annotated_available && (
                <a className="btn btn-primary" href={api.downloadAnnotatedVideoUrl(job.job_id)} download>
                  <Download size={14} /> Download Annotated Video
                </a>
              )}
            </div>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.84rem" }}>
              <span>
                Processed Frames: <strong className="mono">{job.processed_frames}</strong> /{" "}
                <span className="mono">{job.total_frames}</span>
              </span>
              <span className="mono">
                {job.progress_pct}% {job.eta_seconds != null ? `(ETA: ${job.eta_seconds}s)` : ""}
              </span>
            </div>
            <div style={{ height: 10, background: "var(--bg-input)", borderRadius: 8, overflow: "hidden" }}>
              <div
                style={{
                  height: "100%",
                  width: `${job.progress_pct || 0}%`,
                  background: job.status === "failed" ? "var(--status-crit)" : "var(--accent-cyan)",
                  transition: "width 0.3s ease",
                }}
              />
            </div>
          </div>

          {job.error && <div className="alert-banner critical">{job.error}</div>}

          {job.summary && (
            <div className="kpi-grid">
              <div className="kpi-card">
                <span className="kpi-label">Video Duration</span>
                <span className="kpi-value mono">{formatDuration(job.summary.duration_seconds)}</span>
              </div>
              <div className="kpi-card">
                <span className="kpi-label">Valid Monitoring</span>
                <span className="kpi-value mono">{formatDuration(job.summary.valid_monitoring_duration)}</span>
              </div>
              <div className="kpi-card">
                <span className="kpi-label">Avg Risk Score</span>
                <span className="kpi-value mono">{job.summary.average_risk_score ?? "—"}</span>
              </div>
              <div className="kpi-card">
                <span className="kpi-label">Confirmed Events</span>
                <span className="kpi-value mono">{job.summary.total_events}</span>
              </div>
            </div>
          )}

          {job.events?.length > 0 && (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Event ID</th>
                    <th>Type</th>
                    <th>Start</th>
                    <th>Duration</th>
                    <th>Severity</th>
                    <th>Confidence</th>
                  </tr>
                </thead>
                <tbody>
                  {job.events.map((ev) => (
                    <tr key={ev.id}>
                      <td className="mono">{ev.id}</td>
                      <td>{humanEventName(ev.event_type)}</td>
                      <td style={{ fontSize: "0.8rem" }}>{new Date(ev.start_time).toLocaleTimeString()}</td>
                      <td className="mono">{ev.duration}s</td>
                      <td>
                        <span className={severityBadgeClass(ev.severity)}>{ev.severity}</span>
                      </td>
                      <td className="mono">{ev.confidence ?? "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
