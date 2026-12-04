import { useState } from "react";
import { Edit2, Plus, RotateCcw, Trash2, Upload, UserCheck } from "lucide-react";
import Modal from "../components/Modal";
import { useApp } from "../context/AppContext";
import { api, apiUrl } from "../services/api";
import { formatDateTime, formatDuration } from "../utils/formatters";

export default function DriverProfilesPage() {
  const { drivers, selectedDriverId, setSelectedDriverId, refreshCore } = useApp();
  const [newName, setNewName] = useState("");
  const [editing, setEditing] = useState(null);
  const [editName, setEditName] = useState("");
  const [deleteTarget, setDeleteTarget] = useState(null);
  const [analyticsModal, setAnalyticsModal] = useState(null);
  const [error, setError] = useState("");

  const handleCreate = async (e) => {
    e.preventDefault();
    if (!newName.trim()) return;
    setError("");
    try {
      const created = await api.createDriver(newName.trim());
      setNewName("");
      if (!selectedDriverId) setSelectedDriverId(created.id);
      await refreshCore();
    } catch (err) {
      setError(err.message);
    }
  };

  const handleSaveEdit = async () => {
    if (!editing || !editName.trim()) return;
    setError("");
    try {
      await api.updateDriver(editing.id, editName.trim());
      setEditing(null);
      await refreshCore();
    } catch (err) {
      setError(err.message);
    }
  };

  const handlePhotoUpload = async (driverId, file) => {
    if (!file) return;
    setError("");
    try {
      await api.uploadDriverPhoto(driverId, file);
      await refreshCore();
    } catch (err) {
      setError(err.message);
    }
  };

  const handleResetCalibration = async (driverId) => {
    setError("");
    try {
      await api.resetCalibration(driverId);
      await refreshCore();
    } catch (err) {
      setError(err.message);
    }
  };

  const handleViewAnalytics = async (driverId) => {
    try {
      const data = await api.getDriverAnalytics(driverId);
      setAnalyticsModal(data);
    } catch (err) {
      setError(err.message);
    }
  };

  const handleDelete = async () => {
    if (!deleteTarget) return;
    try {
      await api.deleteDriver(deleteTarget.id);
      if (selectedDriverId === deleteTarget.id) setSelectedDriverId("");
      setDeleteTarget(null);
      await refreshCore();
    } catch (err) {
      setError(err.message);
    }
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
      <div>
        <h2 style={{ margin: 0, fontSize: "1.35rem" }}>Driver Profiles & Personal Calibration</h2>
        <div style={{ fontSize: "0.84rem", color: "var(--text-secondary)" }}>
          Manual profile selection only — no facial recognition or biometric identity matching is performed
        </div>
      </div>

      {error && <div className="alert-banner critical">{error}</div>}

      <form onSubmit={handleCreate} className="panel" style={{ display: "flex", gap: 12, alignItems: "center", flexWrap: "wrap" }}>
        <input
          className="input"
          style={{ maxWidth: 320 }}
          placeholder="Enter new driver profile name..."
          value={newName}
          onChange={(e) => setNewName(e.target.value)}
        />
        <button className="btn btn-primary" type="submit">
          <Plus size={15} /> Create Driver Profile
        </button>
      </form>

      {drivers.length === 0 ? (
        <div className="panel empty-state">
          <UserCheck size={32} />
          <div>No driver profiles created yet. Create one above to store personalized EAR/MAR/head-pose calibration.</div>
        </div>
      ) : (
        <div className="grid-2">
          {drivers.map((drv) => {
            const isSelected = selectedDriverId === drv.id;
            const cal = drv.calibration_data;
            return (
              <div
                key={drv.id}
                className="panel"
                style={{
                  borderColor: isSelected ? "var(--accent-cyan)" : "var(--border-subtle)",
                  display: "flex",
                  flexDirection: "column",
                  gap: 12,
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "start", gap: 12 }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
                    {drv.profile_photo_path ? (
                      <img
                        src={apiUrl(`/api/drivers/${drv.id}/photo`)}
                        alt={drv.name}
                        style={{ width: 48, height: 48, borderRadius: "50%", objectFit: "cover" }}
                      />
                    ) : (
                      <div
                        style={{
                          width: 48,
                          height: 48,
                          borderRadius: "50%",
                          background: "var(--bg-input)",
                          display: "grid",
                          placeItems: "center",
                          fontWeight: 700,
                          color: "var(--accent-cyan)",
                        }}
                      >
                        {drv.name.slice(0, 2).toUpperCase()}
                      </div>
                    )}
                    <div>
                      <div style={{ fontWeight: 700, fontSize: "1.02rem" }}>{drv.name}</div>
                      <div className="mono" style={{ fontSize: "0.74rem", color: "var(--text-muted)" }}>
                        {drv.id} · Created {formatDateTime(drv.created_at)}
                      </div>
                    </div>
                  </div>
                  <span className={`badge ${cal ? "badge-ok" : "badge-muted"}`}>
                    {cal ? `Calibrated (${cal.calibration_quality}%)` : "Uncalibrated"}
                  </span>
                </div>

                <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 8, fontSize: "0.82rem" }}>
                  <div>Sessions: <strong className="mono">{drv.total_sessions}</strong></div>
                  <div>Duration: <strong className="mono">{formatDuration(drv.total_duration)}</strong></div>
                  <div>Avg Risk: <strong className="mono">{drv.average_risk_score ?? "—"}</strong></div>
                </div>

                {cal && (
                  <div className="mono" style={{ fontSize: "0.75rem", background: "var(--bg-input)", padding: 9, borderRadius: 8, color: "var(--text-secondary)" }}>
                    EAR: {cal.baseline_ear} | MAR: {cal.baseline_mar} | Pitch: {cal.baseline_pitch}° | Yaw: {cal.baseline_yaw}°
                  </div>
                )}

                <div style={{ display: "flex", flexWrap: "wrap", gap: 8, marginTop: "auto" }}>
                  <button
                    type="button"
                    className={`btn ${isSelected ? "btn-primary" : ""}`}
                    onClick={() => setSelectedDriverId(drv.id)}
                  >
                    {isSelected ? "Selected Driver" : "Select Active"}
                  </button>
                  <button type="button" className="btn" onClick={() => handleViewAnalytics(drv.id)}>
                    History
                  </button>
                  <label className="btn" style={{ cursor: "pointer" }}>
                    <Upload size={14} /> Photo
                    <input
                      type="file"
                      accept=".jpg,.jpeg,.png,.webp"
                      style={{ display: "none" }}
                      onChange={(e) => handlePhotoUpload(drv.id, e.target.files?.[0])}
                    />
                  </label>
                  <button
                    type="button"
                    className="btn"
                    onClick={() => {
                      setEditing(drv);
                      setEditName(drv.name);
                    }}
                  >
                    <Edit2 size={14} />
                  </button>
                  {cal && (
                    <button type="button" className="btn" onClick={() => handleResetCalibration(drv.id)} title="Reset Calibration">
                      <RotateCcw size={14} />
                    </button>
                  )}
                  <button type="button" className="btn btn-danger" onClick={() => setDeleteTarget(drv)}>
                    <Trash2 size={14} />
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      )}

      <Modal open={Boolean(editing)} title="Edit Driver Name" onClose={() => setEditing(null)}>
        <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <input className="input" value={editName} onChange={(e) => setEditName(e.target.value)} />
          <div style={{ display: "flex", justifyContent: "flex-end", gap: 8 }}>
            <button className="btn" type="button" onClick={() => setEditing(null)}>Cancel</button>
            <button className="btn btn-primary" type="button" onClick={handleSaveEdit}>Save</button>
          </div>
        </div>
      </Modal>

      <Modal open={Boolean(deleteTarget)} title="Delete Driver Profile" onClose={() => setDeleteTarget(null)}>
        <p style={{ color: "var(--text-secondary)" }}>
          Delete profile <strong>{deleteTarget?.name}</strong>? Calibration profiles will be removed; historical sessions are unlinked safely.
        </p>
        <div style={{ display: "flex", justifyContent: "flex-end", gap: 8 }}>
          <button className="btn" type="button" onClick={() => setDeleteTarget(null)}>Cancel</button>
          <button className="btn btn-danger" type="button" onClick={handleDelete}>Delete</button>
        </div>
      </Modal>

      <Modal open={Boolean(analyticsModal)} title={`Driver Summary — ${analyticsModal?.driver?.name}`} onClose={() => setAnalyticsModal(null)}>
        {analyticsModal && (
          <div style={{ display: "flex", flexDirection: "column", gap: 10, fontSize: "0.86rem" }}>
            <div>Total Sessions: <strong className="mono">{analyticsModal.behaviour?.total_sessions}</strong></div>
            <div>Monitored Time: <strong className="mono">{formatDuration(analyticsModal.behaviour?.total_duration_seconds)}</strong></div>
            <div>Total Events: <strong className="mono">{analyticsModal.behaviour?.total_events}</strong></div>
            <div>Events/Hour: <strong className="mono">{analyticsModal.behaviour?.events_per_hour ?? "—"}</strong></div>
          </div>
        )}
      </Modal>
    </div>
  );
}
