const API_BASE = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");

export function apiUrl(path) {
  if (path.startsWith("http")) return path;
  return `${API_BASE}${path}`;
}

export function wsUrl(path = "/ws/monitoring") {
  if (import.meta.env.VITE_WS_URL && path === "/ws/monitoring") {
    return import.meta.env.VITE_WS_URL;
  }
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const host = API_BASE ? new URL(API_BASE).host : window.location.host;
  return `${proto}//${host}${path}`;
}

async function request(path, options = {}) {
  const res = await fetch(apiUrl(path), {
    headers: {
      ...(options.body instanceof FormData ? {} : { "Content-Type": "application/json" }),
      ...(options.headers || {}),
    },
    ...options,
  });

  const contentType = res.headers.get("content-type") || "";
  const data = contentType.includes("application/json") ? await res.json() : await res.text();
  if (!res.ok) {
    const detail = typeof data === "object" && data?.detail ? data.detail : `Request failed (${res.status})`;
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return data;
}

export const api = {
  // System & models
  getHealth: () => request("/api/health"),
  getSystemStatus: () => request("/api/system/status"),
  getDevices: () => request("/api/system/devices"),
  getModelsStatus: () => request("/api/models/status"),
  getModelPerformance: () => request("/api/models/performance"),
  getBenchmark: (run = false) => request(`/api/models/benchmark${run ? "?run=true" : ""}`),

  // Live monitoring
  startMonitoring: (payload) =>
    request("/api/monitoring/start", { method: "POST", body: JSON.stringify(payload) }),
  stopMonitoring: () => request("/api/monitoring/stop", { method: "POST" }),
  getMonitoringStatus: () => request("/api/monitoring/status"),
  getMonitoringMetrics: () => request("/api/monitoring/metrics"),
  streamUrl: () => apiUrl(`/api/monitoring/stream?t=${Date.now()}`),

  // Calibration
  startCalibration: (payload) =>
    request("/api/calibration/start", { method: "POST", body: JSON.stringify(payload) }),
  getCalibrationStatus: () => request("/api/calibration/status"),
  resetCalibration: (driverId) =>
    request("/api/calibration/reset", { method: "POST", body: JSON.stringify({ driver_id: driverId }) }),

  // Sessions & events
  getSessions: (params = {}) => {
    const qs = new URLSearchParams(params).toString();
    return request(`/api/sessions${qs ? `?${qs}` : ""}`);
  },
  getSession: (id) => request(`/api/sessions/${id}`),
  deleteSession: (id) => request(`/api/sessions/${id}`, { method: "DELETE" }),

  getEvents: (params = {}) => {
    const clean = Object.fromEntries(
      Object.entries(params).filter(([, v]) => v !== "" && v !== null && v !== undefined)
    );
    const qs = new URLSearchParams(clean).toString();
    return request(`/api/events${qs ? `?${qs}` : ""}`);
  },
  getEvent: (id) => request(`/api/events/${id}`),
  deleteEvent: (id) => request(`/api/events/${id}`, { method: "DELETE" }),
  exportEventsCsvUrl: (params = {}) => {
    const clean = Object.fromEntries(
      Object.entries(params).filter(([, v]) => v !== "" && v !== null && v !== undefined)
    );
    const qs = new URLSearchParams(clean).toString();
    return apiUrl(`/api/events/export/csv${qs ? `?${qs}` : ""}`);
  },

  // Drivers
  getDrivers: () => request("/api/drivers"),
  createDriver: (name) => request("/api/drivers", { method: "POST", body: JSON.stringify({ name }) }),
  updateDriver: (id, name) => request(`/api/drivers/${id}`, { method: "PUT", body: JSON.stringify({ name }) }),
  deleteDriver: (id) => request(`/api/drivers/${id}`, { method: "DELETE" }),
  uploadDriverPhoto: (id, file) => {
    const fd = new FormData();
    fd.append("file", file);
    return request(`/api/drivers/${id}/photo`, { method: "POST", body: fd });
  },

  // Analytics
  getAnalyticsOverview: (includeDemo = false) =>
    request(`/api/analytics/overview?include_demo=${includeDemo}`),
  getBehaviourAnalytics: (params = {}) => {
    const clean = Object.fromEntries(
      Object.entries(params).filter(([, v]) => v !== "" && v !== null && v !== undefined)
    );
    const qs = new URLSearchParams(clean).toString();
    return request(`/api/analytics/behaviour${qs ? `?${qs}` : ""}`);
  },
  getRiskTrends: (params = {}) => {
    const clean = Object.fromEntries(
      Object.entries(params).filter(([, v]) => v !== "" && v !== null && v !== undefined)
    );
    const qs = new URLSearchParams(clean).toString();
    return request(`/api/analytics/risk-trends${qs ? `?${qs}` : ""}`);
  },
  getDriverAnalytics: (id) => request(`/api/analytics/driver/${id}`),

  // Video analysis
  uploadVideo: (file) => {
    const fd = new FormData();
    fd.append("file", file);
    return request("/api/video/upload", { method: "POST", body: fd });
  },
  analyseVideo: (payload) =>
    request("/api/video/analyse", { method: "POST", body: JSON.stringify(payload) }),
  getVideoStatus: (id) => request(`/api/video/status/${id}`),
  cancelVideo: (id) => request(`/api/video/cancel/${id}`, { method: "POST" }),
  downloadAnnotatedVideoUrl: (id) => apiUrl(`/api/video/download/${id}`),

  // Reports
  generateReport: (payload) =>
    request("/api/reports/generate", { method: "POST", body: JSON.stringify(payload) }),
  getReports: () => request("/api/reports"),
  downloadReportUrl: (id) => apiUrl(`/api/reports/${id}/download`),

  // Settings
  getSettings: () => request("/api/settings"),
  updateSettings: (payload) =>
    request("/api/settings", { method: "PUT", body: JSON.stringify(payload) }),
  resetSettings: () => request("/api/settings/reset", { method: "POST" }),
};
