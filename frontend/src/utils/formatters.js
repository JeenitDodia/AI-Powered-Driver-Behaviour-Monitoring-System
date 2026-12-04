export function formatDuration(seconds) {
  if (seconds === null || seconds === undefined || Number.isNaN(seconds)) return "—";
  const s = Math.max(0, Math.floor(seconds));
  const hrs = Math.floor(s / 3600);
  const mins = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  if (hrs > 0) return `${hrs}h ${mins}m ${rem}s`;
  if (mins > 0) return `${mins}m ${rem}s`;
  return `${seconds.toFixed(1)}s`;
}

export function formatDateTime(iso) {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return String(iso);
  return d.toLocaleString();
}

export function humanEventName(key) {
  if (!key) return "Unknown";
  return String(key)
    .replace(/_/g, " ")
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

export function severityBadgeClass(severity) {
  const s = String(severity || "").toLowerCase();
  if (s === "critical" || s === "high") return "badge badge-crit";
  if (s === "warning" || s === "medium") return "badge badge-warn";
  if (s === "info") return "badge badge-info";
  return "badge badge-muted";
}

export function riskColor(score) {
  if (score === null || score === undefined) return "#64748b";
  if (score <= 20) return "#34d399";
  if (score <= 40) return "#B9E4E8";
  if (score <= 60) return "#fbbf24";
  if (score <= 80) return "#fb923c";
  return "#f87171";
}
