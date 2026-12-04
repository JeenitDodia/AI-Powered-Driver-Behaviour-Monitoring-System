import { motion } from "framer-motion";
import { riskColor } from "../utils/formatters";

export default function RiskGauge({ risk }) {
  const score = risk?.score;
  const available = score !== null && score !== undefined;
  const displayScore = available ? Math.round(score) : "—";
  const pct = available ? Math.max(0, Math.min(100, score)) : 0;
  const color = riskColor(score);

  const radius = 64;
  const circumference = Math.PI * radius;
  const dashOffset = circumference * (1 - pct / 100);
  const breakdownEntries = Object.entries(risk?.breakdown || {});

  return (
    <div className="panel" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
      <div className="panel-header" style={{ marginBottom: 4 }}>
        <h3 className="panel-title">Heuristic Driver Risk Score</h3>
        <span className={`badge ${available ? "badge-info" : "badge-muted"}`}>
          {risk?.category || "Monitoring Unavailable"}
        </span>
      </div>

      <div style={{ display: "flex", flexDirection: "column", alignItems: "center", paddingTop: 4 }}>
        <svg width="176" height="108" viewBox="0 0 176 108" aria-label="Driver Risk Gauge">
          <defs>
            <filter id="gaugeGlow" x="-20%" y="-20%" width="140%" height="140%">
              <feGaussianBlur stdDeviation="3" result="blur" />
              <feMerge>
                <feMergeNode in="blur" />
                <feMergeNode in="SourceGraphic" />
              </feMerge>
            </filter>
          </defs>
          <path
            d="M 24 90 A 64 64 0 0 1 152 90"
            fill="none"
            stroke="rgba(185,228,232,0.14)"
            strokeWidth="12"
            strokeLinecap="round"
          />
          <path
            d="M 24 90 A 64 64 0 0 1 152 90"
            fill="none"
            stroke={color}
            strokeWidth="12"
            strokeLinecap="round"
            strokeDasharray={circumference}
            strokeDashoffset={dashOffset}
            filter="url(#gaugeGlow)"
            style={{ transition: "stroke-dashoffset 0.35s ease, stroke 0.25s ease" }}
          />
          <text
            x="88"
            y="74"
            textAnchor="middle"
            fill="var(--text-primary)"
            fontSize="28"
            fontWeight="700"
            className="mono"
          >
            {displayScore}
          </text>
          <text x="88" y="94" textAnchor="middle" fill="var(--text-muted)" fontSize="11">
            {available ? "out of 100" : risk?.status === "stale" ? "STALE" : "UNAVAILABLE"}
          </text>
        </svg>
      </div>

      {breakdownEntries.length > 0 && (
        <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
          <div style={{ fontSize: "0.75rem", color: "var(--text-secondary)", fontWeight: 600 }}>
            Contribution Breakdown
          </div>
          {breakdownEntries.map(([key, val]) => (
            <div key={key} style={{ display: "flex", flexDirection: "column", gap: 3 }}>
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.78rem" }}>
                <span style={{ color: "var(--text-secondary)", textTransform: "capitalize" }}>
                  {key.replace(/_/g, " ")}
                </span>
                <span className="mono">{Number(val).toFixed(1)} pts</span>
              </div>
              <div style={{ height: 5, background: "rgba(185,228,232,0.12)", borderRadius: 4, overflow: "hidden" }}>
                <motion.div
                  initial={{ width: 0 }}
                  animate={{ width: `${Math.min(100, (Number(val) / 40) * 100)}%` }}
                  transition={{ duration: 0.3 }}
                  style={{
                    height: "100%",
                    background: `linear-gradient(90deg, #167D8D, ${color})`,
                    borderRadius: 4,
                  }}
                />
              </div>
            </div>
          ))}
        </div>
      )}

      <div style={{ fontSize: "0.72rem", color: "var(--text-muted)", lineHeight: 1.4 }}>
        Experimental heuristic metric for research display only — not a validated crash probability or medical assessment.
      </div>
    </div>
  );
}
