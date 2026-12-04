import { useCallback, useEffect, useState } from "react";
import { Activity, Cpu, Play, RefreshCw } from "lucide-react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../services/api";
import { formatDateTime } from "../utils/formatters";

export default function ModelPerformancePage() {
  const [modelsStatus, setModelsStatus] = useState(null);
  const [evaluations, setEvaluations] = useState([]);
  const [benchmark, setBenchmark] = useState(null);
  const [runningBench, setRunningBench] = useState(false);
  const [error, setError] = useState("");

  const loadAll = useCallback(async () => {
    setError("");
    try {
      const [statusRes, perfRes, benchRes] = await Promise.all([
        api.getModelsStatus(),
        api.getModelPerformance(),
        api.getBenchmark(false),
      ]);
      setModelsStatus(statusRes);
      setEvaluations(perfRes.evaluations || []);
      setBenchmark(benchRes?.presets ? benchRes : null);
    } catch (err) {
      setError(err.message);
    }
  }, []);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  const handleRunBenchmark = async () => {
    setRunningBench(true);
    setError("");
    try {
      const res = await api.getBenchmark(true);
      setBenchmark(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setRunningBench(false);
    }
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 10 }}>
        <div>
          <h2 style={{ margin: 0, fontSize: "1.35rem" }}>Model Availability, Evaluation & Benchmarks</h2>
          <div style={{ fontSize: "0.84rem", color: "var(--text-secondary)" }}>
            Displays only authentic evaluation reports from <span className="mono">models/evaluations/</span> and live hardware benchmarks
          </div>
        </div>
        <div style={{ display: "flex", gap: 8 }}>
          <button className="btn" type="button" onClick={loadAll}>
            <RefreshCw size={15} /> Refresh
          </button>
          <button className="btn btn-primary" type="button" disabled={runningBench} onClick={handleRunBenchmark}>
            <Play size={15} /> {runningBench ? "Benchmarking..." : "Run Local Benchmark"}
          </button>
        </div>
      </div>

      {error && <div className="alert-banner critical">{error}</div>}

      {/* Registered Models Availability */}
      <div className="panel">
        <div className="panel-header">
          <h3 className="panel-title">
            <Cpu size={17} color="var(--accent-cyan)" /> Configured Models
          </h3>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th>Type</th>
                <th>Status</th>
                <th>Size</th>
                <th>Path / Notes</th>
              </tr>
            </thead>
            <tbody>
              {(modelsStatus?.models || []).map((m) => (
                <tr key={m.key}>
                  <td style={{ fontWeight: 600 }}>{m.display_name}</td>
                  <td>{m.kind}</td>
                  <td>
                    <span className={`badge ${m.available ? "badge-ok" : m.required ? "badge-crit" : "badge-warn"}`}>
                      {m.available ? "Loaded / Ready" : m.required ? "Missing Pretrained" : "Custom Model Required"}
                    </span>
                  </td>
                  <td className="mono">{m.available ? `${m.size_mb} MB` : "—"}</td>
                  <td style={{ fontSize: "0.78rem", color: "var(--text-secondary)" }}>{m.notes}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Hardware Benchmark Results */}
      <div className="panel">
        <div className="panel-header">
          <h3 className="panel-title">
            <Activity size={17} color="var(--accent-cyan)" /> Local Hardware Inference Benchmark
          </h3>
          {benchmark?.benchmarked_at && (
            <span className="mono" style={{ fontSize: "0.76rem", color: "var(--text-muted)" }}>
              Measured: {formatDateTime(benchmark.benchmarked_at)} ({benchmark.gpu_name || "CPU"})
            </span>
          )}
        </div>
        {benchmark?.presets?.length ? (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Preset</th>
                  <th>Resolution</th>
                  <th>YOLO imgsz / Skip</th>
                  <th>Avg FPS</th>
                  <th>Min / Max FPS</th>
                  <th>Median Latency</th>
                  <th>P95 Latency</th>
                  <th>Peak RAM / VRAM</th>
                </tr>
              </thead>
              <tbody>
                {benchmark.presets.map((row) => (
                  <tr key={row.preset}>
                    <td style={{ fontWeight: 600, textTransform: "capitalize" }}>{row.preset.replace("_", " ")}</td>
                    <td className="mono">{row.resolution}</td>
                    <td className="mono">{row.yolo_imgsz} / skip {row.yolo_frame_skip}</td>
                    <td className="mono">{row.avg_fps}</td>
                    <td className="mono">{row.min_fps} / {row.max_fps}</td>
                    <td className="mono">{row.median_latency_ms} ms</td>
                    <td className="mono">{row.p95_latency_ms} ms</td>
                    <td className="mono">
                      {row.peak_ram_mb} MB {row.peak_gpu_vram_mb != null ? `/ ${row.peak_gpu_vram_mb} MB VRAM` : ""}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="empty-state">
            <div>No local benchmark saved yet. Click "Run Local Benchmark" above to measure actual FPS, latency, RAM, and GPU memory on this machine.</div>
          </div>
        )}
      </div>

      {/* Model Evaluation Reports */}
      {evaluations.length === 0 ? (
        <div className="panel empty-state">
          <div style={{ fontWeight: 600, fontSize: "1rem" }}>Evaluation Not Available</div>
          <div style={{ maxWidth: 620, fontSize: "0.86rem", lineHeight: 1.5 }}>
            No custom model evaluation JSON reports were found in <span className="mono">models/evaluations/</span>.
            Train a custom model and run{" "}
            <span className="mono">python training/evaluate_model.py --type yolo --weights models/custom/seatbelt_detector.pt --data ...</span>{" "}
            to populate genuine precision, recall, F1, mAP@50, mAP@50-95, confusion matrix, and loss curves.
          </div>
        </div>
      ) : (
        evaluations.map((ev, idx) => {
          const hist = ev.training_history;
          const chartData =
            hist?.epochs?.map((ep, i) => ({
              epoch: ep,
              train_loss: hist.train_loss?.[i],
              val_loss: hist.val_loss?.[i],
            })) || [];

          return (
            <div key={`${ev.model_name}-${idx}`} className="panel" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
              <div className="panel-header">
                <div>
                  <h3 className="panel-title">{ev.model_name} (v{ev.model_version})</h3>
                  <div style={{ fontSize: "0.78rem", color: "var(--text-secondary)" }}>
                    Dataset: {ev.dataset_name} · Evaluated: {formatDateTime(ev.evaluated_at)} · Device: {ev.device || "N/A"}
                  </div>
                </div>
                <span className="badge badge-info mono">{ev.model_size_mb ?? "—"} MB</span>
              </div>

              <div className="kpi-grid">
                <div className="kpi-card">
                  <span className="kpi-label">Precision</span>
                  <span className="kpi-value mono">{ev.precision ?? "—"}</span>
                </div>
                <div className="kpi-card">
                  <span className="kpi-label">Recall</span>
                  <span className="kpi-value mono">{ev.recall ?? "—"}</span>
                </div>
                <div className="kpi-card">
                  <span className="kpi-label">F1 Score</span>
                  <span className="kpi-value mono">{ev.f1 ?? "—"}</span>
                </div>
                <div className="kpi-card">
                  <span className="kpi-label">mAP@50 / Accuracy</span>
                  <span className="kpi-value mono">{ev.map50 ?? ev.accuracy ?? "—"}</span>
                </div>
                <div className="kpi-card">
                  <span className="kpi-label">mAP@50–95 / FPS</span>
                  <span className="kpi-value mono">
                    {ev.map50_95 != null ? ev.map50_95 : ev.fps != null ? `${ev.fps} FPS` : "—"}
                  </span>
                </div>
              </div>

              {chartData.length > 0 && (
                <div>
                  <h4 style={{ margin: "4px 0 8px", fontSize: "0.86rem" }}>Training / Validation Loss Curve</h4>
                  <ResponsiveContainer width="100%" height={220}>
                    <LineChart data={chartData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(185,228,232,0.14)" />
                      <XAxis dataKey="epoch" stroke="#B9E4E8" fontSize={11} />
                      <YAxis stroke="#B9E4E8" fontSize={11} />
                      <Tooltip contentStyle={{ background: "rgba(7, 27, 43, 0.9)", border: "1px solid rgba(185, 228, 232, 0.3)", borderRadius: 10 }} />
                      <Legend />
                      <Line type="monotone" dataKey="train_loss" name="Train Loss" stroke="#B9E4E8" strokeWidth={2} dot={false} />
                      <Line type="monotone" dataKey="val_loss" name="Val Loss" stroke="#167D8D" strokeWidth={2} dot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              )}

              {ev.confusion_matrix?.matrix?.length > 0 && (
                <div className="table-wrap">
                  <h4 style={{ margin: "4px 0 8px", fontSize: "0.86rem" }}>Confusion Matrix</h4>
                  <table>
                    <thead>
                      <tr>
                        <th>True \ Pred</th>
                        {ev.confusion_matrix.labels.map((lbl) => (
                          <th key={lbl}>{lbl}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {ev.confusion_matrix.matrix.map((row, rIdx) => (
                        <tr key={rIdx}>
                          <td style={{ fontWeight: 600 }}>{ev.confusion_matrix.labels[rIdx] || rIdx}</td>
                          {row.map((cell, cIdx) => (
                            <td key={cIdx} className="mono">{cell}</td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          );
        })
      )}
    </div>
  );
}
