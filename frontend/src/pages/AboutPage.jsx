import { AlertTriangle, Cpu, Eye, Lock, ShieldCheck } from "lucide-react";

export default function AboutPage() {
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
      <div>
        <h2 style={{ margin: 0, fontSize: "1.35rem" }}>About AI-Powered Driver Behaviour Monitoring System</h2>
        <div style={{ fontSize: "0.84rem", color: "var(--text-secondary)" }}>
          Research-oriented Computer Vision and Deep Learning safety telemetry platform
        </div>
      </div>

      <div className="alert-banner warning">
        <div style={{ display: "flex", gap: 10, alignItems: "center" }}>
          <AlertTriangle size={20} />
          <div>
            <strong>Research & Educational Disclaimer:</strong> This system is not a certified automotive safety device or medical diagnostic tool. Predictions and heuristic risk scores (0–100) may be inaccurate under varying cabin lighting, occlusion, or camera angles. Never rely on this software for safe driving or interact with the UI while operating a vehicle.
          </div>
        </div>
      </div>

      <div className="grid-2">
        <div className="panel" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
          <h3 className="panel-title">
            <Eye size={17} color="var(--accent-cyan)" /> Computer Vision Pipeline
          </h3>
          <p style={{ fontSize: "0.86rem", color: "var(--text-secondary)", lineHeight: 1.55, margin: 0 }}>
            Combines <strong>MediaPipe Face Landmarker</strong> (478 landmarks including iris centers),{" "}
            <strong>MediaPipe Pose Landmarker</strong> (upper-body/wrist geometry), and{" "}
            <strong>Ultralytics YOLO11n</strong> object detection inside a configurable driver region of interest.
            Eye Aspect Ratio (EAR), Mouth Aspect Ratio (MAR), rolling-window PERCLOS, blink dynamics, and OpenCV{" "}
            <span className="mono">solvePnP</span> head pose are smoothed over timestamp-driven state machines.
          </p>
        </div>

        <div className="panel" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
          <h3 className="panel-title">
            <Cpu size={17} color="var(--accent-cyan)" /> Hardware-Aware Inference
          </h3>
          <p style={{ fontSize: "0.86rem", color: "var(--text-secondary)", lineHeight: 1.55, margin: 0 }}>
            Automatically detects NVIDIA CUDA GPU acceleration with seamless CPU fallback, configurable input scaling,
            frame-skipping ratios, bounded latest-frame queues, and optional ONNX Runtime export for 8 GB RAM laptops.
          </p>
        </div>

        <div className="panel" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
          <h3 className="panel-title">
            <ShieldCheck size={17} color="var(--status-ok)" /> False Positive Mitigation
          </h3>
          <p style={{ fontSize: "0.86rem", color: "var(--text-secondary)", lineHeight: 1.55, margin: 0 }}>
            Every behaviour passes through a temporal lifecycle (Normal → Potential → Confirmed → Active → Resolved → Cooldown).
            Unavailable, dark, or obstructed faces never trigger false drowsiness alarms, and object detections verify hand/face proximity before confirming phone usage or eating/drinking.
          </p>
        </div>

        <div className="panel" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
          <h3 className="panel-title">
            <Lock size={17} color="var(--accent-cyan)" /> Privacy & Offline Execution
          </h3>
          <p style={{ fontSize: "0.86rem", color: "var(--text-secondary)", lineHeight: 1.55, margin: 0 }}>
            All video inference, SQLite storage, PDF report generation, and pyttsx3 voice alerts run 100% locally on localhost.
            No cloud uploads, no external AI APIs, no facial identity recognition, and event screenshots remain disabled by default.
          </p>
        </div>
      </div>
    </div>
  );
}
