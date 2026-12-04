"""Temporal event-level evaluation comparing predicted behaviour events against ground-truth intervals."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List


@dataclass
class IntervalEvent:
    event_type: str
    start_s: float
    end_s: float


def compute_temporal_event_metrics(
    ground_truth: List[IntervalEvent],
    predictions: List[IntervalEvent],
    monitored_seconds: float,
    valid_monitoring_seconds: float,
    iou_or_overlap_tolerance_s: float = 1.5,
) -> Dict[str, object]:
    """
    Evaluate temporal event detection quality:
    - Event Precision & Recall (matched within overlap/tolerance)
    - False Alerts per Monitoring Hour
    - Missed Event Rate
    - Mean Detection Delay (predicted start - gt start for matched events)
    - Monitoring Availability (%)
    """
    matched_gt = set()
    matched_pred = set()
    delays: List[float] = []

    for gi, gt in enumerate(ground_truth):
        for pi, pred in enumerate(predictions):
            if pi in matched_pred or pred.event_type != gt.event_type:
                continue
            overlaps = (pred.start_s <= gt.end_s + iou_or_overlap_tolerance_s) and (
                pred.end_s >= gt.start_s - iou_or_overlap_tolerance_s
            )
            if overlaps:
                matched_gt.add(gi)
                matched_pred.add(pi)
                delays.append(max(0.0, pred.start_s - gt.start_s))
                break

    tp = len(matched_gt)
    fp = len(predictions) - len(matched_pred)
    fn = len(ground_truth) - len(matched_gt)

    precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if not ground_truth else 0.0)
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    hours = valid_monitoring_seconds / 3600.0 if valid_monitoring_seconds > 0 else 0.0
    false_alerts_per_hour = (fp / hours) if hours > 0 else 0.0
    missed_event_rate = (fn / len(ground_truth)) if ground_truth else 0.0
    mean_delay = sum(delays) / len(delays) if delays else None
    availability_pct = (valid_monitoring_seconds / monitored_seconds) * 100.0 if monitored_seconds > 0 else 0.0

    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "event_precision": round(precision, 4),
        "event_recall": round(recall, 4),
        "false_alerts_per_hour": round(false_alerts_per_hour, 2),
        "missed_event_rate": round(missed_event_rate, 4),
        "mean_detection_delay_seconds": round(mean_delay, 3) if mean_delay is not None else None,
        "monitoring_availability_pct": round(availability_pct, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute event-level temporal metrics from JSON logs.")
    parser.add_argument("--input-json", type=Path, required=True, help="JSON with ground_truth, predictions, durations")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    data = json.loads(args.input_json.read_text(encoding="utf-8"))
    gt = [IntervalEvent(**item) for item in data.get("ground_truth", [])]
    preds = [IntervalEvent(**item) for item in data.get("predictions", [])]
    metrics = compute_temporal_event_metrics(
        ground_truth=gt,
        predictions=preds,
        monitored_seconds=float(data.get("monitored_seconds", 0.0)),
        valid_monitoring_seconds=float(data.get("valid_monitoring_seconds", 0.0)),
    )
    print(json.dumps(metrics, indent=2))
    if args.output_json:
        args.output_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
