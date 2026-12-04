"""Report generation service producing PDF (ReportLab), CSV, and JSON reports."""

from __future__ import annotations

import csv
import json
import uuid
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.shapes import Drawing, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from backend.app.analysis.risk_scoring import RISK_DISCLAIMER
from backend.app.config import get_config
from backend.app.database.models import BehaviourEvent, Driver, MonitoringSession, Report
from backend.app.database.repositories import ReportRepository


class ReportService:
    """Generates analytical reports from persisted monitoring sessions and behaviour events."""

    @property
    def _cfg(self):
        return get_config()

    def generate(
        self,
        db: Session,
        report_type: str,
        file_format: str,
        session_id: Optional[str] = None,
        driver_id: Optional[str] = None,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        include_demo: bool = False,
    ) -> Report:
        sessions, events, period_label, title = self._collect_scope(
            db, report_type, session_id, driver_id, start_date, end_date, include_demo
        )
        driver_name = "All Drivers"
        if driver_id:
            drv = db.get(Driver, driver_id)
            driver_name = drv.name if drv else driver_id

        summary = self._build_summary(sessions, events, driver_name, period_label, title)
        filename = f"dms_report_{report_type}_{uuid.uuid4().hex[:8]}.{file_format}"
        out_path = self._cfg.reports_dir / filename
        out_path.parent.mkdir(parents=True, exist_ok=True)

        if file_format == "json":
            self._write_json(out_path, summary, sessions, events)
        elif file_format == "csv":
            self._write_csv(out_path, events)
        else:
            self._write_pdf(out_path, summary, events)

        repo = ReportRepository(db)
        rel_path = f"reports/{filename}"
        return repo.create(
            report_type=report_type,
            file_format=file_format,
            file_path=rel_path,
            title=title,
            driver_id=driver_id,
            session_id=session_id,
        )

    def _collect_scope(
        self,
        db: Session,
        report_type: str,
        session_id: Optional[str],
        driver_id: Optional[str],
        start_date: Optional[datetime],
        end_date: Optional[datetime],
        include_demo: bool,
    ) -> Tuple[List[MonitoringSession], List[BehaviourEvent], str, str]:
        now = datetime.now(timezone.utc)
        if report_type == "session" and session_id:
            ses = db.get(MonitoringSession, session_id)
            sessions = [ses] if ses else []
            period = ses.start_time.strftime("%Y-%m-%d %H:%M UTC") if ses else "N/A"
            title = f"DMS Session Report ({session_id})"
        else:
            if report_type == "daily":
                start_date = now - timedelta(days=1)
                end_date = now
                title = "DMS Daily Driving Behaviour Report"
            elif report_type == "weekly":
                start_date = now - timedelta(days=7)
                end_date = now
                title = "DMS Weekly Driving Behaviour Report"
            elif report_type == "monthly":
                start_date = now - timedelta(days=30)
                end_date = now
                title = "DMS Monthly Driving Behaviour Report"
            elif report_type == "driver":
                title = f"DMS Driver Behaviour Report"
            else:
                title = "DMS Custom Period Behaviour Report"

            stmt = select(MonitoringSession)
            if not include_demo:
                stmt = stmt.where(MonitoringSession.monitoring_mode != "demo_simulation")
            if driver_id:
                stmt = stmt.where(MonitoringSession.driver_id == driver_id)
            if start_date:
                stmt = stmt.where(MonitoringSession.start_time >= start_date)
            if end_date:
                stmt = stmt.where(MonitoringSession.start_time <= end_date)
            sessions = list(db.scalars(stmt.order_by(desc(MonitoringSession.start_time))).all())
            s_str = start_date.strftime("%Y-%m-%d") if start_date else "Beginning"
            e_str = end_date.strftime("%Y-%m-%d") if end_date else now.strftime("%Y-%m-%d")
            period = f"{s_str} to {e_str}"

        session_ids = [s.id for s in sessions]
        if session_ids:
            ev_stmt = (
                select(BehaviourEvent)
                .where(BehaviourEvent.session_id.in_(session_ids))
                .order_by(desc(BehaviourEvent.start_time))
            )
            events = list(db.scalars(ev_stmt).all())
        else:
            events = []

        return sessions, events, period, title

    def _build_summary(
        self,
        sessions: List[MonitoringSession],
        events: List[BehaviourEvent],
        driver_name: str,
        period_label: str,
        title: str,
    ) -> Dict[str, Any]:
        total_duration = round(sum(s.duration for s in sessions), 2)
        valid_duration = round(sum(s.valid_monitoring_duration for s in sessions), 2)
        availability = round((valid_duration / total_duration) * 100.0, 1) if total_duration > 0 else None
        risks = [s.average_risk_score for s in sessions if s.average_risk_score is not None]
        max_risks = [s.maximum_risk_score for s in sessions if s.maximum_risk_score is not None]
        event_counts = dict(Counter(e.event_type for e in events))
        severity_counts = dict(Counter(e.severity for e in events))
        return {
            "title": title,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "driver": driver_name,
            "period": period_label,
            "session_count": len(sessions),
            "total_duration_seconds": total_duration,
            "valid_monitoring_duration_seconds": valid_duration,
            "monitoring_availability_pct": availability,
            "average_risk_score": round(sum(risks) / len(risks), 2) if risks else None,
            "maximum_risk_score": round(max(max_risks), 2) if max_risks else None,
            "total_events": len(events),
            "event_counts": event_counts,
            "severity_counts": severity_counts,
            "disclaimer": RISK_DISCLAIMER,
        }

    def _write_json(
        self,
        path: Path,
        summary: Dict[str, Any],
        sessions: List[MonitoringSession],
        events: List[BehaviourEvent],
    ) -> None:
        payload = {
            "summary": summary,
            "sessions": [
                {
                    "id": s.id,
                    "driver_id": s.driver_id,
                    "monitoring_mode": s.monitoring_mode,
                    "start_time": s.start_time.isoformat(),
                    "end_time": s.end_time.isoformat() if s.end_time else None,
                    "duration": s.duration,
                    "valid_monitoring_duration": s.valid_monitoring_duration,
                    "average_risk_score": s.average_risk_score,
                    "maximum_risk_score": s.maximum_risk_score,
                    "total_events": s.total_events,
                    "session_status": s.session_status,
                }
                for s in sessions
            ],
            "events": [
                {
                    "id": e.id,
                    "session_id": e.session_id,
                    "driver_id": e.driver_id,
                    "event_type": e.event_type,
                    "start_time": e.start_time.isoformat(),
                    "end_time": e.end_time.isoformat() if e.end_time else None,
                    "duration": e.duration,
                    "severity": e.severity,
                    "confidence": e.confidence,
                    "risk_contribution": e.risk_contribution,
                    "status": e.status,
                }
                for e in events
            ],
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _write_csv(self, path: Path, events: List[BehaviourEvent]) -> None:
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                [
                    "Event ID",
                    "Session ID",
                    "Driver ID",
                    "Event Type",
                    "Start Time (UTC)",
                    "End Time (UTC)",
                    "Duration (s)",
                    "Severity",
                    "Confidence",
                    "Risk Contribution",
                    "Status",
                ]
            )
            for ev in events:
                writer.writerow(
                    [
                        ev.id,
                        ev.session_id,
                        ev.driver_id or "",
                        ev.event_type,
                        ev.start_time.isoformat(),
                        ev.end_time.isoformat() if ev.end_time else "",
                        round(ev.duration, 2),
                        ev.severity,
                        round(ev.confidence, 3) if ev.confidence is not None else "",
                        round(ev.risk_contribution, 2),
                        ev.status,
                    ]
                )

    def _write_pdf(
        self,
        path: Path,
        summary: Dict[str, Any],
        events: List[BehaviourEvent],
    ) -> None:
        doc = SimpleDocTemplate(
            str(path),
            pagesize=A4,
            rightMargin=1.5 * cm,
            leftMargin=1.5 * cm,
            topMargin=1.5 * cm,
            bottomMargin=1.5 * cm,
        )
        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            "DmsTitle",
            parent=styles["Heading1"],
            fontSize=18,
            textColor=colors.HexColor("#0F172A"),
            spaceAfter=6,
        )
        sub_style = ParagraphStyle(
            "DmsSub",
            parent=styles["Normal"],
            fontSize=9,
            textColor=colors.HexColor("#475569"),
            spaceAfter=12,
        )
        h2_style = ParagraphStyle(
            "DmsH2",
            parent=styles["Heading2"],
            fontSize=12,
            textColor=colors.HexColor("#0F172A"),
            spaceBefore=10,
            spaceAfter=6,
        )

        story: List[Any] = [
            Paragraph(summary["title"], title_style),
            Paragraph(
                f"Driver: <b>{summary['driver']}</b> | Period: <b>{summary['period']}</b> | "
                f"Generated: {summary['generated_at'][:19]}Z",
                sub_style,
            ),
        ]

        avail_str = (
            f"{summary['monitoring_availability_pct']}%"
            if summary["monitoring_availability_pct"] is not None
            else "N/A"
        )
        avg_risk_str = (
            str(summary["average_risk_score"])
            if summary["average_risk_score"] is not None
            else "Unavailable"
        )
        max_risk_str = (
            str(summary["maximum_risk_score"])
            if summary["maximum_risk_score"] is not None
            else "Unavailable"
        )

        summary_data = [
            ["Metric", "Value", "Metric", "Value"],
            ["Sessions", str(summary["session_count"]), "Total Events", str(summary["total_events"])],
            [
                "Monitored Duration",
                f"{summary['total_duration_seconds']:.1f}s",
                "Valid Monitoring",
                f"{summary['valid_monitoring_duration_seconds']:.1f}s ({avail_str})",
            ],
            ["Avg Heuristic Risk", avg_risk_str, "Max Heuristic Risk", max_risk_str],
            [
                "Severity Counts",
                ", ".join(f"{k}: {v}" for k, v in summary["severity_counts"].items()) or "None",
                "Driver",
                summary["driver"],
            ],
        ]
        summary_table = Table(summary_data, colWidths=[3.8 * cm, 4.8 * cm, 3.8 * cm, 5.2 * cm])
        summary_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F8FAFC")),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(summary_table)
        story.append(Spacer(1, 10))

        if summary["event_counts"]:
            story.append(Paragraph("Behaviour Event Distribution", h2_style))
            labels = list(summary["event_counts"].keys())[:8]
            values = [summary["event_counts"][k] for k in labels]
            drawing = Drawing(450, 150)
            chart = VerticalBarChart()
            chart.x = 40
            chart.y = 30
            chart.height = 100
            chart.width = 380
            chart.data = [values]
            chart.categoryAxis.categoryNames = [lbl.replace("_", " ")[:14] for lbl in labels]
            chart.categoryAxis.labels.fontSize = 7
            chart.categoryAxis.labels.angle = 18
            chart.valueAxis.valueMin = 0
            chart.bars[0].fillColor = colors.HexColor("#0284C7")
            drawing.add(chart)
            drawing.add(String(40, 138, "Confirmed Event Counts by Category", fontSize=9))
            story.append(drawing)
            story.append(Spacer(1, 8))

        story.append(Paragraph("Recorded Behaviour Events (Top 40)", h2_style))
        if not events:
            story.append(Paragraph("No behaviour events were recorded in the selected scope.", styles["Normal"]))
        else:
            rows = [["Event ID", "Type", "Start (UTC)", "Dur (s)", "Severity", "Conf.", "Risk"]]
            for ev in events[:40]:
                rows.append(
                    [
                        ev.id[:12],
                        ev.event_type,
                        ev.start_time.strftime("%Y-%m-%d %H:%M:%S"),
                        f"{ev.duration:.1f}",
                        ev.severity.upper(),
                        f"{ev.confidence:.2f}" if ev.confidence is not None else "-",
                        f"{ev.risk_contribution:.1f}",
                    ]
                )
            ev_table = Table(rows, colWidths=[2.6 * cm, 4.2 * cm, 3.6 * cm, 1.5 * cm, 2.0 * cm, 1.6 * cm, 1.6 * cm])
            ev_table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                        ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F5F9")]),
                        ("PADDING", (0, 0), (-1, -1), 4),
                    ]
                )
            )
            story.append(ev_table)

        story.append(Spacer(1, 14))
        disclaimer_style = ParagraphStyle(
            "Disclaimer",
            parent=styles["Normal"],
            fontSize=8,
            textColor=colors.HexColor("#64748B"),
        )
        story.append(
            Paragraph(
                f"<b>Research & Safety Disclaimer:</b> {summary['disclaimer']} "
                "This educational Computer Vision application is not certified to automotive safety standards.",
                disclaimer_style,
            )
        )
        doc.build(story)
