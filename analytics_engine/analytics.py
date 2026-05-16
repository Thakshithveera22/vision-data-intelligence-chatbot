from __future__ import annotations

from collections import Counter
from typing import Any

import pandas as pd


class AnalyticsEngine:
    def object_frequency(self, analysis: dict[str, Any]) -> dict[str, Any]:
        counts = Counter(analysis.get("object_counts", {}))
        total = sum(counts.values())
        rows = []
        for label, count in counts.most_common():
            rows.append({"object": label, "count": int(count), "share_pct": round(count / total * 100, 2) if total else 0})
        return {"total_objects": total, "unique_objects": len(counts), "table": rows}

    def motion_summary(self, analysis: dict[str, Any]) -> dict[str, Any]:
        metrics = analysis.get("metrics", {})
        timeline = metrics.get("timeline", [])
        if not timeline:
            return {
                "motion_score": metrics.get("motion_score", 0),
                "explanation": "Motion estimation is only meaningful for video. For images, the score is reported as zero.",
                "timeline": [],
            }
        busy = sorted(timeline, key=lambda x: x.get("detections", 0), reverse=True)[:5]
        return {
            "motion_score": metrics.get("motion_score", 0),
            "peak_motion_score": metrics.get("peak_motion_score", 0),
            "activity_score": metrics.get("activity_score", 0),
            "busy_segments": busy,
            "explanation": "Motion is estimated from frame-to-frame pixel changes; activity combines motion, detected objects, and detection density.",
        }

    def anomaly_report(self, analysis: dict[str, Any]) -> dict[str, Any]:
        metrics = analysis.get("metrics", {})
        score = float(metrics.get("anomaly_score", 0))
        if score >= 70:
            level = "high"
            explanation = "The scene shows unusually high activity, dense objects, or sudden motion spikes. Review the heatmap and key frame."
        elif score >= 40:
            level = "medium"
            explanation = "There are some unusual signals, but they are not strong enough to be treated as severe without domain context."
        else:
            level = "low"
            explanation = "No strong abnormal pattern was detected by the lightweight statistical rules."
        return {"anomaly_score": score, "risk_level": level, "explanation": explanation}

    def scene_insights(self, analysis: dict[str, Any]) -> dict[str, Any]:
        freq = self.object_frequency(analysis)
        anomaly = self.anomaly_report(analysis)
        motion = self.motion_summary(analysis)
        return {
            "summary": analysis.get("summary", "No summary available."),
            "object_frequency": freq,
            "motion": motion,
            "anomaly": anomaly,
            "visuals": {
                "annotated_path": analysis.get("annotated_path"),
                "heatmap_path": analysis.get("heatmap_path"),
            },
        }

    def dataset_summary(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        if not records:
            return {"summary": "No dataset records are loaded yet.", "object_frequency": [], "num_records": 0}
        total_counts: Counter[str] = Counter()
        for row in records:
            total_counts.update(row.get("object_counts", {}))
        top = total_counts.most_common(20)
        return {
            "num_records": len(records),
            "object_frequency": [{"object": k, "count": int(v)} for k, v in top],
            "summary": f"Dataset contains {len(records):,} indexed media records and {len(total_counts)} detected object categories.",
        }

    def records_to_dataframe(self, records: list[dict[str, Any]]) -> pd.DataFrame:
        return pd.DataFrame(records)
