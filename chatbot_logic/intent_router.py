from __future__ import annotations

import re
from typing import Any

from analytics_engine import AnalyticsEngine
from chatbot_logic.llm import GeminiAnswerer


class ChatbotRouter:
    """Lightweight conversational intelligence layer.

    This is deliberately not a fixed-button system. It performs intent scoring over
    open natural-language text and routes to analytics functions. You can later swap
    this module for an LLM without changing the backend/frontend contract.
    """

    def __init__(self, llm: GeminiAnswerer | None = None):
        self.llm = llm or GeminiAnswerer()
        self.analytics = AnalyticsEngine()
        self.intent_keywords = {
            "count": ["how many", "count", "number", "objects", "frequent", "frequency", "most common", "which objects"],
            "motion": ["motion", "movement", "moving", "activity", "speed", "flow", "happening over time"],
            "anomaly": ["anomaly", "abnormal", "unusual", "suspicious", "strange", "odd", "outlier", "risk"],
            "heatmap": ["heatmap", "regions", "where", "area", "zone", "visual explanation", "show unusual activity regions"],
            "summary": ["summary", "summarize", "what is happening", "insights", "describe", "explain", "understand", "patterns"],
            "dataset": ["dataset", "datasets", "distribution", "patterns in this dataset", "records"],
        }

    def route(
        self, question: str, analysis: dict[str, Any] | None = None, dataset_records: list[dict[str, Any]] | None = None
    ) -> dict[str, Any]:
        result = self._route_rules(question, analysis, dataset_records)
        result["source"] = "rules"
        if result["data"]:
            generated = self.llm.answer(question, result["data"])
            if generated:
                result.update(answer=generated, source="gemini")
        return result

    def _route_rules(
        self, question: str, analysis: dict[str, Any] | None, dataset_records: list[dict[str, Any]] | None
    ) -> dict[str, Any]:
        question = (question or "").strip()
        q = question.lower()
        intent = self._classify(q)

        if intent == "dataset":
            return self._format_dataset_answer(question, dataset_records or [])

        if not analysis:
            return {
                "intent": intent,
                "answer": "Upload or select an image/video first. I need an analyzed file before I can answer visual questions.",
                "visuals": {},
                "data": {},
            }

        if intent == "count":
            data = self.analytics.object_frequency(analysis)
            rows = data.get("table", [])[:8]
            if rows:
                line = ", ".join([f"{r['object']}: {r['count']}" for r in rows])
                answer = f"I found {data['total_objects']} total detections across {data['unique_objects']} object types. Most frequent: {line}."
            else:
                answer = "I did not find confident object detections in this media."
        elif intent == "motion":
            data = self.analytics.motion_summary(analysis)
            answer = (
                f"Motion score is {data.get('motion_score', 0)} and activity score is {data.get('activity_score', 0)}. "
                f"{data.get('explanation', '')}"
            )
            if data.get("busy_segments"):
                segs = ", ".join([f"{s['time_sec']}s" for s in data["busy_segments"][:5]])
                answer += f" The busiest sampled moments are around: {segs}."
        elif intent == "anomaly":
            data = self.analytics.anomaly_report(analysis)
            answer = f"Anomaly risk is {data['risk_level']} with score {data['anomaly_score']}/100. {data['explanation']}"
        elif intent == "heatmap":
            data = self.analytics.scene_insights(analysis)
            answer = "I generated a visual explanation. The annotated image/keyframe shows detections; the heatmap highlights regions with dense objects or repeated activity."
        else:
            data = self.analytics.scene_insights(analysis)
            answer = self._make_summary(data)

        visuals = {
            "annotated_path": analysis.get("annotated_path"),
            "heatmap_path": analysis.get("heatmap_path"),
        }
        return {"intent": intent, "answer": answer, "visuals": visuals, "data": data}

    def _classify(self, q: str) -> str:
        scores = {intent: 0 for intent in self.intent_keywords}
        for intent, phrases in self.intent_keywords.items():
            for phrase in phrases:
                if re.search(rf"\b{re.escape(phrase)}\b", q):
                    scores[intent] += 2 if " " in phrase else 1
        # Some flexible regex signals.
        if re.search(r"\b(is|are|any).*(abnormal|unusual|suspicious|strange)\b", q):
            scores["anomaly"] += 4
        if re.search(r"\b(show|where|regions?|areas?|zones?)\b", q):
            scores["heatmap"] += 2
        if re.search(r"\b(happening|going on|insight|describe)\b", q):
            scores["summary"] += 3
        if re.search(r"\bdatasets?\b", q):
            scores["dataset"] += 3
        best = max(scores, key=scores.get)
        return best if scores[best] > 0 else "summary"

    def _make_summary(self, data: dict[str, Any]) -> str:
        freq = data.get("object_frequency", {})
        rows = freq.get("table", [])[:5]
        obj_text = ", ".join([f"{r['object']} ({r['count']})" for r in rows]) if rows else "no confident objects"
        motion = data.get("motion", {})
        anomaly = data.get("anomaly", {})
        return (
            f"{data.get('summary', '')} Dominant objects are {obj_text}. "
            f"Activity score is {motion.get('activity_score', 0)}, motion score is {motion.get('motion_score', 0)}, "
            f"and anomaly risk is {anomaly.get('risk_level', 'unknown')} ({anomaly.get('anomaly_score', 0)}/100). "
            "This is a lightweight statistical interpretation, not a safety-critical conclusion."
        )

    def _format_dataset_answer(self, question: str, records: list[dict[str, Any]]) -> dict[str, Any]:
        data = self.analytics.dataset_summary(records)
        if records:
            top = ", ".join([f"{r['object']}: {r['count']}" for r in data.get("object_frequency", [])[:8]])
            answer = f"{data['summary']} Top dataset objects: {top}."
        else:
            answer = "No dataset has been indexed in the database yet. Use the dataset ingestion script or API first."
        return {"intent": "dataset", "answer": answer, "visuals": {}, "data": data}
