import re
import json
from typing import Dict, Any, List, Optional
from ..llm_client import LLMClient

class RiskForecastingAgent:
    """
    Milestone 2 - Task 2: Risk Detection and Delivery Forecasting Agent.
    Identifies:
    1. Schedule Risks (delays, timeline constraints, overdue deliverables, tight deadlines)
    2. Dependency Gaps (external vendors, third-party libraries, APIs, hardware, pending approvals)
    3. Delivery Challenges (technical debt, safety constraints, blockers, scope changes, complexity)
    4. Consolidated Forecast Summary
    """
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def analyze(self, project_context: str) -> Dict[str, Any]:
        if not project_context or not project_context.strip():
            return {
                "schedule_risks": [],
                "dependency_gaps": [],
                "delivery_challenges": [],
                "forecast_summary": "No project documents provided for risk analysis."
            }

        # 1. LLM Generation if configured
        system_prompt = (
            "You are a Project Risk Detection and Delivery Forecasting Agent. "
            "Analyze project artifacts and identify schedule risks, dependency gaps, "
            "and delivery challenges strictly grounded in facts. Return valid JSON:\n"
            "{\n"
            '  "schedule_risks": [{"risk": "string", "impact": "High|Medium|Low", "evidence": "string"}],\n'
            '  "dependency_gaps": [{"dependency": "string", "status": "string", "evidence": "string"}],\n'
            '  "delivery_challenges": [{"challenge": "string", "severity": "High|Medium|Low", "evidence": "string"}],\n'
            '  "forecast_summary": "string"\n'
            "}"
        )
        raw = self.llm.generate(f"Project Documents:\n{project_context}", system_instruction=system_prompt)
        parsed = self._extract_json(raw)
        if parsed and (parsed.get("schedule_risks") or parsed.get("dependency_gaps") or parsed.get("delivery_challenges")):
            return parsed

        return self._extract_from_text(project_context)

    def _extract_json(self, text: str) -> Optional[Dict[str, Any]]:
        try:
            match = re.search(r'\{.*\}', text, re.DOTALL)
            if match:
                return json.loads(match.group(0))
        except Exception:
            pass
        return None

    def _clean_line(self, line: str) -> str:
        l = re.sub(r'^=== SOURCE:.*?===\s*', '', line)
        l = re.sub(r'^[#*\-\d\.\s]+', '', l)
        return l.strip()

    def _extract_from_text(self, text: str) -> Dict[str, Any]:
        schedule_risks = []
        dependency_gaps = []
        delivery_challenges = []

        lines = [l.strip() for l in text.splitlines() if l.strip()]

        for i, line in enumerate(lines):
            clean = self._clean_line(line)
            lower = clean.lower()

            if not clean or len(clean) < 10 or clean.startswith("===") or lower.startswith("row ") or re.search(r'\.{4,}', clean) or re.match(r'(?i)^(fig\.?|figure|table)\s+\d+', clean):
                continue

            # Don't capture plain section headings as risks
            if clean.endswith(":") and len(clean) < 35:
                continue

            # 1. Schedule Risks
            # Delays, late, timeline compression, tight deadlines, slippage, milestone threats
            is_schedule_risk = bool(re.search(
                r'\b(delay|delayed|late|behind schedule|schedule slip|tight deadline|threaten|crunch|overdue|timeline constraint|deadline risk)\b',
                lower
            )) and not lower.startswith("action")

            if is_schedule_risk:
                clean_risk = re.sub(r'^[a-z]+\s+', '', clean) if re.match(r'^[a-z]', clean) else clean
                if len(clean_risk) > 15 and not any(clean_risk[:35].lower() in r["risk"].lower() for r in schedule_risks):
                    schedule_risks.append({
                        "risk": clean_risk[:120],
                        "impact": "High" if any(w in lower for w in ["threaten", "critical", "weeks", "block", "severe"]) else "Medium",
                        "evidence": clean
                    })

            # 2. Dependency Gaps
            # External APIs, vendors, third-party libraries, hardware, waiting for, pending signoff/approval
            is_dep_gap = any(k in lower for k in [
                "dependency", "depend on", "dependent", "vendor", "third party", "third-party",
                "external", "api integration", "waiting for", "pending signoff", "pending approval", "supplier"
            ]) and not lower.startswith("action")

            if is_dep_gap:
                clean_dep = re.sub(r'^[a-z]+\s+', '', clean) if re.match(r'^[a-z]', clean) else clean
                if len(clean_dep) > 15 and not any(clean_dep[:35].lower() in d["dependency"].lower() for d in dependency_gaps):
                    status = "Delayed / Blocking" if any(w in lower for w in ["delay", "threaten", "late", "block", "wait"]) else "External Dependency"
                    dependency_gaps.append({
                        "dependency": clean_dep[:120],
                        "status": status,
                        "evidence": clean
                    })

            # 3. Delivery Challenges
            # Blockers, technical complexity, safety constraints, compliance, scope creep, bottlenecks
            is_delivery_challenge = any(k in lower for k in [
                "blocker", "blocked", "challenge", "bottleneck", "hurdle", "scope creep",
                "compliance", "safety", "standard", "risk:", "technical debt", "fault", "impediment", "constraint"
            ]) and not lower.startswith("action")

            if is_delivery_challenge:
                challenge_text = re.sub(r'(?i)^(blocker|challenge|risk|constraint):\s*', '', clean).strip()
                challenge_text = re.sub(r'^[a-z]+\s+', '', challenge_text) if re.match(r'^[a-z]', challenge_text) else challenge_text
                if len(challenge_text) > 15 and not any(challenge_text[:35].lower() in c["challenge"].lower() for c in delivery_challenges):
                    delivery_challenges.append({
                        "challenge": challenge_text[:120],
                        "severity": "High" if any(w in lower for w in ["block", "critical", "safety", "fatal"]) else "Medium",
                        "evidence": clean
                    })

        # Process Blocked CSV rows
        for line in lines:
            if line.startswith("Row ") and "status: blocked" in line.lower():
                parts = line.split(" | ")
                row_dict = {}
                for p in parts:
                    if ":" in p:
                        k, v = p.split(":", 1)
                        row_dict[k.strip().lower()] = v.strip()
                t_id = row_dict.get("task_id", "TSK")
                title = row_dict.get("title", "Task")
                assignee = row_dict.get("assignee", "Team")
                module = row_dict.get("module", "Module")

                delivery_challenges.append({
                    "challenge": f"Task {t_id}: '{title}' in {module} is Blocked (Assigned to: {assignee})",
                    "severity": "High",
                    "evidence": line
                })

        # Forecast summary synthesis
        summary_points = []
        if schedule_risks:
            summary_points.append(f"Identified {len(schedule_risks)} schedule risk(s) impacting delivery timeline.")
        if dependency_gaps:
            delayed = [d for d in dependency_gaps if "Delayed" in d["status"]]
            if delayed:
                summary_points.append(f"Critical dependency gap: '{delayed[0]['dependency'][:60]}' is delayed or blocking progress.")
            else:
                summary_points.append(f"Tracking {len(dependency_gaps)} external system or vendor dependencies.")
        if delivery_challenges:
            summary_points.append(f"Found {len(delivery_challenges)} delivery challenge(s) and technical constraints requiring proactive mitigation.")

        forecast_summary = " ".join(summary_points) if summary_points else "No critical delivery challenges detected in current artifacts."

        return {
            "schedule_risks": schedule_risks[:6],
            "dependency_gaps": dependency_gaps[:6],
            "delivery_challenges": delivery_challenges[:6],
            "forecast_summary": forecast_summary
        }
