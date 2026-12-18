import re
import json
from typing import Dict, Any, List, Optional
from ..llm_client import LLMClient

class ScopeDeliverableAgent:
    """
    Milestone 2 - Task 1: Scope and Deliverable Extraction Agent.
    Identifies:
    1. Project Goals & Objectives
    2. Key Deliverables & Modules
    3. Milestones & Timelines
    4. Team Responsibilities
    """
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def analyze(self, project_context: str) -> Dict[str, Any]:
        if not project_context or not project_context.strip():
            return {
                "project_goals": [],
                "deliverables": [],
                "milestones_and_timelines": [],
                "responsibilities": []
            }

        # 1. LLM Extraction if available
        system_prompt = (
            "You are a Project Scope & Deliverables Extraction Agent. "
            "Extract project goals, deliverables, milestones, timelines, and responsibilities. "
            "Output valid JSON conforming to:\n"
            "{\n"
            '  "project_goals": ["goal 1"],\n'
            '  "deliverables": [{"name": "string", "description": "string", "owner": "string"}],\n'
            '  "milestones_and_timelines": [{"milestone": "string", "target_date": "string", "details": "string"}],\n'
            '  "responsibilities": [{"person": "string", "role_or_task": "string"}]\n'
            "}"
        )
        raw = self.llm.generate(f"Project Text:\n{project_context}", system_instruction=system_prompt)
        parsed = self._extract_json(raw)
        if parsed and (parsed.get("deliverables") or parsed.get("milestones_and_timelines")):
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
        l = re.sub(r'^[#*\-\d\.\s☒□•]+', '', l)
        return l.strip()

    @staticmethod
    def _is_noise_line(line: str) -> bool:
        """Filters out Table of Contents dot-leaders, page numbers, and Figure/Table captions."""
        if re.search(r'\.{4,}', line):  # Dot leaders like ..........14-15
            return True
        if re.match(r'(?i)^(fig\.?|figure|table)\s+\d+', line):  # Fig 3.2, Figure 3.2, Table 1.1
            return True
        if re.search(r'(?i)^(table of contents|list of figures|list of tables|acknowledgement|references)\b', line):
            return True
        return False

    def _extract_from_text(self, text: str) -> Dict[str, Any]:
        goals = []
        deliverables = []
        milestones = []
        responsibilities = []

        lines = [l.strip() for l in text.splitlines() if l.strip()]

        for i, line in enumerate(lines):
            clean = self._clean_line(line)
            lower = clean.lower()

            if not clean or len(clean) < 6 or clean.startswith("===") or lower.startswith("csv task/data records") or self._is_noise_line(clean):
                continue

            # 1. Project Goal / Objectives
            if any(k in lower for k in ["executive summary", "objective", "project charter"]) and not any(w in lower for w in ["milestone", "action", "blocker"]):
                if i + 1 < len(lines):
                    next_clean = self._clean_line(lines[i+1])
                    if len(next_clean) > 25 and not next_clean.startswith("#") and not next_clean.startswith("Row "):
                        goals.append(next_clean)
                elif len(clean) > 35:
                    goals.append(clean)

            # 2. Milestones & Timelines
            # Must NOT match document meta-summaries (e.g. 'Sections 4 to 6 show...', 'Contents', 'lists every functional requirement')
            is_meta_summary = any(k in lower for k in [
                "sections 4 to", "sections 7 and", "sections 9 to", "section 5 lists", "how the app flows",
                "table of contents", "contents", "indicative", "technology stack", "business model"
            ])
            is_toc_or_header = bool(re.search(r'(?i)(roadmap and milestones|list of milestones|table of contents|indicative|\b\d{1,3}$)', clean)) and not bool(re.search(r'(?i)(sprint|phase|due|target|month|week|q[1-4]|deliverable|deadline|202\d)', clean))

            is_milestone_line = any(k in lower for k in [
                "milestone 1", "milestone 2", "milestone 3", "milestone 4", "milestone 5",
                "m1:", "m2:", "m3:", "m4:",
                "sprint 1", "sprint 2", "sprint 3", "sprint 4",
                "phase 1", "phase 2", "phase 3",
                "bench test", "autonomous trial", "prototype release", "mvp release", "final delivery", "beta release"
            ]) or (("milestone" in lower or "sprint" in lower or "phase" in lower) and any(w in lower for w in ["due", "deadline", "by ", "date:", "target", "month", "week", "q1", "q2", "q3", "q4"]))

            if is_milestone_line and not is_toc_or_header and not is_meta_summary and not lower.startswith("blocker") and not lower.startswith("row "):
                # Extract clean date/timeline (exclude the milestone word itself)
                cal_match = re.search(r'(\d{4}-\d{2}-\d{2}|(?:due|by|date:?)\s*[A-Za-z]+\s+\d{1,2}(?:,\s*\d{4})?|[A-Za-z]+\s+\d{1,2},\s*\d{4}|Q[1-4]\s*\d{4}|Month\s*\d+|Week\s*\d+)', clean, re.IGNORECASE)
                target_date = cal_match.group(1) if cal_match else "Schedule in sprint plan"

                parts = clean.split(":", 1)
                title = parts[0].strip()
                desc = parts[1].strip() if len(parts) > 1 else clean

                if len(title) > 60:
                    title_match = re.search(r'(?i)(milestone\s*[\d\w]+|sprint\s*[\d\w]+|phase\s*[\d\w]+)', title)
                    if title_match:
                        title = title_match.group(1)

                if not any(title.lower() == m["milestone"].lower() for m in milestones):
                    milestones.append({
                        "milestone": title,
                        "target_date": target_date,
                        "details": desc
                    })

            # 3. Deliverables / Modules
            if any(k in lower for k in ["deliverable", "engine:", "pipeline:", "gateway:", "portal:", "module"]) and not any(w in lower for w in ["blocker", "milestone", "row "]):
                parts = clean.split(":", 1)
                name = parts[0].strip()
                desc = parts[1].strip() if len(parts) > 1 else clean

                owner_match = re.search(r'assigned to\s+([A-Za-z]+)', clean, re.IGNORECASE)
                owner = owner_match.group(1) if owner_match else "Project Team"

                if len(name) < 80 and not any(name.lower() in d["name"].lower() for d in deliverables):
                    deliverables.append({
                        "name": name,
                        "description": desc,
                        "owner": owner
                    })

            # 4. Roles / Attendees
            if "attendees:" in lower or "roles:" in lower:
                after_colon = clean.split(":", 1)[1] if ":" in clean else clean
                people = after_colon.split(",")
                for p in people:
                    p = p.strip()
                    if "(" in p and ")" in p:
                        name = p.split("(")[0].strip()
                        role = p.split("(")[1].replace(")", "").strip()
                        responsibilities.append({"person": name, "role_or_task": role})

        # Process CSV Task Records
        for line in lines:
            if line.startswith("Row "):
                parts = line.split(" | ")
                row_dict = {}
                for p in parts:
                    if ":" in p:
                        k, v = p.split(":", 1)
                        row_dict[k.strip().lower()] = v.strip()
                title = row_dict.get("title", "")
                task_id = row_dict.get("task_id", "")
                assignee = row_dict.get("assignee", "Team Member")
                module = row_dict.get("module", "Core")
                due = row_dict.get("due_date", "TBD")

                if title and not any(title.lower() in d["name"].lower() for d in deliverables):
                    deliverables.append({
                        "name": f"{task_id} - {title}".strip(" -"),
                        "description": f"Module: {module}",
                        "owner": assignee
                    })
                if assignee and not any(assignee.lower() == r["person"].lower() for r in responsibilities):
                    responsibilities.append({
                        "person": assignee,
                        "role_or_task": f"Assigned to {module} ({title})"
                    })

        # Final deduplication
        dedup_goals = []
        for g in goals:
            if not any(g[:35].lower() in dg.lower() for dg in dedup_goals):
                dedup_goals.append(g)

        if not dedup_goals:
            dedup_goals = ["Execute core system modules and milestones as defined in project artifacts."]

        return {
            "project_goals": dedup_goals[:3],
            "deliverables": deliverables[:8],
            "milestones_and_timelines": milestones[:6],
            "responsibilities": responsibilities[:8]
        }
