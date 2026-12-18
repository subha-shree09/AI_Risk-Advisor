import re
import json
from typing import Dict, Any, List, Optional
from ..llm_client import LLMClient

class BlockerActionAgent:
    """
    Milestone 2 - Task 3: Blocker and Action Item Identification Agent.
    Identifies:
    1. Unresolved Issues & Active Blockers
    2. Pending Decisions
    3. Assigned Action Items (with Task, Assignee, Priority, Deadline)
    """
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def analyze(self, project_context: str) -> Dict[str, Any]:
        if not project_context or not project_context.strip():
            return {
                "unresolved_issues_and_blockers": [],
                "pending_decisions": [],
                "assigned_action_items": []
            }

        # 1. LLM Generation if available
        system_prompt = (
            "You are a Project Blocker & Action Item Identification Agent. "
            "Extract unresolved issues, blockers, pending decisions, and assigned action items. "
            "Return valid JSON:\n"
            "{\n"
            '  "unresolved_issues_and_blockers": [{"issue": "string", "impact": "High|Medium|Low", "source_evidence": "string"}],\n'
            '  "pending_decisions": [{"topic": "string", "status": "string", "source_evidence": "string"}],\n'
            '  "assigned_action_items": [{"task": "string", "assignee": "string", "priority": "P0|P1|P2", "deadline": "string"}]\n'
            "}"
        )
        raw = self.llm.generate(f"Project Documents:\n{project_context}", system_instruction=system_prompt)
        parsed = self._extract_json(raw)
        if parsed and (parsed.get("unresolved_issues_and_blockers") or parsed.get("assigned_action_items")):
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
        blockers = []
        decisions = []
        action_items = []

        lines = [l.strip() for l in text.splitlines() if l.strip()]

        for line in lines:
            clean = self._clean_line(line)
            lower = clean.lower()

            if not clean or len(clean) < 12 or clean.startswith("===") or re.search(r'\.{4,}', clean) or re.match(r'(?i)^(fig\.?|figure|table)\s+\d+', clean):
                continue

            # 1. Blockers & Unresolved Issues
            is_blocker = any(k in lower for k in [
                "blocker:", "blocked", "blocks milestone", "blocks hardware",
                "unresolved", "limitation", "bottleneck", "critical issue",
                "impediment", "unable to", "cannot proceed", "pending signoff", "pending compliance"
            ])
            if is_blocker and not lower.startswith("action:"):
                issue_text = re.sub(r'(?i)^blocker:\s*', '', clean).strip()
                if not any(issue_text[:35].lower() in b["issue"].lower() for b in blockers):
                    blockers.append({
                        "issue": issue_text[:150],
                        "impact": "High" if any(w in lower for w in ["block", "critical", "urgent", "unable"]) else "Medium",
                        "source_evidence": clean
                    })

            # 2. Pending Decisions & Open Questions
            is_decision = any(k in lower for k in [
                "open question", "pending decision", "decision", "to be decided",
                "tbd", "under review", "scope creep", "requested", "pending approval",
                "pending compliance", "awaiting"
            ])
            if is_decision and not lower.startswith("action:"):
                if not any(clean[:35].lower() in d["topic"].lower() for d in decisions):
                    decisions.append({
                        "topic": clean[:150],
                        "status": "Pending Review",
                        "source_evidence": clean
                    })

            # 3. Action Items & Next Steps
            is_heading = line.startswith("#") or lower in ["action items", "action items:", "next steps", "future work"]
            is_action = (
                lower.startswith("action:")
                or "assigned to " in lower
                or any(k in lower for k in ["todo:", "next step:", "action item:", "future scope", "need to be", "must be implemented"])
            )
            if not is_heading and is_action:
                action_text = re.sub(r'(?i)^action:\s*', '', clean).strip()

                # Extract assignee
                assignee_match = re.search(r'assigned to\s+([A-Za-z]+)', clean, re.IGNORECASE)
                if not assignee_match:
                    assignee_match = re.search(r'^([A-Za-z]+)\s+to\s+', action_text, re.IGNORECASE)
                assignee = assignee_match.group(1) if assignee_match else "Team Member"

                # Extract priority
                prio_match = re.search(r'\b(P0|P1|P2|High|Medium|Urgent)\b', clean, re.IGNORECASE)
                priority = prio_match.group(1).upper() if prio_match else "P1"

                # Extract deadline (e.g., by Friday, by Dec 15, due date)
                deadline_match = re.search(r'(?:by|due|deadline)\s+([A-Za-z0-9\-\_]+)', clean, re.IGNORECASE)
                deadline = deadline_match.group(1) if deadline_match else "Sprint Deadline"

                # Strip out trailing boilerplate from the task description
                core_task = re.split(r'\.\s*Assigned to', action_text, flags=re.IGNORECASE)[0].strip()

                if not any(core_task[:30].lower() in a["task"].lower() for a in action_items):
                    action_items.append({
                        "task": core_task,
                        "assignee": assignee,
                        "priority": priority,
                        "deadline": deadline
                    })

        # Also pull any Blocked tasks from CSV into blockers
        for line in lines:
            if line.startswith("Row ") and "status: blocked" in line.lower():
                parts = line.split(" | ")
                row_dict = {}
                for p in parts:
                    if ":" in p:
                        k, v = p.split(":", 1)
                        row_dict[k.strip().lower()] = v.strip()
                t_id = row_dict.get("task_id", "")
                title = row_dict.get("title", "")
                assignee = row_dict.get("assignee", "")
                
                blockers.append({
                    "issue": f"{t_id}: '{title}' assigned to {assignee} is marked as BLOCKED",
                    "impact": "High",
                    "source_evidence": line
                })

        return {
            "unresolved_issues_and_blockers": blockers[:6],
            "pending_decisions": decisions[:4],
            "assigned_action_items": action_items[:8]
        }
