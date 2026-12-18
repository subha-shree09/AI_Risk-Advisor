import re
import json
from typing import Dict, Any, List, Optional
from ..llm_client import LLMClient

class DocumentationAgent:
    """
    Documentation Generation Agent:
    Produces:
    1. Agile User Stories (with Acceptance Criteria)
    2. Formal Risk Register
    3. Structured Action Item List
    4. Exportable Markdown Documentation Package
    Grounded strictly in ingested project content and agent outputs.
    """
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def generate(
        self,
        project_context: str,
        scope_data: Dict[str, Any],
        risk_data: Dict[str, Any],
        blocker_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        if not project_context or not project_context.strip():
            return {
                "user_stories": [],
                "risk_register": [],
                "action_items_list": [],
                "markdown_export": ""
            }

        # 1. Attempt LLM generation if API key is configured
        system_prompt = (
            "You are a Technical Documentation & Agile Business Analyst Agent. "
            "Generate User Stories, a Risk Register, and a Structured Action Item list "
            "grounded strictly in the provided project artifacts and extracted intelligence. "
            "Return valid JSON:\n"
            "{\n"
            '  "user_stories": [{"story_id": "US-01", "title": "string", "role": "string", "action": "string", "benefit": "string", "acceptance_criteria": ["string"]}],\n'
            '  "risk_register": [{"risk_id": "RR-01", "risk_event": "string", "category": "Schedule|Dependency|Delivery", "impact": "High|Medium|Low", "mitigation": "string"}],\n'
            '  "action_items_list": [{"id": "ACT-01", "task": "string", "assignee": "string", "priority": "string", "deadline": "string"}]\n'
            "}"
        )
        user_prompt = (
            f"Deliverables: {json.dumps(scope_data.get('deliverables', []))}\n"
            f"Risks: {json.dumps(risk_data)}\n"
            f"Blockers & Actions: {json.dumps(blocker_data)}\n"
            f"Context excerpt:\n{project_context[:4000]}"
        )
        raw = self.llm.generate(user_prompt, system_instruction=system_prompt)
        parsed = self._extract_json(raw)
        if parsed and parsed.get("user_stories"):
            parsed["markdown_export"] = self._build_markdown(
                parsed.get("user_stories", []),
                parsed.get("risk_register", []),
                parsed.get("action_items_list", [])
            )
            return parsed

        # 2. Grounded deterministic generation from extracted scope, risks, and blockers
        return self._generate_grounded(scope_data, risk_data, blocker_data)

    def _extract_json(self, text: str) -> Optional[Dict[str, Any]]:
        try:
            match = re.search(r'\{.*\}', text, re.DOTALL)
            if match:
                return json.loads(match.group(0))
        except Exception:
            pass
        return None

    def _generate_grounded(
        self,
        scope_data: Dict[str, Any],
        risk_data: Dict[str, Any],
        blocker_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        # 1. User Stories from Deliverables
        user_stories = []
        deliverables = scope_data.get("deliverables", [])
        for idx, d in enumerate(deliverables[:6], start=1):
            name = d.get("name", f"Deliverable {idx}")
            desc = d.get("description", name)
            owner = d.get("owner", "Project Team")
            user_stories.append({
                "story_id": f"US-{idx:02d}",
                "title": name,
                "role": owner if owner != "Project Team" else "Team Member",
                "action": f"implement and verify {name}",
                "benefit": f"fulfill project requirement: {desc[:100]}",
                "acceptance_criteria": [
                    f"{name} is implemented according to project specifications.",
                    "Integration tests pass with zero critical defects.",
                    "Documentation and status are updated in the project tracker."
                ]
            })

        # 2. Risk Register from Risk Agent
        risk_register = []
        rr_idx = 1
        for r in risk_data.get("schedule_risks", []):
            risk_register.append({
                "risk_id": f"RR-{rr_idx:02d}",
                "risk_event": r.get("risk", ""),
                "category": "Schedule",
                "impact": r.get("impact", "Medium"),
                "mitigation": "Re-baseline sprint schedule and prioritize critical path tasks."
            })
            rr_idx += 1

        for dep in risk_data.get("dependency_gaps", []):
            risk_register.append({
                "risk_id": f"RR-{rr_idx:02d}",
                "risk_event": dep.get("dependency", ""),
                "category": "Dependency",
                "impact": "High" if "Delayed" in dep.get("status", "") else "Medium",
                "mitigation": "Create interface mocks/stubs and escalate vendor SLA."
            })
            rr_idx += 1

        for ch in risk_data.get("delivery_challenges", []):
            risk_register.append({
                "risk_id": f"RR-{rr_idx:02d}",
                "risk_event": ch.get("challenge", ""),
                "category": "Delivery",
                "impact": ch.get("severity", "Medium"),
                "mitigation": "Triage in sprint standup and assign dedicated resolution owner."
            })
            rr_idx += 1

        # 3. Structured Action Items from Blocker Agent
        action_items_list = []
        for idx, a in enumerate(blocker_data.get("assigned_action_items", []), start=1):
            action_items_list.append({
                "id": f"ACT-{idx:02d}",
                "task": a.get("task", ""),
                "assignee": a.get("assignee", "Team Member"),
                "priority": a.get("priority", "P1"),
                "deadline": a.get("deadline", "Current Sprint")
            })

        markdown_export = self._build_markdown(user_stories, risk_register, action_items_list)

        return {
            "user_stories": user_stories,
            "risk_register": risk_register,
            "action_items_list": action_items_list,
            "markdown_export": markdown_export
        }

    @staticmethod
    def _build_markdown(
        user_stories: List[Dict[str, Any]],
        risk_register: List[Dict[str, Any]],
        action_items_list: List[Dict[str, Any]]
    ) -> str:
        lines = [
            "# Generated Project Documentation Package",
            "Generated by **AI Project Intelligence & Risk Advisor**\n",
            "## 1. User Stories & Acceptance Criteria\n"
        ]
        if user_stories:
            for us in user_stories:
                lines.append(f"### [{us['story_id']}] {us['title']}")
                lines.append(f"**As a** {us['role']}, **I want to** {us['action']}, **so that** {us['benefit']}.\n")
                lines.append("**Acceptance Criteria:**")
                for ac in us.get("acceptance_criteria", []):
                    lines.append(f"- [ ] {ac}")
                lines.append("")
        else:
            lines.append("_No deliverables found to generate user stories._\n")

        lines.append("## 2. Formal Risk Register\n")
        if risk_register:
            lines.append("| ID | Category | Risk Event | Impact | Mitigation |")
            lines.append("|---|---|---|---|---|")
            for rr in risk_register:
                event = rr['risk_event'].replace("|", "-")
                lines.append(f"| {rr['risk_id']} | {rr['category']} | {event} | {rr['impact']} | {rr['mitigation']} |")
            lines.append("")
        else:
            lines.append("_No risks identified._\n")

        lines.append("## 3. Structured Action Items\n")
        if action_items_list:
            lines.append("| ID | Task | Assignee | Priority | Deadline |")
            lines.append("|---|---|---|---|---|")
            for act in action_items_list:
                task = act['task'].replace("|", "-")
                lines.append(f"| {act['id']} | {task} | {act['assignee']} | {act['priority']} | {act['deadline']} |")
            lines.append("")
        else:
            lines.append("_No action items identified._\n")

        return "\n".join(lines)
