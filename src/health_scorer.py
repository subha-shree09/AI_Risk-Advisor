from typing import Dict, Any, List

class ProjectHealthScorer:
    """
    Project Health Scoring Module:
    Generates an overall project health score (0-100) with dimension-wise breakdown:
    1. Scope Clarity (goals, deliverables, milestones, responsibilities)
    2. Timeline Risk (schedule risks & dependency gaps)
    3. Blocker Count & Velocity (unresolved blockers & assigned action items)
    """

    @classmethod
    def calculate_health(
        cls,
        scope_data: Dict[str, Any],
        risk_data: Dict[str, Any],
        blocker_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        # 1. Scope Clarity Score (0-100)
        goals = scope_data.get("project_goals", [])
        deliverables = scope_data.get("deliverables", [])
        milestones = scope_data.get("milestones_and_timelines", [])
        responsibilities = scope_data.get("responsibilities", [])

        scope_score = 40
        if len(goals) >= 1:
            scope_score += 15
        if len(deliverables) >= 2:
            scope_score += 20
        if len(milestones) >= 1:
            scope_score += 15
        if len(responsibilities) >= 1:
            scope_score += 10
        scope_score = min(100, scope_score)

        # 2. Timeline & Risk Health Score (0-100, higher is healthier)
        schedule_risks = risk_data.get("schedule_risks", [])
        dependency_gaps = risk_data.get("dependency_gaps", [])
        delivery_challenges = risk_data.get("delivery_challenges", [])

        timeline_score = 100
        timeline_score -= len(schedule_risks) * 12
        timeline_score -= len(dependency_gaps) * 8
        timeline_score -= len(delivery_challenges) * 6
        timeline_score = max(15, min(100, timeline_score))

        # 3. Blocker & Actionability Score (0-100, higher is healthier)
        blockers = blocker_data.get("unresolved_issues_and_blockers", [])
        pending_decisions = blocker_data.get("pending_decisions", [])
        actions = blocker_data.get("assigned_action_items", [])

        blocker_score = 95
        blocker_score -= len(blockers) * 14
        blocker_score -= len(pending_decisions) * 6
        if len(actions) > 0:
            blocker_score += 5  # Bonus for having tracked action items
        blocker_score = max(15, min(100, blocker_score))

        # Weighted Overall Health Score
        overall_score = round(
            (scope_score * 0.30) +
            (timeline_score * 0.40) +
            (blocker_score * 0.30)
        )

        if overall_score >= 80:
            status = "HEALTHY"
            color = "#10B981"
            summary = "Project is on track with clear scope, manageable timeline risks, and low blocker exposure."
        elif overall_score >= 60:
            status = "NEEDS ATTENTION"
            color = "#F59E0B"
            summary = "Project has moderate timeline risks or unresolved blockers that require proactive attention."
        else:
            status = "AT RISK"
            color = "#EF4444"
            summary = "High risk exposure and active blockers threaten delivery timelines. Immediate triage recommended."

        recommendations = cls._build_recommendations(
            scope_score, timeline_score, blocker_score, blockers, schedule_risks
        )

        return {
            "overall_score": overall_score,
            "status": status,
            "color": color,
            "summary": summary,
            "dimensions": {
                "scope_clarity": scope_score,
                "timeline_risk_health": timeline_score,
                "blocker_health": blocker_score
            },
            "counts": {
                "deliverables": len(deliverables),
                "schedule_risks": len(schedule_risks),
                "dependency_gaps": len(dependency_gaps),
                "active_blockers": len(blockers),
                "action_items": len(actions)
            },
            "recommendations": recommendations
        }

    @staticmethod
    def _build_recommendations(
        scope_score: int,
        timeline_score: int,
        blocker_score: int,
        blockers: List[Any],
        schedule_risks: List[Any]
    ) -> List[str]:
        recs = []
        if blockers:
            recs.append(f"Resolve {len(blockers)} active blocker(s) immediately to unblock downstream tasks.")
        if schedule_risks:
            recs.append(f"Mitigate {len(schedule_risks)} schedule risk(s) and review critical path deadlines.")
        if scope_score < 75:
            recs.append("Clarify missing deliverables, milestones, or team responsibilities in project documentation.")
        if timeline_score < 60:
            recs.append("Re-baseline sprint timeline or decouple external vendor dependencies.")
        if not recs:
            recs.append("Maintain current execution pace and review risk indicators weekly.")
        return recs
