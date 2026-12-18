from typing import Dict, Any, List
from .rag_engine import RAGPipeline
from .llm_client import LLMClient

class ConversationalAssistant:
    """
    Conversational Project Intelligence Assistant:
    RAG-powered Q&A grounded strictly in uploaded project documents.
    Answers queries such as:
    - "Are we on track?"
    - "What are our biggest risks?"
    - "Who is assigned to mock the VoltaCore API?"
    """
    def __init__(self, rag: RAGPipeline, llm: LLMClient):
        self.rag = rag
        self.llm = llm

    def answer_query(self, query: str, agent_results: Dict[str, Any] = None, top_k: int = 4) -> Dict[str, Any]:
        if not self.rag.is_indexed:
            return {
                "answer": "No project documents have been ingested yet. Please upload documents in the Document Ingestion & RAG tab first.",
                "citations": []
            }

        retrieved = self.rag.retrieve(query, top_k=top_k)

        context_parts = []
        citations = []
        for chunk, score in retrieved:
            if score > 0.01:
                context_parts.append(f"[{chunk.source} | Section {chunk.pos}]:\n{chunk.text}")
                citations.append({
                    "source": chunk.source,
                    "doc_type": chunk.doc_type,
                    "section": chunk.pos,
                    "similarity": round(score, 3),
                    "snippet": chunk.text[:200] + ("..." if len(chunk.text) > 200 else "")
                })

        # If similarity scores are all very low, still include top 2 chunks for grounding
        if not context_parts and retrieved:
            for chunk, score in retrieved[:2]:
                context_parts.append(f"[{chunk.source} | Section {chunk.pos}]:\n{chunk.text}")
                citations.append({
                    "source": chunk.source,
                    "doc_type": chunk.doc_type,
                    "section": chunk.pos,
                    "similarity": round(score, 3),
                    "snippet": chunk.text[:200] + ("..." if len(chunk.text) > 200 else "")
                })

        context_str = "\n\n".join(context_parts)

        # Attempt LLM response if API key is configured
        system_prompt = (
            "You are the Conversational Project Intelligence Assistant. "
            "Answer the user's question strictly using the provided project document excerpts. "
            "If the answer is not in the documents, clearly state that. Cite source filenames."
        )
        user_prompt = f"Document Excerpts:\n{context_str}\n\nQuestion: {query}"
        llm_answer = self.llm.generate(user_prompt, system_instruction=system_prompt)

        if llm_answer and llm_answer.strip():
            return {
                "answer": llm_answer,
                "citations": citations
            }

        # Grounded deterministic Q&A synthesis
        answer = self._synthesize_grounded_answer(query, retrieved, agent_results)
        return {
            "answer": answer,
            "citations": citations
        }

    def _synthesize_grounded_answer(
        self,
        query: str,
        retrieved: List[Any],
        agent_results: Dict[str, Any] = None
    ) -> str:
        q_lower = query.lower()

        # 1. Handle status / "Are we on track?" queries using health & risk intelligence
        if any(k in q_lower for k in ["on track", "status", "health", "progress", "how are we doing"]):
            if agent_results and "health" in agent_results:
                h = agent_results["health"]
                counts = h["counts"]
                lines = [
                    f"**Project Status: {h['status']} (Health Score: {h['overall_score']}/100)**",
                    f"{h['summary']}",
                    f"- **Deliverables tracked:** {counts['deliverables']}",
                    f"- **Schedule risks:** {counts['schedule_risks']} | **Dependency gaps:** {counts['dependency_gaps']}",
                    f"- **Active blockers:** {counts['active_blockers']} | **Action items:** {counts['action_items']}"
                ]
                if h.get("recommendations"):
                    lines.append(f"\n**Top Recommendation:** {h['recommendations'][0]}")
                return "\n".join(lines)

        # 2. Handle risk queries
        if any(k in q_lower for k in ["risk", "biggest risk", "delay", "challenge", "danger"]):
            if agent_results and "risk" in agent_results:
                r = agent_results["risk"]
                lines = [f"**Risk & Delivery Forecast Summary:** {r.get('forecast_summary', '')}"]
                for sr in r.get("schedule_risks", [])[:3]:
                    lines.append(f"- **Schedule Risk ({sr['impact']}):** {sr['risk']}")
                for dg in r.get("dependency_gaps", [])[:2]:
                    lines.append(f"- **Dependency ({dg['status']}):** {dg['dependency']}")
                if len(lines) > 1:
                    return "\n".join(lines)

        # 3. Handle blocker / action item queries
        if any(k in q_lower for k in ["blocker", "blocked", "stuck", "action item", "todo"]):
            if agent_results and "blocker" in agent_results:
                b = agent_results["blocker"]
                lines = ["**Active Blockers & Action Items:**"]
                for blk in b.get("unresolved_issues_and_blockers", [])[:3]:
                    lines.append(f"- **Blocker ({blk['impact']}):** {blk['issue']}")
                for act in b.get("assigned_action_items", [])[:3]:
                    lines.append(f"- **Action ({act['priority']}):** {act['task']} *(Assignee: {act['assignee']}, Due: {act['deadline']})*")
                if len(lines) > 1:
                    return "\n".join(lines)

        # 4. General RAG-grounded answer from top retrieved chunks
        if not retrieved or retrieved[0][1] <= 0.01:
            return "The uploaded project documents do not contain specific information matching your query."

        top_chunk, top_score = retrieved[0]
        lines = [
            f"Based on **{top_chunk.source}** (`{top_chunk.doc_type}`, relevance: `{top_score:.3f}`):",
            f"> {top_chunk.text.strip()}"
        ]
        if len(retrieved) > 1 and retrieved[1][1] > 0.05:
            sec_chunk, sec_score = retrieved[1]
            lines.append(f"\n**Additional context from {sec_chunk.source}** (relevance: `{sec_score:.3f}`):")
            lines.append(f"> {sec_chunk.text.strip()}")

        return "\n\n".join(lines)
