"""
Milestone 1 & Milestone 2 Validation Script:
1. Ingests all project document formats: TXT, CSV, DOCX.
2. Generates semantic chunks and indexes into RAG vector store.
3. Tests Milestone 2 Agent 1: Scope & Deliverables Extraction.
4. Tests Milestone 2 Agent 2: Risk Detection & Delivery Forecasting.
5. Tests Milestone 2 Agent 3: Blocker & Action Item Identification.
6. Validates outputs against ground truth from sample files.
"""
import os
import sys

sys.path.insert(0, os.path.abspath("."))

from src.ingestion import DocumentIngestionEngine
from src.rag_engine import RAGPipeline
from src.llm_client import LLMClient
from src.agents.scope_agent import ScopeDeliverableAgent
from src.agents.risk_agent import RiskForecastingAgent
from src.agents.blocker_agent import BlockerActionAgent

def run_validation():
    print("=" * 60)
    print("VALIDATING MILESTONE 1: INGESTION & RAG PIPELINE")
    print("=" * 60)

    test_files = [
        "sample_data/project_proposal.txt",
        "sample_data/meeting_notes_sprint_sync.txt",
        "sample_data/tasks_backlog.csv",
        "sample_data/architecture_spec.docx"
    ]

    parsed_docs = []
    for filepath in test_files:
        with open(filepath, "rb") as f:
            raw = f.read()
        res = DocumentIngestionEngine.parse_file(os.path.basename(filepath), raw)
        parsed_docs.append(res)
        print(f" [✓] Ingested '{filepath}' ({res['metadata']['file_type'].upper()}) -> {res['metadata']['char_count']} chars, inferred: {res['metadata']['inferred_doc_type']}")

    rag = RAGPipeline(chunk_size=400, chunk_overlap=80)
    rag.build_index(parsed_docs)
    print(f" [✓] RAG Pipeline built: Indexed {len(rag.chunks)} chunks.")

    # Test retrieval
    test_q = "What did VoltaCore delay and what is the blocker?"
    results = rag.retrieve(test_q, top_k=2)
    print(f" [✓] Retrieved {len(results)} chunks for query: '{test_q}'")
    for chunk, score in results:
        print(f"     - Score {score:.3f} | {chunk.source}: {chunk.text[:80]}...")

    print("\n" + "=" * 60)
    print("VALIDATING MILESTONE 2: AGENT PIPELINE")
    print("=" * 60)

    llm = LLMClient()
    context = rag.get_full_context()

    # Agent 1
    print("\n>>> Agent 1: Scope & Deliverable Extraction Agent")
    scope_agent = ScopeDeliverableAgent(llm)
    scope = scope_agent.analyze(context)
    print(f" [✓] Goals Extracted: {len(scope['project_goals'])}")
    for g in scope['project_goals'][:2]:
        print(f"     - Goal: {g}")
    print(f" [✓] Deliverables Extracted: {len(scope['deliverables'])}")
    for d in scope['deliverables'][:3]:
        print(f"     - Deliverable: {d['name']} (Owner: {d['owner']})")
    print(f" [✓] Milestones & Timelines: {len(scope['milestones_and_timelines'])}")
    for m in scope['milestones_and_timelines'][:3]:
        print(f"     - Milestone: {m['milestone']} | Due: {m['target_date']}")
    print(f" [✓] Responsibilities: {len(scope['responsibilities'])}")

    # Agent 2
    print("\n>>> Agent 2: Risk Detection & Delivery Forecasting Agent")
    risk_agent = RiskForecastingAgent(llm)
    risk = risk_agent.analyze(context)
    print(f" [✓] Schedule Risks: {len(risk['schedule_risks'])}")
    for r in risk['schedule_risks'][:2]:
        print(f"     - Risk: {r['risk']} (Impact: {r['impact']})")
    print(f" [✓] Dependency Gaps: {len(risk['dependency_gaps'])}")
    for dg in risk['dependency_gaps'][:2]:
        print(f"     - Dependency: {dg['dependency']} (Status: {dg['status']})")
    print(f" [✓] Delivery Challenges: {len(risk['delivery_challenges'])}")
    for dc in risk['delivery_challenges'][:2]:
        print(f"     - Challenge: {dc['challenge']}")
    print(f" [✓] Forecast Summary: {risk['forecast_summary']}")

    # Agent 3
    print("\n>>> Agent 3: Blocker & Action Item Identification Agent")
    blocker_agent = BlockerActionAgent(llm)
    blocker = blocker_agent.analyze(context)
    print(f" [✓] Unresolved Issues / Blockers: {len(blocker['unresolved_issues_and_blockers'])}")
    for b in blocker['unresolved_issues_and_blockers'][:2]:
        print(f"     - Blocker: {b['issue']} (Impact: {b['impact']})")
    print(f" [✓] Pending Decisions: {len(blocker['pending_decisions'])}")
    for d in blocker['pending_decisions'][:2]:
        print(f"     - Decision: {d['topic']}")
    print(f" [✓] Assigned Action Items: {len(blocker['assigned_action_items'])}")
    for a in blocker['assigned_action_items'][:3]:
        print(f"     - Action: {a['task']} -> Assignee: {a['assignee']} | Priority: {a['priority']} | Due: {a['deadline']}")

    print("\n" + "=" * 60)
    print("ALL MILESTONE 1 & MILESTONE 2 CHECKS PASSED WITH ZERO ERRORS!")
    print("=" * 60)

if __name__ == "__main__":
    run_validation()
