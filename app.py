import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import json
import os
from datetime import datetime

from src.ingestion import DocumentIngestionEngine
from src.rag_engine import RAGPipeline
from src.llm_client import LLMClient
from src.agents.scope_agent import ScopeDeliverableAgent
from src.agents.risk_agent import RiskForecastingAgent
from src.agents.blocker_agent import BlockerActionAgent
from src.agents.documentation_agent import DocumentationAgent
from src.health_scorer import ProjectHealthScorer
from src.conversational_assistant import ConversationalAssistant

st.set_page_config(
    page_title="AegisPM | Enterprise Project Intelligence",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Modern Enterprise Web App CSS (Zero-Emoji, SaaS Architecture)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@500;600;700;800&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    h1, h2, h3, h4, .brand-name, .hero-h1 {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    code, pre {
        font-family: 'JetBrains Mono', monospace;
    }

    .block-container {
        padding-top: 1.25rem;
        padding-bottom: 3rem;
        max-width: 1380px;
    }

    /* Top SaaS Navigation Header */
    .top-nav {
        background: linear-gradient(90deg, #0B1120 0%, #111827 100%);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 12px;
        padding: 0.9rem 1.4rem;
        margin-bottom: 1.25rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.75rem;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
    }
    .brand-block {
        display: flex;
        align-items: center;
        gap: 12px;
    }
    .brand-mark {
        width: 34px;
        height: 34px;
        border-radius: 8px;
        background: linear-gradient(135deg, #0EA5E9 0%, #6366F1 100%);
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 800;
        font-size: 0.95rem;
        color: #FFFFFF;
        letter-spacing: -0.03em;
    }
    .brand-name {
        font-size: 1.05rem;
        font-weight: 700;
        color: #F8FAFC;
        letter-spacing: -0.01em;
    }
    .brand-sub {
        font-size: 0.76rem;
        color: #64748B;
        font-weight: 500;
    }
    .nav-pills {
        display: flex;
        align-items: center;
        gap: 8px;
        flex-wrap: wrap;
    }
    .pill {
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        padding: 5px 12px;
        border-radius: 6px;
        border: 1px solid rgba(148, 163, 184, 0.2);
        background: rgba(30, 41, 59, 0.6);
        color: #CBD5E1;
    }
    .pill-active {
        border-color: rgba(16, 185, 129, 0.35);
        background: rgba(16, 185, 129, 0.1);
        color: #34D399;
    }
    .pill-accent {
        border-color: rgba(56, 189, 248, 0.35);
        background: rgba(14, 165, 233, 0.1);
        color: #38BDF8;
    }

    /* Hero Section */
    .hero-section {
        background: radial-gradient(circle at top right, rgba(56, 189, 248, 0.1), transparent 50%),
                    linear-gradient(135deg, #0F172A 0%, #111827 100%);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 14px;
        padding: 1.8rem 2rem;
        margin-bottom: 1.25rem;
    }
    .hero-eyebrow {
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: #38BDF8;
        margin-bottom: 0.4rem;
    }
    .hero-h1 {
        font-size: 1.85rem;
        font-weight: 800;
        color: #F8FAFC;
        margin: 0 0 0.4rem 0;
        letter-spacing: -0.025em;
        line-height: 1.2;
    }
    .hero-p {
        font-size: 0.94rem;
        color: #94A3B8;
        margin: 0;
        max-width: 780px;
        line-height: 1.55;
    }

    /* KPI Cards */
    div[data-testid="stMetric"] {
        background: #0F172A;
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-left: 3px solid #0EA5E9;
        border-radius: 10px;
        padding: 14px 18px;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.15);
    }

    /* Surface Cards (Standardized) */
    .surface-card {
        background: #0F172A;
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 10px;
        padding: 1.05rem 1.25rem;
        margin-bottom: 0.75rem;
        transition: border-color 0.18s ease;
    }
    .surface-card:hover {
        border-color: rgba(56, 189, 248, 0.4);
    }
    .card-high {
        border-left: 3px solid #EF4444;
    }
    .card-medium {
        border-left: 3px solid #F59E0B;
    }
    .card-info {
        border-left: 3px solid #0EA5E9;
    }
    .card-kicker {
        font-size: 0.7rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #38BDF8;
        margin-bottom: 0.25rem;
    }
    .card-title {
        font-size: 0.95rem;
        font-weight: 600;
        color: #F1F5F9;
        margin-bottom: 0.25rem;
    }
    .card-body {
        font-size: 0.84rem;
        color: #94A3B8;
        line-height: 1.5;
    }

    /* Sidebar Navigation Styling */
    section[data-testid="stSidebar"] {
        background-color: #0B1120;
        border-right: 1px solid rgba(148, 163, 184, 0.14);
    }
    section[data-testid="stSidebar"] .stRadio > div {
        gap: 4px;
    }
    section[data-testid="stSidebar"] .stRadio label {
        padding: 8px 12px;
        border-radius: 8px;
        font-size: 0.88rem;
        font-weight: 500;
        transition: background-color 0.15s ease;
    }
    section[data-testid="stSidebar"] .stRadio label:hover {
        background-color: rgba(56, 189, 248, 0.08);
    }

    /* Buttons */
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #0284C7 0%, #4F46E5 100%);
        border: none;
        border-radius: 8px;
        font-weight: 600;
        padding: 0.55rem 1.25rem;
        box-shadow: 0 4px 14px rgba(37, 99, 235, 0.28);
    }
    .stButton > button[kind="secondary"] {
        border-radius: 8px;
        font-weight: 600;
        border: 1px solid rgba(148, 163, 184, 0.25);
    }

    /* Footer */
    .site-footer {
        margin-top: 3rem;
        padding-top: 1rem;
        border-top: 1px solid rgba(148, 163, 184, 0.14);
        display: flex;
        justify-content: space-between;
        font-size: 0.76rem;
        color: #64748B;
    }
</style>
""", unsafe_allow_html=True)

# Session State Initialization
if "rag_pipeline" not in st.session_state:
    st.session_state.rag_pipeline = RAGPipeline()
if "ingested_docs" not in st.session_state:
    st.session_state.ingested_docs = []
if "agent_results" not in st.session_state:
    st.session_state.agent_results = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "gemini_api_key" not in st.session_state:
    st.session_state.gemini_api_key = os.environ.get("GEMINI_API_KEY", "")
if "last_run_time" not in st.session_state:
    st.session_state.last_run_time = None


def run_ingestion_pipeline(parsed_docs, llm_client):
    """Runs RAG indexing and all analytical agents on parsed documents."""
    st.session_state.ingested_docs = parsed_docs
    st.session_state.rag_pipeline.build_index(parsed_docs)

    context = st.session_state.rag_pipeline.get_full_context()
    scope_agent = ScopeDeliverableAgent(llm_client)
    risk_agent = RiskForecastingAgent(llm_client)
    blocker_agent = BlockerActionAgent(llm_client)
    doc_agent = DocumentationAgent(llm_client)

    scope_out = scope_agent.analyze(context)
    risk_out = risk_agent.analyze(context)
    blocker_out = blocker_agent.analyze(context)
    health_out = ProjectHealthScorer.calculate_health(scope_out, risk_out, blocker_out)
    docs_out = doc_agent.generate(context, scope_out, risk_out, blocker_out)

    st.session_state.agent_results = {
        "scope": scope_out,
        "risk": risk_out,
        "blocker": blocker_out,
        "health": health_out,
        "docs": docs_out
    }
    st.session_state.last_run_time = datetime.now().strftime("%H:%M:%S")


# Sidebar Navigation & Controls
PAGES = [
    "Overview & Ingestion",
    "Scope & Deliverables",
    "Risk & Forecasting",
    "Blockers & Actions",
    "Health Scorecard",
    "Documentation",
    "AI Assistant",
    "Vector Search"
]

with st.sidebar:
    st.markdown("### AegisPM")
    st.caption("Enterprise Project Intelligence")
    st.divider()

    active_page = st.radio("Navigation", PAGES, label_visibility="collapsed")
    st.divider()

    st.markdown("#### Engine Configuration")
    api_key_input = st.text_input(
        "Gemini API Key (Optional)",
        value=st.session_state.gemini_api_key,
        type="password",
        help="Provide a Gemini API key for LLM-synthesized insights, or leave blank to use the grounded deterministic engine."
    )
    st.session_state.gemini_api_key = api_key_input
    engine_mode = "Gemini AI + RAG" if api_key_input.strip() else "Deterministic Engine"

    if st.session_state.ingested_docs:
        st.divider()
        st.markdown("#### Indexed Artifacts")
        for doc in st.session_state.ingested_docs:
            st.markdown(f"**{doc['metadata']['filename']}**  \n`{doc['metadata']['inferred_doc_type']}`")
        if st.session_state.last_run_time:
            st.caption(f"Last run: {st.session_state.last_run_time}")
        if st.button("Reset Workspace", use_container_width=True):
            st.session_state.rag_pipeline = RAGPipeline()
            st.session_state.ingested_docs = []
            st.session_state.agent_results = None
            st.session_state.chat_history = []
            st.session_state.last_run_time = None
            st.toast("Workspace cleared.")
            st.rerun()

llm_client = LLMClient(api_key=st.session_state.gemini_api_key.strip() or None)

# Top Navigation Bar
if st.session_state.ingested_docs:
    status_pill = f'<span class="pill pill-active">Active: {len(st.session_state.ingested_docs)} Files / {len(st.session_state.rag_pipeline.chunks)} Chunks</span>'
else:
    status_pill = '<span class="pill">Status: Awaiting Artifacts</span>'

st.markdown(f"""
<div class="top-nav">
    <div class="brand-block">
        <div class="brand-mark">AP</div>
        <div>
            <div class="brand-name">AegisPM</div>
            <div class="brand-sub">AI Project Intelligence & Risk Advisor</div>
        </div>
    </div>
    <div class="nav-pills">
        {status_pill}
        <span class="pill pill-accent">{engine_mode}</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ================= PAGE 1: OVERVIEW & INGESTION =================
if active_page == "Overview & Ingestion":
    if not st.session_state.ingested_docs:
        st.markdown("""
        <div class="hero-section">
            <div class="hero-eyebrow">Enterprise Multi-Agent Platform</div>
            <div class="hero-h1">Turn Scattered Project Artifacts into Executive Clarity</div>
            <div class="hero-p">Ingest proposals, architecture specifications, sprint backlogs, and meeting notes into a unified RAG knowledge base. Automatically extract scope, forecast delivery risks, triage blockers, and generate governance documentation.</div>
        </div>
        """, unsafe_allow_html=True)

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown('<div class="surface-card"><div class="card-kicker">01 / Ingestion</div><div class="card-title">Multi-Format RAG</div><div class="card-body">Parses PDF, DOCX, CSV, TXT, and MD into a searchable vector index.</div></div>', unsafe_allow_html=True)
        with c2:
            st.markdown('<div class="surface-card"><div class="card-kicker">02 / Scope</div><div class="card-title">Deliverables & Milestones</div><div class="card-body">Maps strategic objectives, timelines, and team ownership.</div></div>', unsafe_allow_html=True)
        with c3:
            st.markdown('<div class="surface-card"><div class="card-kicker">03 / Governance</div><div class="card-title">Risk & Blocker Triage</div><div class="card-body">Identifies schedule slips, vendor bottlenecks, and P0/P1 actions.</div></div>', unsafe_allow_html=True)
        with c4:
            st.markdown('<div class="surface-card"><div class="card-kicker">04 / Reporting</div><div class="card-title">Health & Documentation</div><div class="card-body">Computes 0–100 health scores and exports User Stories & Risk Registers.</div></div>', unsafe_allow_html=True)

    st.subheader("Document Ingestion & Knowledge Base")
    col_up, col_sample = st.columns([3, 2])
    with col_up:
        uploaded_files = st.file_uploader(
            "Upload project artifacts (PDF, DOCX, CSV, TXT, MD)",
            type=["pdf", "docx", "csv", "txt", "md"],
            accept_multiple_files=True
        )
    with col_sample:
        st.markdown('<div class="surface-card"><div class="card-kicker">Quick Start</div><div class="card-title">Corporate Sample Project</div><div class="card-body">Load the 4 sample artifacts in <code>sample_data/</code> to explore the full platform immediately.</div></div>', unsafe_allow_html=True)
        load_sample_btn = st.button("Load Sample Project", use_container_width=True)

    process_btn = st.button("Ingest & Run Analysis", type="primary")

    if load_sample_btn:
        sample_files = [
            "sample_data/project_proposal.txt",
            "sample_data/meeting_notes_sprint_sync.txt",
            "sample_data/tasks_backlog.csv",
            "sample_data/architecture_spec.docx"
        ]
        with st.spinner("Indexing sample artifacts and running multi-agent analysis..."):
            parsed_docs = []
            for fp in sample_files:
                if os.path.exists(fp):
                    with open(fp, "rb") as f:
                        parsed_docs.append(DocumentIngestionEngine.parse_file(os.path.basename(fp), f.read()))
            if parsed_docs:
                run_ingestion_pipeline(parsed_docs, llm_client)
                st.toast("Sample project analyzed.")
                st.rerun()

    if process_btn and uploaded_files:
        with st.spinner("Ingesting documents and running multi-agent analysis..."):
            parsed_docs = []
            for up_file in uploaded_files:
                try:
                    parsed_docs.append(DocumentIngestionEngine.parse_file(up_file.name, up_file.read()))
                except Exception as e:
                    st.error(f"Error parsing {up_file.name}: {e}")
            if parsed_docs:
                run_ingestion_pipeline(parsed_docs, llm_client)
                st.toast(f"Ingested {len(parsed_docs)} artifact(s).")
                st.rerun()

    if st.session_state.ingested_docs:
        st.divider()
        st.markdown("#### Ingested Artifacts")
        table_rows = [
            {
                "Filename": d["metadata"]["filename"],
                "Format": d["metadata"]["file_type"].upper(),
                "Document Type": d["metadata"]["inferred_doc_type"],
                "Characters": d["metadata"]["char_count"],
                "Lines": d["metadata"]["line_count"]
            }
            for d in st.session_state.ingested_docs
        ]
        st.dataframe(
            pd.DataFrame(table_rows),
            use_container_width=True,
            hide_index=True,
            column_config={"Characters": st.column_config.NumberColumn(format="%d")}
        )

# ================= PAGE 2: SCOPE & DELIVERABLES =================
elif active_page == "Scope & Deliverables":
    st.subheader("Scope & Deliverable Extraction")
    if not st.session_state.agent_results:
        st.info("Upload documents or load the sample project in Overview & Ingestion to view scope intelligence.")
    else:
        scope = st.session_state.agent_results["scope"]

        st.markdown("#### Strategic Objectives")
        for g in scope.get("project_goals", []):
            st.markdown(f'<div class="surface-card"><div class="card-body">{g}</div></div>', unsafe_allow_html=True)

        st.divider()
        col_s1, col_s2 = st.columns([3, 2])
        with col_s1:
            st.markdown("#### Key Deliverables")
            deliv_list = scope.get("deliverables", [])
            if deliv_list:
                deliv_df = pd.DataFrame(deliv_list)
                owners = ["All"] + sorted(deliv_df["owner"].dropna().unique().tolist()) if "owner" in deliv_df.columns else ["All"]
                selected_owner = st.selectbox("Filter by Owner", owners, key="scope_owner_filter")
                if selected_owner != "All" and "owner" in deliv_df.columns:
                    deliv_df = deliv_df[deliv_df["owner"] == selected_owner]
                st.dataframe(deliv_df, use_container_width=True, hide_index=True)
            else:
                st.write("No deliverables found.")

        with col_s2:
            st.markdown("#### Milestones & Timelines")
            for m in scope.get("milestones_and_timelines", []):
                st.markdown(f"""
                <div class="surface-card">
                    <div class="card-kicker">{m.get('target_date')}</div>
                    <div class="card-title">{m.get('milestone')}</div>
                    <div class="card-body">{m.get('details', '')}</div>
                </div>
                """, unsafe_allow_html=True)

        st.divider()
        st.markdown("#### Team Responsibilities")
        resp_df = pd.DataFrame(scope.get("responsibilities", []))
        if not resp_df.empty:
            st.dataframe(resp_df, use_container_width=True, hide_index=True)
        else:
            st.write("No team responsibilities identified.")

# ================= PAGE 3: RISK & FORECASTING =================
elif active_page == "Risk & Forecasting":
    st.subheader("Risk Detection & Delivery Forecasting")
    st.caption("Proactive identification of schedule slips, dependency bottlenecks, and delivery challenges.")
    if not st.session_state.agent_results:
        st.info("Upload documents or load the sample project in Overview & Ingestion to view risk analysis.")
    else:
        risk = st.session_state.agent_results["risk"]
        sched = risk.get("schedule_risks", [])
        deps = risk.get("dependency_gaps", [])
        chal = risk.get("delivery_challenges", [])

        total_risks = len(sched) + len(deps) + len(chal)
        high_sev = sum(1 for s in sched if str(s.get("impact", "")).lower() == "high") + \
                   sum(1 for c in chal if str(c.get("severity", "")).lower() == "high")

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Total Risks", total_risks)
        k2.metric("High Severity", high_sev)
        k3.metric("Schedule Risks", len(sched))
        k4.metric("Dependency Gaps", len(deps))
        k5.metric("Delivery Challenges", len(chal))
        st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

        st.markdown(f'<div class="surface-card card-info"><div class="card-kicker">Forecast Summary</div><div class="card-body">{risk.get("forecast_summary", "")}</div></div>', unsafe_allow_html=True)

        r_chart_col, r_filter_col = st.columns([2, 1])
        with r_chart_col:
            fig_risk = go.Figure(data=[
                go.Bar(
                    x=["Schedule Risks", "Dependency Gaps", "Delivery Challenges"],
                    y=[len(sched), len(deps), len(chal)],
                    marker_color=["#EF4444", "#F59E0B", "#3B82F6"],
                    text=[len(sched), len(deps), len(chal)],
                    textposition="auto"
                )
            ])
            fig_risk.update_layout(
                title="Risk Distribution",
                height=240,
                margin=dict(l=20, r=20, t=40, b=20),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#E2E8F0")
            )
            st.plotly_chart(fig_risk, use_container_width=True)

        with r_filter_col:
            st.markdown("#### Filter by Severity")
            impact_filter = st.radio("Impact / Severity", ["All", "High", "Medium", "Low"], horizontal=True)

        st.divider()
        col_r1, col_r2, col_r3 = st.columns(3)
        with col_r1:
            st.markdown("#### Schedule Risks")
            filtered_sched = [s for s in sched if impact_filter == "All" or str(s.get("impact", "")).lower() == impact_filter.lower()]
            if filtered_sched:
                for s in filtered_sched:
                    st.markdown(f'<div class="surface-card card-high"><div class="card-kicker">Impact: {s.get("impact")}</div><div class="card-title">{s.get("risk")}</div><div class="card-body">{s.get("evidence")}</div></div>', unsafe_allow_html=True)
            else:
                st.info("No matching schedule risks.")

        with col_r2:
            st.markdown("#### Dependency Gaps")
            if deps:
                for d in deps:
                    st.markdown(f'<div class="surface-card card-medium"><div class="card-kicker">Status: {d.get("status")}</div><div class="card-title">{d.get("dependency")}</div><div class="card-body">{d.get("evidence")}</div></div>', unsafe_allow_html=True)
            else:
                st.info("No dependency gaps detected.")

        with col_r3:
            st.markdown("#### Delivery Challenges")
            filtered_chal = [c for c in chal if impact_filter == "All" or str(c.get("severity", "")).lower() == impact_filter.lower()]
            if filtered_chal:
                for c in filtered_chal:
                    st.markdown(f'<div class="surface-card card-info"><div class="card-kicker">Severity: {c.get("severity")}</div><div class="card-title">{c.get("challenge")}</div><div class="card-body">{c.get("evidence")}</div></div>', unsafe_allow_html=True)
            else:
                st.info("No matching delivery challenges.")

# ================= PAGE 4: BLOCKERS & ACTIONS =================
elif active_page == "Blockers & Actions":
    st.subheader("Blocker & Action Item Triage")
    if not st.session_state.agent_results:
        st.info("Upload documents or load the sample project in Overview & Ingestion to view blockers.")
    else:
        blocker = st.session_state.agent_results["blocker"]

        col_b1, col_b2 = st.columns(2)
        with col_b1:
            st.markdown("#### Unresolved Issues & Blockers")
            blockers = blocker.get("unresolved_issues_and_blockers", [])
            if blockers:
                for b in blockers:
                    st.markdown(f'<div class="surface-card card-high"><div class="card-kicker">Impact: {b.get("impact")}</div><div class="card-title">{b.get("issue")}</div><div class="card-body">{b.get("source_evidence")}</div></div>', unsafe_allow_html=True)
            else:
                st.info("No active blockers detected.")

        with col_b2:
            st.markdown("#### Pending Decisions")
            decisions = blocker.get("pending_decisions", [])
            if decisions:
                for d in decisions:
                    st.markdown(f'<div class="surface-card card-medium"><div class="card-kicker">Status: {d.get("status")}</div><div class="card-title">{d.get("topic")}</div><div class="card-body">{d.get("source_evidence")}</div></div>', unsafe_allow_html=True)
            else:
                st.info("No pending decisions logged.")

        st.divider()
        st.markdown("#### Assigned Action Items")
        actions = blocker.get("assigned_action_items", [])
        if actions:
            actions_df = pd.DataFrame(actions)
            f_col1, f_col2 = st.columns(2)
            with f_col1:
                priorities = ["All"] + sorted(actions_df["priority"].dropna().unique().tolist()) if "priority" in actions_df.columns else ["All"]
                sel_prio = st.selectbox("Filter by Priority", priorities)
            with f_col2:
                assignees = ["All"] + sorted(actions_df["assignee"].dropna().unique().tolist()) if "assignee" in actions_df.columns else ["All"]
                sel_assignee = st.selectbox("Filter by Assignee", assignees)

            if sel_prio != "All" and "priority" in actions_df.columns:
                actions_df = actions_df[actions_df["priority"] == sel_prio]
            if sel_assignee != "All" and "assignee" in actions_df.columns:
                actions_df = actions_df[actions_df["assignee"] == sel_assignee]

            st.dataframe(actions_df, use_container_width=True, hide_index=True)
            st.download_button(
                "Export Action Items (.csv)",
                data=actions_df.to_csv(index=False),
                file_name="action_items.csv",
                mime="text/csv"
            )
        else:
            st.info("No action items extracted.")

# ================= PAGE 5: HEALTH SCORECARD =================
elif active_page == "Health Scorecard":
    st.subheader("Executive Project Health Scorecard")
    if not st.session_state.agent_results or "health" not in st.session_state.agent_results:
        st.info("Upload documents or load the sample project in Overview & Ingestion to compute the health score.")
    else:
        health = st.session_state.agent_results["health"]
        dims = health["dimensions"]

        g_col, r_col = st.columns(2)
        with g_col:
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=health["overall_score"],
                title={"text": f"Overall Health ({health['status']})", "font": {"size": 18, "color": "#F8FAFC"}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#94A3B8"},
                    "bar": {"color": health["color"]},
                    "bgcolor": "rgba(30, 41, 59, 0.5)",
                    "steps": [
                        {"range": [0, 59], "color": "rgba(239, 68, 68, 0.18)"},
                        {"range": [60, 79], "color": "rgba(245, 158, 11, 0.18)"},
                        {"range": [80, 100], "color": "rgba(16, 185, 129, 0.18)"}
                    ]
                }
            ))
            fig_gauge.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=20), paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#F8FAFC"))
            st.plotly_chart(fig_gauge, use_container_width=True)

        with r_col:
            fig_radar = go.Figure(data=go.Scatterpolar(
                r=[dims["scope_clarity"], dims["timeline_risk_health"], dims["blocker_health"]],
                theta=["Scope Clarity", "Timeline Risk Health", "Blocker Health"],
                fill="toself",
                line=dict(color=health["color"], width=2)
            ))
            fig_radar.update_layout(
                polar=dict(
                    bgcolor="rgba(30, 41, 59, 0.35)",
                    radialaxis=dict(visible=True, range=[0, 100], tickfont=dict(color="#94A3B8"))
                ),
                showlegend=False,
                margin=dict(l=40, r=40, t=30, b=30),
                height=300,
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#E2E8F0")
            )
            st.plotly_chart(fig_radar, use_container_width=True)

        st.divider()
        st.markdown("#### Executive Summary & Recommended Actions")
        st.info(health["summary"])
        for rec in health.get("recommendations", []):
            st.markdown(f'<div class="surface-card"><div class="card-body">{rec}</div></div>', unsafe_allow_html=True)

# ================= PAGE 6: DOCUMENTATION =================
elif active_page == "Documentation":
    st.subheader("Automated Documentation Package")
    if not st.session_state.agent_results or "docs" not in st.session_state.agent_results:
        st.info("Upload documents or load the sample project in Overview & Ingestion to generate documentation.")
    else:
        docs = st.session_state.agent_results["docs"]
        doc_t1, doc_t2, doc_t3, doc_t4 = st.tabs(["User Stories", "Risk Register", "Action Items", "Export Package"])

        with doc_t1:
            stories = docs.get("user_stories", [])
            if stories:
                for us in stories:
                    with st.expander(f"{us.get('story_id')}: {us.get('title')}", expanded=True):
                        st.markdown(f"**As a** *{us.get('role')}*, **I want to** *{us.get('action')}*, **so that** *{us.get('benefit')}*.")
                        st.markdown("**Acceptance Criteria:**")
                        for ac in us.get("acceptance_criteria", []):
                            st.markdown(f"- [ ] {ac}")
            else:
                st.info("No deliverables found to generate user stories.")

        with doc_t2:
            rr_df = pd.DataFrame(docs.get("risk_register", []))
            if not rr_df.empty:
                st.dataframe(rr_df, use_container_width=True, hide_index=True)
            else:
                st.info("No risks identified for the risk register.")

        with doc_t3:
            act_df = pd.DataFrame(docs.get("action_items_list", []))
            if not act_df.empty:
                st.dataframe(act_df, use_container_width=True, hide_index=True)
            else:
                st.info("No structured action items found.")

        with doc_t4:
            md_content = docs.get("markdown_export", "")
            exp_c1, exp_c2 = st.columns(2)
            with exp_c1:
                st.download_button(
                    label="Download Markdown Package (.md)",
                    data=md_content,
                    file_name="project_documentation_package.md",
                    mime="text/markdown",
                    use_container_width=True
                )
            with exp_c2:
                st.download_button(
                    label="Download Full Intelligence JSON (.json)",
                    data=json.dumps(st.session_state.agent_results, indent=2),
                    file_name="project_intelligence_report.json",
                    mime="application/json",
                    use_container_width=True
                )
            st.code(md_content, language="markdown")

# ================= PAGE 7: AI ASSISTANT =================
elif active_page == "AI Assistant":
    st.subheader("Conversational Project Intelligence Assistant")
    assistant = ConversationalAssistant(st.session_state.rag_pipeline, llm_client)

    st.markdown("**Suggested Executive Queries**")
    qp1, qp2, qp3, qp4 = st.columns(4)
    quick_prompt = None
    if qp1.button("Are we on track?", use_container_width=True):
        quick_prompt = "Are we on track?"
    if qp2.button("What are our biggest risks?", use_container_width=True):
        quick_prompt = "What are our biggest risks?"
    if qp3.button("What is blocking Milestone 2?", use_container_width=True):
        quick_prompt = "What is blocking Milestone 2?"
    if qp4.button("Clear Chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

    for chat in st.session_state.chat_history:
        with st.chat_message(chat["role"]):
            st.markdown(chat["content"])
            if chat.get("citations"):
                with st.expander("Grounded Document Citations"):
                    for c in chat["citations"]:
                        st.markdown(f"- **{c['source']}** (Section {c['section']}, Similarity: `{c['similarity']}`): `{c['snippet']}`")

    user_q = st.chat_input("Ask about project status, risks, blockers, or deliverables...") or quick_prompt
    if user_q:
        st.session_state.chat_history.append({"role": "user", "content": user_q})
        with st.chat_message("user"):
            st.markdown(user_q)

        with st.chat_message("assistant"):
            with st.spinner("Searching knowledge base and synthesizing grounded response..."):
                resp = assistant.answer_query(user_q, agent_results=st.session_state.agent_results)
                st.markdown(resp["answer"])
                if resp["citations"]:
                    with st.expander("Grounded Document Citations"):
                        for c in resp["citations"]:
                            st.markdown(f"- **{c['source']}** (Section {c['section']}, Similarity: `{c['similarity']}`): `{c['snippet']}`")
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": resp["answer"],
                    "citations": resp["citations"]
                })

# ================= PAGE 8: VECTOR SEARCH =================
elif active_page == "Vector Search":
    st.subheader("Vector Knowledge Base Search")
    q_col, k_col = st.columns([4, 1])
    with q_col:
        query_input = st.text_input("Enter search query:", value="What is blocking Milestone 2 and what did VoltaCore delay?")
    with k_col:
        top_k_val = st.slider("Top K", min_value=1, max_value=10, value=4)

    if st.button("Search Knowledge Base", type="primary"):
        if not st.session_state.rag_pipeline.is_indexed:
            st.warning("Please upload documents or load the sample project in Overview & Ingestion first.")
        else:
            with st.spinner("Retrieving top matches from vector index..."):
                retrieved = st.session_state.rag_pipeline.retrieve(query_input, top_k=top_k_val)
                if not retrieved:
                    st.info("No matching chunks found.")
                else:
                    for idx, (chunk, score) in enumerate(retrieved):
                        with st.expander(f"Match #{idx+1} | {chunk.source} (Similarity: {score:.3f})", expanded=(idx == 0)):
                            st.progress(min(max(float(score), 0.0), 1.0))
                            st.markdown(f"**Document Type:** `{chunk.doc_type}` | **Chunk Position:** `{chunk.pos}`")
                            st.write(chunk.text)

st.markdown("""
<div class="site-footer">
    <span>AegisPM Enterprise Project Intelligence</span>
    <span>Grounded Multi-Agent RAG Architecture</span>
</div>
""", unsafe_allow_html=True)
