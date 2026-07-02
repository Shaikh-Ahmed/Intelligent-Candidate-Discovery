#!/usr/bin/env python3
"""
Streamlit UI — Premium Intelligent Candidate Discovery Dashboard.
Deployed on HuggingFace Spaces as the hackathon sandbox.

Usage:
    streamlit run app.py
"""
import streamlit as st
import pandas as pd
import json
import time
import os
import sys
from pathlib import Path
from datetime import datetime

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import config
from src.utils import load_json, setup_logging
from src.jd_parser import JDRequirements
from src.ranker import CandidateRanker

# ---------------------------------------------------------------------------
# Page Config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Redrob AI — Intelligent Candidate Ranker",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS — Premium Dark Theme with Glassmorphism
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* Global theme */
    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* Header styling */
    .main-header {
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        border: 1px solid rgba(255, 255, 255, 0.08);
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
    }
    .main-header h1 {
        color: #ffffff;
        font-size: 2rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .main-header p {
        color: rgba(255, 255, 255, 0.7);
        font-size: 1rem;
        margin: 0.5rem 0 0 0;
    }

    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, rgba(15, 12, 41, 0.8) 0%, rgba(48, 43, 99, 0.6) 100%);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        backdrop-filter: blur(10px);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 20px rgba(99, 102, 241, 0.2);
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #818cf8, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .metric-label {
        font-size: 0.8rem;
        color: rgba(255, 255, 255, 0.5);
        text-transform: uppercase;
        letter-spacing: 0.1em;
        margin-top: 0.3rem;
    }

    /* Candidate card */
    .candidate-card {
        background: linear-gradient(135deg, rgba(30, 27, 60, 0.9) 0%, rgba(20, 18, 40, 0.95) 100%);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        margin-bottom: 0.8rem;
        transition: all 0.3s ease;
    }
    .candidate-card:hover {
        border-color: rgba(129, 140, 248, 0.4);
        box-shadow: 0 4px 24px rgba(99, 102, 241, 0.15);
    }

    /* Rank badge */
    .rank-badge {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 36px;
        height: 36px;
        border-radius: 10px;
        font-weight: 700;
        font-size: 0.9rem;
    }
    .rank-top10 {
        background: linear-gradient(135deg, #f59e0b, #ef4444);
        color: white;
    }
    .rank-top30 {
        background: linear-gradient(135deg, #818cf8, #6366f1);
        color: white;
    }
    .rank-rest {
        background: rgba(255, 255, 255, 0.1);
        color: rgba(255, 255, 255, 0.7);
    }

    /* Score bar */
    .score-bar-container {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 6px;
        height: 8px;
        overflow: hidden;
    }
    .score-bar {
        height: 100%;
        border-radius: 6px;
        transition: width 0.5s ease;
    }
    .score-high {
        background: linear-gradient(90deg, #22c55e, #16a34a);
    }
    .score-mid {
        background: linear-gradient(90deg, #eab308, #f59e0b);
    }
    .score-low {
        background: linear-gradient(90deg, #ef4444, #dc2626);
    }

    /* Tag pills */
    .tag-pill {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 20px;
        font-size: 0.7rem;
        font-weight: 500;
        margin: 0.15rem;
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    .tag-must-have {
        background: rgba(34, 197, 94, 0.15);
        color: #4ade80;
        border-color: rgba(34, 197, 94, 0.3);
    }
    .tag-nice-to-have {
        background: rgba(99, 102, 241, 0.15);
        color: #a5b4fc;
        border-color: rgba(99, 102, 241, 0.3);
    }
    .tag-warning {
        background: rgba(239, 68, 68, 0.15);
        color: #fca5a5;
        border-color: rgba(239, 68, 68, 0.3);
    }

    /* Section headers */
    .section-header {
        font-size: 1.3rem;
        font-weight: 700;
        margin: 1.5rem 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid rgba(99, 102, 241, 0.3);
    }

    /* Sidebar styling */
    .sidebar-header {
        font-size: 0.85rem;
        font-weight: 600;
        color: rgba(255, 255, 255, 0.6);
        text-transform: uppercase;
        letter-spacing: 0.1em;
        margin: 1rem 0 0.5rem 0;
    }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Custom scrollbar */
    ::-webkit-scrollbar {
        width: 6px;
    }
    ::-webkit-scrollbar-track {
        background: transparent;
    }
    ::-webkit-scrollbar-thumb {
        background: rgba(99, 102, 241, 0.3);
        border-radius: 3px;
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# State Management
# ---------------------------------------------------------------------------
@st.cache_resource
def load_ranker():
    """Load the ranker with pre-computed artifacts (cached)."""
    ranker = CandidateRanker()
    try:
        ranker.load_precomputed()
        return ranker, True
    except Exception as e:
        return ranker, False


@st.cache_data
def load_candidates_data():
    """Load sample candidates for detailed view."""
    sample_path = config.SAMPLE_CANDIDATES_JSON
    if sample_path.exists():
        with open(sample_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


@st.cache_data
def run_ranking(_ranker):
    """Run the ranking pipeline (cached)."""
    try:
        ranked = _ranker.rank_candidates(top_k=100)
        return ranked, None
    except Exception as e:
        return [], str(e)


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------
def get_score_color(score: float) -> str:
    if score >= 0.7:
        return "score-high"
    elif score >= 0.4:
        return "score-mid"
    return "score-low"


def render_score_bar(score: float, max_width: int = 100) -> str:
    width = int(score * max_width)
    color_class = get_score_color(score)
    return f"""
    <div class="score-bar-container" style="width: {max_width}%;">
        <div class="score-bar {color_class}" style="width: {width}%;"></div>
    </div>
    """


def render_rank_badge(rank: int) -> str:
    if rank <= 10:
        cls = "rank-top10"
    elif rank <= 30:
        cls = "rank-top30"
    else:
        cls = "rank-rest"
    return f'<span class="rank-badge {cls}">#{rank}</span>'


def render_candidate_card(entry: dict, expanded: bool = False) -> None:
    """Render a single candidate card."""
    rank = entry.get("rank", 0)
    cid = entry.get("candidate_id", "")
    score = entry.get("final_score", 0)
    reasoning = entry.get("reasoning", "No reasoning available")
    components = entry.get("components", {})

    col1, col2, col3 = st.columns([0.5, 4, 1.5])

    with col1:
        st.markdown(render_rank_badge(rank), unsafe_allow_html=True)

    with col2:
        st.markdown(f"**{cid}**")
        st.caption(reasoning if reasoning else "—")

    with col3:
        st.metric("Score", f"{score:.4f}")

    if expanded:
        st.markdown("**Score Breakdown:**")
        cols = st.columns(len(components))
        for col, (name, value) in zip(cols, components.items()):
            with col:
                display_name = name.replace("_", " ").title()
                st.progress(value, text=f"{display_name}: {value:.2f}")


# ---------------------------------------------------------------------------
# Main App
# ---------------------------------------------------------------------------
def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🧠 Intelligent Candidate Discovery</h1>
        <p>AI-Powered Ranking Engine for Redrob — Senior AI Engineer Role</p>
    </div>
    """, unsafe_allow_html=True)

    # Load data
    ranker, precomputed_available = load_ranker()

    # Sidebar
    with st.sidebar:
        st.markdown("### ⚙️ Controls")
        st.markdown('<p class="sidebar-header">Pipeline Status</p>', unsafe_allow_html=True)

        if precomputed_available:
            st.success("✅ Pre-computed artifacts loaded")
            st.info(f"📊 {len(ranker.candidate_ids):,} candidates indexed")
            st.info(f"🚨 {len(ranker.honeypot_ids)} honeypots detected")
            st.info(f"💬 {len(ranker.reasoning_cache)} reasonings cached")
        else:
            st.warning("⚠️ Pre-computed artifacts not found")
            st.markdown("""
            Run pre-computation first:
            ```bash
            python precompute.py -c ./candidates.jsonl
            ```
            """)

        st.markdown('<p class="sidebar-header">Display Options</p>', unsafe_allow_html=True)
        show_top_n = st.slider("Show top N candidates", 10, 100, 100)
        show_components = st.checkbox("Show score breakdown", value=True)
        show_honeypots = st.checkbox("Show honeypot report", value=False)

    # Tab navigation
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Ranking Dashboard",
        "🔍 JD Analysis",
        "📈 Analytics",
        "🚨 Honeypot Report",
        "📥 Export",
    ])

    # ---- Tab 1: Ranking Dashboard ----
    with tab1:
        if precomputed_available:
            # Run ranking
            with st.spinner("Running ranking pipeline..."):
                start = time.time()
                ranked, error = run_ranking(ranker)
                elapsed = time.time() - start

            if error:
                st.error(f"Ranking failed: {error}")
            elif ranked:
                # Metrics row
                col1, col2, col3, col4, col5 = st.columns(5)
                with col1:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-value">{len(ranked)}</div>
                        <div class="metric-label">Ranked Candidates</div>
                    </div>
                    """, unsafe_allow_html=True)
                with col2:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-value">{ranked[0]['final_score']:.3f}</div>
                        <div class="metric-label">Top Score</div>
                    </div>
                    """, unsafe_allow_html=True)
                with col3:
                    avg_score = sum(r["final_score"] for r in ranked) / len(ranked)
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-value">{avg_score:.3f}</div>
                        <div class="metric-label">Avg Score</div>
                    </div>
                    """, unsafe_allow_html=True)
                with col4:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-value">{elapsed:.1f}s</div>
                        <div class="metric-label">Runtime</div>
                    </div>
                    """, unsafe_allow_html=True)
                with col5:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-value">{len(ranker.honeypot_ids)}</div>
                        <div class="metric-label">Honeypots Blocked</div>
                    </div>
                    """, unsafe_allow_html=True)

                st.markdown("---")

                # Search/filter
                search = st.text_input("🔍 Filter by candidate ID", placeholder="CAND_")

                # Ranked list
                displayed = ranked[:show_top_n]
                if search:
                    displayed = [r for r in displayed if search.upper() in r["candidate_id"]]

                for entry in displayed:
                    with st.container():
                        render_candidate_card(entry, expanded=show_components)
                    st.markdown("---")
            else:
                st.info("No ranking results available. Run pre-computation first.")
        else:
            st.warning("Pre-computed artifacts required. See sidebar for instructions.")

    # ---- Tab 2: JD Analysis ----
    with tab2:
        st.markdown('<div class="section-header">📋 Job Description Analysis</div>',
                    unsafe_allow_html=True)

        jd = ranker.jd_requirements or JDRequirements()

        col1, col2 = st.columns(2)
        with col1:
            st.subheader(f"🎯 {jd.title}")
            st.caption(f"**Company:** {jd.company}")
            st.caption(f"**Experience:** {jd.experience_range[0]}-{jd.experience_range[1]} years")
            st.caption(f"**Location:** {', '.join(jd.preferred_locations)}")
            st.caption(f"**Work Mode:** {jd.work_mode}")
            st.caption(f"**Notice Period:** ≤{jd.notice_period_preference_days} days preferred")

        with col2:
            st.subheader("🟢 Must-Have Skills")
            for skill in jd.must_have_skills:
                st.markdown(f'<span class="tag-pill tag-must-have">{skill}</span>',
                          unsafe_allow_html=True)

            st.subheader("🔵 Nice-to-Have")
            for skill in jd.nice_to_have_skills:
                st.markdown(f'<span class="tag-pill tag-nice-to-have">{skill}</span>',
                          unsafe_allow_html=True)

        st.subheader("🔴 Disqualifiers")
        for dq in jd.disqualifiers:
            st.markdown(f'<span class="tag-pill tag-warning">✗ {dq}</span>',
                      unsafe_allow_html=True)

        st.subheader("🎭 Cultural Signals")
        for signal in jd.cultural_signals:
            st.markdown(f"- {signal}")

    # ---- Tab 3: Analytics ----
    with tab3:
        if precomputed_available and ranker.features_df is not None:
            st.markdown('<div class="section-header">📈 Analytics Dashboard</div>',
                        unsafe_allow_html=True)

            df = ranker.features_df

            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Experience Distribution")
                if "years_of_experience" in df.columns:
                    st.bar_chart(
                        df["years_of_experience"].clip(0, 20).value_counts().sort_index(),
                        use_container_width=True,
                    )

                st.subheader("Must-Have Skills Coverage")
                if "must_have_skill_count" in df.columns:
                    st.bar_chart(
                        df["must_have_skill_count"].value_counts().sort_index(),
                        use_container_width=True,
                    )

            with col2:
                st.subheader("Location — India vs Other")
                if "is_india" in df.columns:
                    india_counts = df["is_india"].value_counts()
                    st.bar_chart(india_counts, use_container_width=True)

                st.subheader("AI/ML Title Distribution")
                if "has_ai_ml_title" in df.columns:
                    title_counts = df["has_ai_ml_title"].value_counts()
                    st.bar_chart(title_counts, use_container_width=True)

            # Feature statistics
            st.subheader("Feature Statistics")
            numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
            if numeric_cols:
                st.dataframe(
                    df[numeric_cols[:15]].describe().round(3),
                    use_container_width=True,
                )
        else:
            st.info("Load pre-computed features to view analytics.")

    # ---- Tab 4: Honeypot Report ----
    with tab4:
        st.markdown('<div class="section-header">🚨 Honeypot Detection Report</div>',
                    unsafe_allow_html=True)

        hp_path = config.PRECOMPUTED_DIR / "honeypot_flags.json"
        if hp_path.exists():
            hp_data = load_json(hp_path)
            honeypots = {cid: data for cid, data in hp_data.items()
                        if data.get("is_honeypot", False)}

            st.metric("Total Honeypots Detected", len(honeypots))

            if honeypots:
                for cid, data in list(honeypots.items())[:20]:
                    with st.expander(f"🚨 {cid} — Anomaly Score: {data['anomaly_score']:.2f}"):
                        for flag in data.get("flags", []):
                            st.warning(flag)
            else:
                st.success("No honeypots detected in the dataset.")
        else:
            st.info("Run pre-computation to generate honeypot report.")

    # ---- Tab 5: Export ----
    with tab5:
        st.markdown('<div class="section-header">📥 Export Submission</div>',
                    unsafe_allow_html=True)

        if precomputed_available:
            ranked, error = run_ranking(ranker)
            if ranked and not error:
                # Build CSV content
                csv_lines = ["candidate_id,rank,score,reasoning"]
                for entry in ranked:
                    reasoning = entry.get("reasoning", "").replace('"', "'").replace("\n", " ")
                    csv_lines.append(
                        f'{entry["candidate_id"]},{entry["rank"]},{entry["final_score"]:.4f},"{reasoning}"'
                    )
                csv_content = "\n".join(csv_lines) + "\n"

                st.download_button(
                    label="📥 Download submission.csv",
                    data=csv_content,
                    file_name="submission.csv",
                    mime="text/csv",
                    type="primary",
                )

                st.subheader("Preview")
                preview_df = pd.DataFrame([
                    {
                        "Rank": r["rank"],
                        "Candidate ID": r["candidate_id"],
                        "Score": f"{r['final_score']:.4f}",
                        "Reasoning": r.get("reasoning", "")[:100] + "...",
                    }
                    for r in ranked[:20]
                ])
                st.dataframe(preview_df, use_container_width=True, hide_index=True)
        else:
            st.warning("Pre-computed artifacts required for export.")


if __name__ == "__main__":
    main()
