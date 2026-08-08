import re
import streamlit as st
from pipeline import run_research_pipeline
from agents import build_reader_agent, build_search_agent, writer_chain, critic_chain
def content_to_text(content):
    """Convert LangChain/Gemini message content into plain text."""

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []

        for block in content:

            if hasattr(block, "text"):
                parts.append(block.text)

            elif isinstance(block, dict):
                parts.append(block.get("text", ""))

            elif isinstance(block, str):
                parts.append(block)

            else:
                parts.append(str(block))

        return "\n".join(parts)

    return str(content)
st.set_page_config(
    page_title="Research Agent",
    page_icon="🧭",
    layout="wide",
)

# ----------------------------------------------------------------------------
# Custom styling
# ----------------------------------------------------------------------------
st.markdown("""
<style>
    /* Overall font + spacing */
    html, body, [class*="css"] {
        font-family: "Inter", "Segoe UI", sans-serif;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1100px;
    }

    /* Hero header */
    .hero{
    padding:2rem;
    margin-bottom:2rem;
    border-radius:18px;
    background:var(--secondary-background-color);
    box-shadow:0 2px 8px rgba(0,0,0,.08);
}

.hero::before{
    content:"";
    position:absolute;
    inset:0;
    border:1px solid #64748b;
    border-radius:18px;
    pointer-events:none;
}
    .hero h1 {
       color:var(--text-color);
        font-size: 2rem;
        font-weight: 700;
        margin-bottom: 0.3rem;
    }
    .hero p {
        color:var(--text-color);
        font-size: 1rem;
        margin: 0;
    }

    /* Pipeline step chips */
    .step-row {
        display: flex;
        gap: 0.6rem;
        margin-top: 1.2rem;
        flex-wrap: wrap;
    }
    .step-chip {
        background: #1f2937;
        border: 1px solid #374151;
        color: #d1d5db;
        border-radius: 999px;
        padding: 0.35rem 0.9rem;
        font-size: 0.82rem;
        display: flex;
        align-items: center;
        gap: 0.4rem;
    }
    .step-chip .num {
        background:transparent;
        border:1px solid rgba(128,128,128,.25);
        color:var(--text-color);
        width: 18px;
        height: 18px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 0.7rem;
        font-weight: 600;
    }

    /* Input card */
    .input-card {
         background: var(--secondary-background-color);
    }

    /* Result cards */
    .result-card {
       background:var(--secondary-background-color);
    border:1.5px solid rgba(128,128,128,.15);
        border-radius: 14px;
        padding: 1.6rem 1.8rem;
        margin-bottom: 1rem;
    }
    .result-card h3 {
        margin-top: 0;
    }

    /* Badge */
    .badge {
        display: inline-block;
        background: #059669;
        color: white;
        font-size: 0.75rem;
        font-weight: 600;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        margin-bottom: 0.6rem;
    }
    .badge-critic {
        background: #d97706;
    }

    /* Buttons */
    .stButton > button {
        border-radius: 10px;
        font-weight: 600;
        padding: 0.55rem 1.4rem;
    }
    .source-card{
    background:var(--secondary-background-color);
    border:1px solid #64748b;
    border-left:4px solid #2563eb;
    padding:16px;
    border-radius:10px;
    margin-bottom:12px;
}
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 0.5rem 1rem;
    }
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Hero header
# ----------------------------------------------------------------------------
st.markdown("""
<div class="hero">
    <h1>🧭 Research Agent</h1>
    <p>Multi-agent pipeline that searches, reads, writes, and critiques a research report on any topic.</p>
    <div class="step-row">
        <div class="step-chip"><span class="num">1</span> Search</div>
        <div class="step-chip"><span class="num">2</span> Read &amp; Scrape</div>
        <div class="step-chip"><span class="num">3</span> Write</div>
        <div class="step-chip"><span class="num">4</span> Critique</div>
    </div>
</div>
""", unsafe_allow_html=True)



# ----------------------------------------------------------------------------
# Input
# ----------------------------------------------------------------------------
if "state" not in st.session_state:
    st.session_state.state = None

st.markdown('<div class="input-card">', unsafe_allow_html=True)

with st.form("research_form"):

    col1, col2 = st.columns([5, 1])

    with col1:
        topic = st.text_input(
            "Research topic",
            placeholder="e.g. Impact of AI on climate modeling",
            label_visibility="collapsed",
        )

    with col2:
        run_button = st.form_submit_button(
            "▶ Run",
            use_container_width=True,
        )

st.markdown("</div>", unsafe_allow_html=True)


def run_pipeline_with_ui(topic: str) -> dict:
    """
    Mirrors run_research_pipeline from pipeline.py, but writes
    progress/output to Streamlit UI elements as it goes.
    """
    state = {}
    progress = st.progress(0, text="Starting pipeline...")

    # ---- Step 1: Search agent ----
    step1 = st.status("🔍 Step 1 — Search agent is working...", expanded=True)
    search_agent = build_search_agent()
    search_result = search_agent.invoke({
    "messages": [(
        "user",
        f""" Search the web for: {topic}
    You MUST use the web_search tool.
    Return ONLY the tool output.

    For every search result use exactly this format:

    Title: <title>
    URL: <url>
    Snippet: <snippet>

    Separate every result using:

    ----

    Do NOT summarize.
    Do NOT explain.
    Do NOT rewrite.
    Do NOT remove URLs.
    """
        )]
    })
    state["search_results"] = content_to_text(search_result["messages"][-1].content)
    step1.write(state["search_results"])
    step1.update(label="🔍 Step 1 — Search complete", state="complete", expanded=False)
    progress.progress(25, text="Search complete — reading top sources...")

    # ---- Step 2: Reader agent ----
    step2 = st.status("📖 Step 2 — Reader agent is scraping top resources...", expanded=True)
    reader_agent = build_reader_agent()
    reader_result = reader_agent.invoke({
        "messages": [("user",
            f"Based on the following search results about '{topic}', "
            f"pick the most relevant URL and scrape it for deeper content.\n\n"
            f"Search Results:\n{state['search_results'][:800]}"
        )]
    })
    state["scraped_content"] = content_to_text(reader_result["messages"][-1].content)
    step2.write(state["scraped_content"])
    step2.update(label="📖 Step 2 — Scraping complete", state="complete", expanded=False)
    progress.progress(55, text="Scraping complete — drafting report...")

    # ---- Step 3: Writer chain ----
    step3 = st.status("✍️ Step 3 — Writer is drafting the report...", expanded=True)
    research_combined = (
        f"SEARCH RESULTS : \n {state['search_results']} \n\n"
        f"DETAILED SCRAPED CONTENT : \n {state['scraped_content']}"
    )
    state["report"] = writer_chain.invoke({
        "topic": topic,
        "research": research_combined
    })
    step3.write(state["report"])
    step3.update(label="✍️ Step 3 — Report drafted", state="complete", expanded=False)
    progress.progress(80, text="Report drafted — running critic review...")

    # ---- Step 4: Critic chain ----
    step4 = st.status("🧐 Step 4 — Critic is reviewing the report...", expanded=True)
    state["feedback"] = critic_chain.invoke({
        "report": state["report"]
    })
    step4.write(state["feedback"])
    step4.update(label="🧐 Step 4 — Review complete", state="complete", expanded=False)
    st.success("Research pipeline completed successfully!")
    progress.progress(100, text="Done!")

    return state


if run_button:

    if not topic.strip():
        st.warning("Please enter a research topic.")

    else:
        try:
            st.session_state.state = run_pipeline_with_ui(topic.strip())
            st.rerun()

        except Exception as e:

            error = str(e)

            if "RESOURCE_EXHAUSTED" in error or "429" in error:
                st.error(
                    "⚠️ Gemini API quota exceeded. Please try again later."
                )
            else:
                st.error(
                    f"⚠️ An unexpected error occurred:\n\n{error}"
                )

# ----------------------------------------------------------------------------
# Results
# ----------------------------------------------------------------------------
if st.session_state.state:
    st.subheader(f"📌 {topic}")
    state = st.session_state.state
    report_text = state["report"] if isinstance(state["report"], str) else str(state["report"])
    feedback_text = state["feedback"] if isinstance(state["feedback"], str) else str(state["feedback"])

    st.markdown("### 📋 Results")
    tab_report, tab_critic, tab_search, tab_scraped = st.tabs(
        ["📄 Report", "🧐 Critic Feedback", "🔍 Search Results", "📚 Scraped Content"]
    )

    with tab_report:

    # Report statistics
        col1, col2 = st.columns(2)

        with col1:
            st.metric("📄 Words", len(report_text.split()))

        with col2:
            st.metric("🔤 Characters", len(report_text))

        st.markdown('<div class="result-card">', unsafe_allow_html=True)

        st.markdown(
            '<span class="badge">FINAL REPORT</span>',
            unsafe_allow_html=True
        )
        st.markdown(report_text)
        st.markdown("</div>", unsafe_allow_html=True)
        # Download buttons
        col1, col2 = st.columns(2)
        with col1:
            st.download_button(
                "⬇️ Download Markdown",
                data=report_text,
                file_name="research_report.md",
                mime="text/markdown",
                use_container_width=True,
        )
        with col2:
            st.download_button(
                "⬇️ Download TXT",
                data=report_text,
                file_name="research_report.txt",
                mime="text/plain",
                use_container_width=True,
        )

    with tab_critic:
        match = re.search(r"Score:\s*(\d+)/10", feedback_text)
        if match:
            st.metric("Overall Score", f"{match.group(1)}/10")
        st.markdown('<div class="result-card">', unsafe_allow_html=True)
        st.markdown('<span class="badge badge-critic">CRITIC REVIEW</span>', unsafe_allow_html=True)
        st.markdown(feedback_text)
        st.markdown('</div>', unsafe_allow_html=True)

    with tab_search:
        st.text(state["search_results"])
    with tab_scraped:

        with st.expander("📄 View Scraped Content", expanded=False):
            st.write(state["scraped_content"])
else:
    st.caption("Enter a topic above and click Run to get started.")