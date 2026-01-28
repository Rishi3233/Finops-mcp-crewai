"""
app.py - PRODUCTION VERSION
Includes:
- Fixed Google Drive URL handling
- Rate limit management
- Better error messages
- Token-conscious design
"""
import os
os.environ['CREWAI_TELEMETRY_ENABLED'] = 'false'

import streamlit as st
import pandas as pd
import sys
from pathlib import Path
import time

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from mcp.mcp_server import MCPServer
from tools.mcp_tools import MCPTools
from crew.crew import create_crew
from evaluation import AgentEvaluator

# Page Config
st.set_page_config(
    page_title="FinOps AI – MCP + CrewAI",
    page_icon="☁️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        margin-bottom: 0.5rem;
    }
    .subtitle {
        font-size: 1.2rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .rate-limit-warning {
        background-color: #fff3cd;
        border-left: 4px solid #ffc107;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 4px;
    }
    .success-box {
        background-color: #d4edda;
        border-left: 4px solid #28a745;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<div class="main-header">☁️ FinOps AI Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Cloud Cost Optimization with MCP + CrewAI + Evaluation</div>', unsafe_allow_html=True)

# -----------------------------
# Initialize Session State
# -----------------------------
if "evaluator" not in st.session_state:
    st.session_state.evaluator = AgentEvaluator()

if "evaluation_results" not in st.session_state:
    st.session_state.evaluation_results = None

if "last_query_time" not in st.session_state:
    st.session_state.last_query_time = None

# -----------------------------
# Sidebar - Data Source Configuration
# -----------------------------
st.sidebar.header("🔧 Data Source Configuration")

data_source_type = st.sidebar.radio(
    "Select Data Source",
    options=["Local File", "Google Drive"],
    help="Choose where your cloud resource data is stored"
)

if data_source_type == "Google Drive":
    st.sidebar.info("""
    **Google Drive URL Formats:**
    ✓ Full URL: `https://drive.google.com/file/d/FILE_ID/view`
    ✓ Partial: `FILE_ID/view`
    ✓ Just ID: `FILE_ID`
    
    **Steps:**
    1. Upload CSV to Google Drive
    2. Right-click → Share
    3. Set "Anyone with link can view"
    4. Copy link and paste below
    """)
    
    gdrive_url = st.sidebar.text_input(
        "Google Drive URL or File ID",
        placeholder="FILE_ID or full URL",
        help="Paste the shareable link or just the file ID"
    )
    
    if gdrive_url and st.sidebar.button("📥 Load from Google Drive"):
        data_source = gdrive_url
        source_type = "gdrive"
        st.session_state.data_loaded = False
    else:
        data_source = None
        source_type = "local"
else:
    data_source = project_root / "data" / "Cloud_Dataset.csv"
    source_type = "local"

# -----------------------------
# Load Data with Error Handling
# -----------------------------
@st.cache_data
def load_data_local():
    """Load cloud resource data from local CSV"""
    try:
        data_path = project_root / "data" / "Cloud_Dataset.csv"
        if not data_path.exists():
            st.error(f"File not found: {data_path}")
            return pd.DataFrame()
        df = pd.read_csv(data_path)
        return df
    except Exception as e:
        st.error(f"Error loading local data: {e}")
        return pd.DataFrame()

# Load data based on source type
if source_type == "local":
    df = load_data_local()
    if not df.empty:
        st.sidebar.success(f"✓ Loaded {len(df)} records from local file")
else:
    if data_source:
        try:
            with st.spinner("Loading data from Google Drive..."):
                # Create temporary MCP to fetch data
                temp_mcp = MCPServer(data_source, source_type="gdrive")
                df = temp_mcp.df
                st.sidebar.success(f"✓ Loaded {len(df)} records from Google Drive")
                st.session_state.data_loaded = True
        except ValueError as e:
            st.sidebar.error(f"❌ {str(e)}")
            st.sidebar.info("💡 Falling back to local data...")
            df = load_data_local()
            source_type = "local"
        except Exception as e:
            st.sidebar.error(f"❌ Unexpected error: {str(e)}")
            st.sidebar.info("💡 Falling back to local data...")
            df = load_data_local()
            source_type = "local"
    else:
        st.sidebar.warning("⚠️ Please provide a Google Drive URL")
        df = load_data_local()
        source_type = "local"

# -----------------------------
# Initialize MCP
# -----------------------------
@st.cache_resource
def init_mcp(_df, _source_type):
    """Initialize MCP Server, Tools, and Crew"""
    try:
        mcp = MCPServer(_df, source_type="dataframe")
        tools = MCPTools(mcp)
        crew = create_crew(tools)
        return mcp, tools, crew
    except Exception as e:
        st.error(f"Error initializing MCP: {e}")
        return None, None, None

if not df.empty:
    mcp, tools, crew = init_mcp(df, source_type)
else:
    st.error("❌ Failed to load data. Please check your data source.")
    st.stop()

# -----------------------------
# Sidebar - Dashboard
# -----------------------------
with st.sidebar:
    st.markdown("---")
    st.header("⚙️ Dashboard")
    
    # Data Source Info
    st.subheader("📁 Active Data Source")
    if source_type == "gdrive":
        st.success("✅ Google Drive (MCP Enabled)")
        if st.button("🔄 Refresh Data"):
            try:
                mcp.refresh_data()
                st.success("Data refreshed!")
                st.rerun()
            except Exception as e:
                st.error(f"Refresh failed: {e}")
    else:
        st.info("📁 Local File")
    
    # Metadata
    metadata = mcp.get_metadata()
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Records", f"{metadata['total_records']:,}")
    with col2:
        st.metric("Providers", len(metadata['providers']))
    
    st.markdown("---")
    
    # Quick Stats
    st.subheader("📊 Cost Overview")
    summary = mcp.provider_summary()
    total_cost = sum(s['total_cost'] for s in summary.values())
    total_waste = sum(s['total_waste'] for s in summary.values())
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Total Cost", f"${total_cost:,.0f}")
    with col2:
        st.metric("Total Waste", f"${total_waste:,.0f}")
    
    waste_pct = (total_waste / total_cost * 100) if total_cost > 0 else 0
    st.metric("Waste Percentage", f"{waste_pct:.1f}%")
    
    st.markdown("---")
    
    # Provider Breakdown
    st.subheader("🌐 By Provider")
    for provider, stats in summary.items():
        with st.expander(f"{provider}"):
            st.write(f"**Cost:** ${stats['total_cost']:,.0f}")
            st.write(f"**Efficiency:** {stats['avg_efficiency']:.1f}%")
            st.write(f"**High Risk:** {stats['high_risk_count']}")
    
    st.markdown("---")
    
    # Rate Limit Warning
    st.subheader("⚠️ Rate Limit Info")
    if st.session_state.last_query_time:
        time_since = time.time() - st.session_state.last_query_time
        if time_since < 60:
            st.warning(f"Last query: {int(time_since)}s ago")
        else:
            st.info(f"Last query: {int(time_since/60)}m ago")
    
    st.info("""
    **Groq Free Tier:**
    - 100K tokens/day
    - ~30-50 queries/day
    - Resets every 24h
    
    **Tips:**
    - Use specific queries
    - Avoid repeated queries
    - Wait if rate limited
    """)
    
    st.markdown("---")
    
    # Controls
    st.subheader("🎛️ Options")
    enable_evaluation = st.checkbox("Enable Evaluation", True)
    show_data = st.checkbox("Show Raw Data", False)
    show_debug = st.checkbox("Show Debug Info", False)

# -----------------------------
# Main Content Area
# -----------------------------
st.markdown("### 💬 Ask Your Question")

# Rate limit check
def check_rate_limit():
    """Check if enough time has passed since last query"""
    if st.session_state.last_query_time:
        time_since = time.time() - st.session_state.last_query_time
        if time_since < 30:  # Minimum 30 seconds between queries
            return False, 30 - int(time_since)
    return True, 0

# Query input
query = st.text_area(
    "Enter your cloud optimization question:",
    placeholder="e.g., What are the top 5 cost waste areas in AWS?",
    height=100,
    help="Be specific to minimize token usage"
)

# Example queries
st.markdown("**💡 Example Queries (Token-Efficient):**")
col1, col2 = st.columns(2)
with col1:
    if st.button("📊 Cost Analysis", use_container_width=True):
        query = "What are the top 5 cost waste areas across all providers?"
with col2:
    if st.button("⚠️ Performance Risks", use_container_width=True):
        query = "Which resources have high CPU/memory utilization and need attention?"

# Action buttons
col1, col2, col3 = st.columns([2, 1, 1])
with col1:
    analyze_button = st.button("🚀 Analyze", type="primary", use_container_width=True)
with col2:
    if st.button("🔄 Clear", use_container_width=True):
        st.session_state.evaluation_results = None
        st.rerun()
with col3:
    pass

# -----------------------------
# Analysis Execution
# -----------------------------
if analyze_button:
    if not query.strip():
        st.warning("⚠️ Please enter a question first.")
    else:
        # Check rate limit
        can_proceed, wait_time = check_rate_limit()
        
        if not can_proceed:
            st.error(f"⏳ Please wait {wait_time} seconds to avoid rate limits")
            st.stop()
        
        # Progress tracking
        progress_placeholder = st.empty()
        
        with progress_placeholder.container():
            st.info("🤖 AI Agents are analyzing...")
            progress_bar = st.progress(0)
            status = st.empty()
        
        try:
            # Prepare ground truth for evaluation
            if enable_evaluation:
                status.text("Gathering ground truth data...")
                progress_bar.progress(10)
                
                ground_truth = {
                    "provider_summary": mcp.provider_summary(),
                    "underutilized_resources": mcp.underutilized_resources(),
                    "performance_risks": mcp.performance_risks(),
                    "cost_breakdown": mcp.cost_breakdown(),
                }
            
            # Execute crew
            status.text("Running agent analysis...")
            progress_bar.progress(40)
            
            result = crew.kickoff(inputs={"query": query})
            
            progress_bar.progress(90)
            status.text("Completing evaluation...")
            
            # Update last query time
            st.session_state.last_query_time = time.time()
            
            progress_bar.progress(100)
            status.text("✓ Complete!")
            time.sleep(0.5)
            
            # Clear progress
            progress_placeholder.empty()
            
            # Display success
            st.success("✅ Analysis Complete!")
            
            # -----------------------------
            # EVALUATION
            # -----------------------------
            if enable_evaluation:
                st.markdown("---")
                st.markdown("### 📊 Evaluation Results")
                
                with st.expander("🔍 View Detailed Evaluation", expanded=False):
                    eval_tabs = st.tabs(["Cost Agent", "Performance Agent", "Optimization Agent", "Overall"])
                    
                    result_text = str(result)
                    
                    # Evaluate agents
                    with eval_tabs[0]:
                        cost_eval = st.session_state.evaluator.evaluate_cost_agent(
                            response=result_text,
                            mcp_data=ground_truth,
                            query=query
                        )
                        
                        st.markdown(f"**Overall: {cost_eval['metrics']['overall_score']:.2f}/1.00**")
                        
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Accuracy", f"{cost_eval['metrics']['accuracy']:.2f}")
                        with col2:
                            st.metric("Completeness", f"{cost_eval['metrics']['completeness']:.2f}")
                        with col3:
                            status_icon = "✅" if cost_eval['passed'] else "⚠️"
                            st.metric("Status", status_icon)
                    
                    with eval_tabs[1]:
                        perf_eval = st.session_state.evaluator.evaluate_performance_agent(
                            response=result_text,
                            mcp_data=ground_truth,
                            query=query
                        )
                        
                        st.markdown(f"**Overall: {perf_eval['metrics']['overall_score']:.2f}/1.00**")
                        
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Accuracy", f"{perf_eval['metrics']['accuracy']:.2f}")
                        with col2:
                            st.metric("Safety", f"{perf_eval['metrics']['safety_score']:.2f}")
                        with col3:
                            status_icon = "✅" if perf_eval['passed'] else "⚠️"
                            st.metric("Status", status_icon)
                    
                    with eval_tabs[2]:
                        opt_eval = st.session_state.evaluator.evaluate_optimization_agent(
                            response=result_text,
                            cost_evaluation=cost_eval,
                            performance_evaluation=perf_eval,
                            query=query
                        )
                        
                        st.markdown(f"**Overall: {opt_eval['metrics']['overall_score']:.2f}/1.00**")
                        
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Balance", f"{opt_eval['metrics']['balance_score']:.2f}")
                        with col2:
                            st.metric("Actionability", f"{opt_eval['metrics']['actionability']:.2f}")
                        with col3:
                            status_icon = "✅" if opt_eval['passed'] else "⚠️"
                            st.metric("Status", status_icon)
                    
                    with eval_tabs[3]:
                        avg_score = (
                            cost_eval['metrics']['overall_score'] +
                            perf_eval['metrics']['overall_score'] +
                            opt_eval['metrics']['overall_score']
                        ) / 3
                        
                        st.markdown(f"### Overall: {avg_score:.2f}/1.00")
                        
                        comparison = pd.DataFrame({
                            "Agent": ["Cost", "Performance", "Optimization"],
                            "Score": [
                                cost_eval['metrics']['overall_score'],
                                perf_eval['metrics']['overall_score'],
                                opt_eval['metrics']['overall_score']
                            ],
                            "Status": [
                                "✅" if cost_eval['passed'] else "⚠️",
                                "✅" if perf_eval['passed'] else "⚠️",
                                "✅" if opt_eval['passed'] else "⚠️"
                            ]
                        })
                        st.dataframe(comparison, use_container_width=True, hide_index=True)
            
            # -----------------------------
            # Display Results
            # -----------------------------
            st.markdown("---")
            st.markdown("### 📋 Agent Response")
            
            with st.expander("📊 View Full Analysis", expanded=True):
                st.markdown(str(result))
            
            # Download
            st.download_button(
                label="📥 Download Report",
                data=str(result),
                file_name="finops_report.txt",
                mime="text/plain"
            )
            
        except Exception as e:
            progress_placeholder.empty()
            
            error_msg = str(e)
            
            # Check if rate limit error
            if "rate_limit_exceeded" in error_msg or "429" in error_msg:
                st.error("🚫 **Rate Limit Exceeded**")
                st.markdown("""
                <div class="rate-limit-warning">
                <h4>Groq Rate Limit Reached</h4>
                <p>You've hit the 100,000 tokens/day limit on the free tier.</p>
                
                <p><strong>Solutions:</strong></p>
                <ul>
                    <li>⏰ Wait 25-30 minutes and try again</li>
                    <li>📊 Use more specific queries to reduce token usage</li>
                    <li>💰 Upgrade to Groq's paid tier for higher limits</li>
                    <li>🔄 Switch to a different LLM provider</li>
                </ul>
                
                <p><strong>Next Steps:</strong></p>
                <ol>
                    <li>Note the time: The limit resets 24 hours after your first query</li>
                    <li>Come back in 30 minutes</li>
                    <li>Try a simpler query like "Top 5 cost issues in AWS"</li>
                </ol>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.error(f"❌ Error: {error_msg}")
            
            if show_debug:
                st.exception(e)

# -----------------------------
# Data Preview
# -----------------------------
if show_data:
    st.markdown("---")
    st.markdown("### 📊 Data Sample")
    st.dataframe(df.head(50), use_container_width=True)

# -----------------------------
# Footer
# -----------------------------
st.markdown("---")
st.markdown(f"""
<div style='text-align: center; color: #666;'>
    <p><strong>FinOps AI</strong> | MCP + CrewAI + Groq | Data: {source_type.upper()}</p>
</div>
""", unsafe_allow_html=True)