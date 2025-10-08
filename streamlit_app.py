import streamlit as st
from src.agent.agent_core import Agent
import pandas as pd
from io import StringIO
import matplotlib.pyplot as plt

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="🤖 Smart Manufacturing Assistant",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------
# Custom CSS for Fixed Page Title
# -----------------------------
st.markdown(
    """
    <style>
        /* Gradient Background */
        [data-testid="stAppViewContainer"] {
            background: linear-gradient(to bottom right, #e6f7ff, #ffffff);  /* Light blue to white gradient */
            padding: 10px;
        }

        /* Sidebar Styling */
        [data-testid="stSidebar"] {
            background-color: #f0f2f5;
        }

        /* Fixed Page Title Styling */
        .fixed-title {
            position: sticky;
            top: 0;
            z-index: 10;
            background-color: #f8f9fa;
            padding: 10px;
            border-bottom: 2px solid #dee2e6;
            font-size: 2.8rem;
            font-family: 'Arial Black', sans-serif;
            color: #4caf50;
            text-align: center;
        }

        /* Divider Line */
        hr {
            color: #dee2e6;
            border-width: 2px;
        }

        /* Tab Styling */
        .stTabs [data-baseweb="tab"] {
            background-color: #f7faff;
            border-radius: 8px;
            margin-right: 5px;
            padding: 12px;
            font-weight: bold;
            font-size: 1rem;
            color: #004488;
        }
        .stTabs [aria-selected="true"] {
            background-color: #007acc;
            color: white;
        }

        /* Button Styling */
        button {
            background: #007acc !important;
            color: white !important;
            border-radius: 8px !important;
        }

        /* Subheader Styling */
        h2, h3, h4 {
            color: #003399;
            font-family: 'Verdana', sans-serif;
        }

        /* Error & Success Messages */
        .stAlert {
            border-radius: 10px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------
# Application Title
# -----------------------------
st.markdown('<div class="fixed-title">🤖 Smart Manufacturing Assistant</div>', unsafe_allow_html=True)

st.markdown("<hr>", unsafe_allow_html=True)  # Horizontal line for a clean section break

# -----------------------------
# Initialize Agent
# -----------------------------
if "agent" not in st.session_state:
    st.session_state.agent = Agent()
agent = st.session_state.agent

# -----------------------------
# Tabs
# -----------------------------
(tab1, tab2) = st.tabs([
    "💬 User Query",
    "📊 Simulation Query"
])

# =============================
# TAB 1: Q&A and Maintenance
# =============================
with tab1:
    col1, col2 = st.columns([1, 1])

    # -- Left Panel: Chat and Question Answering
    with col1:
        st.markdown("### 💬 Inquire About Machine Logs e.g. Defects or Maintenance")
        question = st.text_input(
            "Type your question below:",
            placeholder="e.g., What are the common issues in testing stage?"
        )

        st.markdown("""
        <style>
        .stButton > button {
            width: 100%;
            padding: 10px;
            background-color: #28a745;
            color: white;
            font-size: 1rem;
            border-radius: 10px;
        }
        </style>
        """, unsafe_allow_html=True)

        if st.button("💡 Get Insight"):
            if question.strip():
                with st.spinner("🤖 Processing your question..."):
                    try:
                        response = agent.ask(question)
                        st.markdown("#### 💡 Answer:")
                        st.success(response)
                    except Exception as e:
                        st.error(f"❌ Error: {e}")

    # -- Right Panel: File Upload and Defect Analysis
    with col2:
        st.markdown("### 🛠 Defect Analysis Dashboard")
        uploaded_file = st.file_uploader("📂 Upload machine state (CSV):", type=["csv"])

        if uploaded_file and st.button("⚙️ Analyze Defects"):
            try:
                with st.spinner("🧐 Analyzing defect data..."):
                    uploaded_file.seek(0)
                    df = pd.read_csv(uploaded_file, sep=",")
                    results_json = agent.predictive_maintainance(df)
                st.success("🔍 Analysis Complete!")
                st.write(results_json["output"])  # Display results as JSON
            except Exception as e:
                st.error(f"❌ Error processing data: {e}")

# =============================
# TAB 2: Simulation
# =============================
with tab2:
    st.markdown("### 📊 Simulate Production Scenarios")
    st.markdown("""
        Simulate production scenarios by providing detailed inputs to generate actionable insights.
    """, unsafe_allow_html=True)

    simulation_text = st.text_area(
        "📝 Provide your simulation details below:",
        height=120,
        placeholder="e.g., write query by providing keywords like 1 hour downtime, machine M001."
    )

    if st.button("🚀 Run Simulation"):
        if simulation_text.strip():
            with st.spinner("🔄 Running simulation..."):
                try:
                    response = agent.simulation(simulation_text)
                    # df = pd.read_csv(StringIO(response))
                    st.success("🎉 Simulation Complete!")
                    st.markdown("### 🌟 Simulation Results")
                    st.write(response["output"])
                    # st.dataframe(df, use_container_width=True,width="stretch")
                except Exception as e:
                    st.error(f"❌ Error processing simulation. Provide query in correct format: {e}")