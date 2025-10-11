import streamlit as st
from src.agent.agent_core import Agent
import pandas as pd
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
# Custom CSS for Styling
# -----------------------------
st.markdown("""
    <style>
        /* Unified Main Header Styling */
        .main-header {
            font-size: 3rem;
            font-weight: 700;
            text-align: center;
            background-color: #4CAF50;
            color: white;
            padding: 15px;
            border-radius: 10px;
            margin-bottom: 20px;
        }

        /* Sidebar Styling */
        [data-testid="stSidebar"] {
            background-color: #f8f9fa;
            padding: 10px;
        }

        /* Generic Section Headers */
        h3, h4 {
            color: #003399;
        }

        /* Buttons */
        .stButton > button {
            width: 100%;
            color: white;
            background-color: #007BFF;
            border-radius: 12px;
            padding: 10px;
        }

        /* Warnings and Success Messages */
        .stAlert {
            border-radius: 12px;
        }

        /* Tabs Styling */
        .stTabs [data-baseweb="tab"] {
            border-radius: 5px;
            padding: 10px;
        }
        .stTabs [aria-selected="true"] {
            background-color: #4CAF50;
            color: white;
        }
    </style>
""", unsafe_allow_html=True)

# -----------------------------
# Initialize Agent
# -----------------------------
if "agent" not in st.session_state:
    st.session_state.agent = Agent()
agent = st.session_state.agent

# -----------------------------
# Unified Main Header
# -----------------------------
st.markdown('<div class="main-header">🤖 Smart Manufacturing Assistant</div>', unsafe_allow_html=True)

# -----------------------------
# Sidebar Navigation
# -----------------------------
sidebar_options = st.sidebar.radio(
    "Navigate Sections",
    ("Query", "Anomaly", "Simulation Query"),
    index=0
)

# -----------------------------
# File Uploader (for Anomaly Section)
# -----------------------------
if sidebar_options == "Anomaly":
    st.markdown("### 📂 Upload File for Analysis")
    uploaded_file = st.file_uploader(
        "Drag and drop a file, or click to select",
        type=["csv"],
        key="shared_uploader"
    )
    st.markdown("---")  # Divider for better structure

# =============================
# Sidebar Option: Query
# =============================
if sidebar_options == "Query":
    st.markdown("### 💬 Query Dashboard")
    question = st.text_input(
        "Enter your query below:",
        placeholder="e.g., What are the common issues in the testing stage?"
    )

    if st.button("💡 Get Insight"):
        if question.strip():
            with st.spinner("🤖 Processing your question..."):
                try:
                    response = agent.ask(question)
                    st.markdown("#### 💡 Answer:")
                    st.success(response["output"])
                except Exception as e:
                    st.error(f"❌ Error: {e}")

# =============================
# Sidebar Option: Anomaly
# =============================
elif sidebar_options == "Anomaly":
    st.markdown("### 📊 Anomaly Detection Dashboard")

    # Ensure file is uploaded
    if not uploaded_file:
        st.warning("⚠️ Please upload a file to begin anomaly analysis.")
    else:
        # Tabs for anomaly analyses
        anomaly_tabs = st.tabs(["Anomaly Analysis", "Defect Drift", "Production Efficiency"])

        # ----- Tab 1: Anomaly Detection -----
        with anomaly_tabs[0]:
            st.markdown("#### 🛠 Anomaly Analysis")
            temp_threshold = st.slider("Temperature Threshold (°C):", 0, 100, 50)
            vibration_threshold = st.number_input(
                "Vibration Threshold (mm/s):",
                min_value=0.001, max_value=0.01, value=0.005, step=0.001, format="%.3f"
            )
            if st.button("⚙️ Analyze Anomaly", key="analyze_anomaly"):
                try:
                    with st.spinner("🧐 Analyzing data..."):
                        df = pd.read_csv(uploaded_file, sep=",")
                        results_json = agent.predictive_maintainance(
                            df, temp_threshold=temp_threshold, vibration_threshold=vibration_threshold
                        )
                    st.success("🔍 Analysis Complete!")
                    st.write(results_json["output"])
                except Exception as e:
                    st.error(f"❌ Error processing data: {e}")

        # ----- Tab 2: Defect Drift -----
        with anomaly_tabs[1]:
            st.markdown("#### 🛠 Detect Drift Analysis")
            # data = pd.read_csv(uploaded_file, sep=",")
            available_columns = ["sensor_1_temp","sensor_2_vibration","timestamp"]
            # feature = st.text_input("Enter the feature (column) to analyze drift:")
            feature = st.selectbox(
                "Select the feature (column) to analyze drift:",
                options=available_columns,
                key="feature_select"
            )
            if feature and st.button("⚙️ Analyze Drift", key="analyze_drift"):
                try:
                    with st.spinner("🧐 Analyzing data..."):
                        data = pd.read_csv(uploaded_file, sep=",")
                        # st.write(data)
                        results_json = agent.sensor_drift(data, feature)
                        st.markdown("### 📈 Feature Drift Visualization")
                        fig, ax = plt.subplots(figsize=(12, 6))
                        # ax.plot(data['timestamp'], data[feature], label=f"Raw {feature}", color='blue', alpha=0.7)
                        # ax.plot(data['timestamp'], data['rolling_mean'], label=f"Rolling Mean ({WINDOW})",color='orange', linestyle='--')
                        # ax.axhline(long_term_mean, color='green', linestyle=':',label=f"Long-Term Mean ({round(long_term_mean, 2)})")

                    st.success("🔍 Analysis Complete!")
                    st.write(results_json["output"])
                except Exception as e:
                    st.error(f"❌ Error processing data: {e}")

        # ----- Tab 3: Production Efficiency -----
        with anomaly_tabs[2]:
            st.markdown("#### 🛠 Production Efficiency Analysis")
            if st.button("⚙️ Analyze Efficiency", key="analyze_efficiency"):
                try:
                    with st.spinner("🧐 Analyzing data..."):
                        data = pd.read_csv(uploaded_file, sep=",")
                        results_json = agent.bottlenecks(data)
                    st.success("🔍 Analysis Complete!")
                    st.write(results_json["output"])
                except Exception as e:
                    st.error(f"❌ Error processing data: {e}")

# =============================
# Sidebar Option: Simulation Query
# =============================
elif sidebar_options == "Simulation Query":
    st.markdown("### 🚀 Simulation Query Dashboard")
    simulation_text = st.text_area(
        "📝 Provide your simulation details below:",
        height=150,
        placeholder="e.g., Simulate 1-hour downtime for machine M001."
    )

    if st.button("🚀 Run Simulation"):
        if simulation_text.strip():
            with st.spinner("🔄 Running simulation..."):
                try:
                    response = agent.simulation(simulation_text)
                    st.success("🎉 Simulation Complete!")
                    st.markdown("#### 🌟 Simulation Results")
                    st.write(response["output"])
                except Exception as e:
                    st.error(f"❌ Error running the simulation: {e}")