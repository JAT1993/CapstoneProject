                                                               Smart Manufacturing Assistant

**Overview**

The Smart Manufacturing Assistant is an AI-driven application designed to optimize manufacturing processes by leveraging real-time and historical data. It provides actionable insights into production efficiency, defect detection, maintenance predictions, and simulation of manufacturing scenarios, all through a user-friendly interface with natural language interaction.

**Key Features**
1. Anomaly and Defect Detection - Detect potential defects and bottlenecks in production processes using sensor data.
2. Downtime Simulation - Simulate the impact of machine or shift downtimes on production output.
3. Scenario Forecasting - Run "what-if" scenarios to identify bottlenecks, optimize throughput, and predict outcomes.
4. Natural Language Queries - Interact with the system using plain language (e.g., "What happens if machine M002 stops for 2 hours?").
5. Data-Driven Decision Making - Dynamic dashboards with actionable insights to optimize production and reduce costs.

**Technologies Used**
1. Frontend: Streamlit for interactive dashboards and user-friendly interfaces.
2. Backend: Python for processing data and simulating scenarios.
3. Machine Learning Models: Anomaly detection, defect prediction, and forecasting.
4. Language Models: OpenAI GPT or similar LLMs for processing natural language queries.
5. Data: Pandas and NumPy for handling and processing manufacturing data.

**Architecture Overview**
The architecture consists of:
1. User Interaction: Users interact with the system via Streamlit UI.
2. LLM-powered Agent: Processes user queries and works with different tools (defect analysis, simulation).
3. Defect Analysis Dashboard: Identifies anomalies and defects.
4. Simulation Engine: Predicts the impact of downtimes and scenarios.
5. Output: Provides adjustments, summaries, and actionable insights based on user-defined inputs.
