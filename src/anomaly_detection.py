import json

import pandas as pd
from typing import Dict, Any, List
from langchain.tools import tool

# --- 1. RAG/Vector Store Simulation (Context Retrieval) ---

CONTEXT = {
    "defect": "Defect detection focuses on the 'defect_flag' column. If 1, a defect occurred. Context: High-tech products require zero defects.",
    "sensor": "Sensor anomalies relate to 'sensor_1_temp' and 'sensor_2_vibration'. Anomalies are detected using the Interquartile Range (IQR) method.",
    "bottleneck": "Bottlenecks relate to 'production_stage' and 'output_qty'. A bottleneck is suspected if a stage has low output relative to others.",
    "predictive_maintenance": "Predictive maintenance requires analyzing sensor trends (e.g., rising temperature or vibration over time) to forecast failure."
}

# Note: CSV filepath variables are kept for context but not used internally by the functions below.
csv_filepath = 'data/manufacturing_production_data.csv'


def retrieve_context(query: str) -> str:
    """Simulates RAG (Retrieval Augmented Generation) by finding context based on keywords."""
    for key, value in CONTEXT.items():
        if key in query.lower():
            return f"Retrieved Knowledge: {value}"
    return "Retrieved Knowledge: General manufacturing context applied."


# --- 2. Specialized Anomaly Detection Tool Functions (Bodies remain the same) ---
def analyze_defect_correlation(df: pd.DataFrame, rag_context: str) -> str: # Changed return type to str
    """
    TOOL: Predictive Quality/Defect Root Cause. Finds the largest sensor deviation
    for recorded defects to suggest a contributing factor.
    """
    print("34")
    defects = df[df['defect_flag'] == 1]

    if defects.empty:
        result = {
            "analysis_type": "Defect Correlation Analysis",
            "rag_context_used": rag_context,
            "anomalies": [],
            "summary": "No recorded defects found (defect_flag = 1). Root cause analysis is not applicable."
        }
        return json.dumps(result) # Return JSON string

    defect_record = defects.iloc[0]  # Take the first recorded defect for analysis

    # Calculate means to find deviation from normal operation
    mean_temp = df['sensor_1_temp'].mean()
    mean_vibration = df['sensor_2_vibration'].mean()

    temp_deviation = abs(defect_record['sensor_1_temp'] - mean_temp)
    vibration_deviation = abs(defect_record['sensor_2_vibration'] - mean_vibration)

    contributing_factor = "sensor_1_temp" if temp_deviation > vibration_deviation else "sensor_2_vibration"
    deviation_value = temp_deviation if temp_deviation > vibration_deviation else vibration_deviation

    anomalies_list = [{
        "timestamp": str(defect_record['timestamp']),
        "machine_id": defect_record['machine_id'],
        "type": "Primary Defect",
        "context": f"Defect recorded at {defect_record['timestamp']}. Investigating sensor deviations from normal."
    }]

    anomalies_list.append({
        "type": "Contributing Factor",
        "factor": contributing_factor,
        "deviation": f"{round(deviation_value, 4)} units from mean",
        "confidence": 0.95,
        "context": f"The {contributing_factor} showed the largest deviation ({round(deviation_value, 4)}) around the defect time."
    })

    result = {
        "analysis_type": "Defect Correlation Analysis",
        "rag_context_used": rag_context,
        "anomalies": anomalies_list,
        "summary": "Root cause analysis suggests the largest immediate factor was the sensor deviation."
    }
    return json.dumps(result)

@tool
def detect_sensor_drift(data, feature):
    """
    TOOL: Predictive Maintenance/Sensor Drift. Detects gradual changes
    by comparing short-term rolling mean to the long-term historical mean.
    """
    df = pd.DataFrame(data)
    df = df.copy()
    rag_context = "Detect Sensor Drift Context"
    if feature not in df.columns:
        return {
            "analysis_type": "Sensor Drift Detection",
            "rag_context_used": rag_context,
            "anomalies": [],
            "summary": f"Feature '{feature}' not found in data. Cannot perform drift analysis."
        }

    # Time-series analysis requires sorting by timestamp
    df = df.sort_values('timestamp')

    # Calculate rolling and long-term means
    WINDOW = 2  # Small window due to limited sample data
    df['rolling_mean'] = df[feature].rolling(window=WINDOW).mean()
    long_term_mean = df[feature].mean()

    # Flag if rolling mean deviates by more than 5% of the long-term mean
    drift_threshold = long_term_mean * 0.05
    print(f"Long-term mean: {round(long_term_mean, 4)}")
    print(f"Drift threshold: +/-{round(drift_threshold, 4)}")

    drift_anomalies = df[abs(df['rolling_mean'] - long_term_mean) > drift_threshold].dropna(subset=['rolling_mean'])

    anomalies_list = []
    if not drift_anomalies.empty:
        for _, row in drift_anomalies.iterrows():
            anomalies_list.append({
                "type": "Sensor Drift",
                "machine_id": row['machine_id'],
                "timestamp": str(row['timestamp']),
                "context": f"Rolling mean is {round(row['rolling_mean'], 4)}, exceeding drift threshold of +/-{round(drift_threshold, 4)}.",
                "value": round(row[feature], 4)
            })

    return {
        "analysis_type": "Sensor Drift Detection",
        "rag_context_used": rag_context,
        "anomalies": anomalies_list,
        "summary": f"Drift analysis for {feature} complete. Drift anomaly is {drift_anomalies}. Found {len(anomalies_list)} persistent deviations from the mean of {round(long_term_mean, 4)}."
    }

@tool
def diagnose_production_variability(data):
    """
    TOOL: Production Efficiency/Bottlenecks. Identifies the lowest performing
    stage and drills down to find the root cause (machine/operator/shift) of variability.
    """
    df = pd.DataFrame(data)
    overall_mean = df['output_qty'].mean()
    stage_output = df.groupby('production_stage')['output_qty'].mean().reset_index()
    rag_context = retrieve_context('bottleneck')

    if stage_output.empty:
        return {
            "analysis_type": "Production Variability Diagnosis",
            "rag_context_used": rag_context,
            "anomalies": [],
            "summary": "No production data available for analysis."
        }

    bottleneck_stage = stage_output.loc[stage_output['output_qty'].idxmin()]

    # Check if the lowest stage is significantly below average (20% threshold)
    if bottleneck_stage['output_qty'] >= overall_mean * 0.8:
        return {
            "analysis_type": "Production Variability Diagnosis",
            "rag_context_used": rag_context,
            "anomalies": [],
            "summary": f"No significant stage bottleneck detected. Lowest stage ('{bottleneck_stage['production_stage']}') is near the overall average ({round(overall_mean, 2)} units)."
        }

    target_stage = bottleneck_stage['production_stage']
    df_stage = df[df['production_stage'] == target_stage]

    # --- Drill Down for Root Cause ---

    # Calculate Standard Deviation of mean output across different grouping factors
    variances = {
        'machine_id': df_stage.groupby('machine_id')['output_qty'].mean().std(),
        'operator_id': df_stage.groupby('operator_id')['output_qty'].mean().std(),
        'shift': df_stage.groupby('shift')['output_qty'].mean().std()
    }

    root_cause_factor = max(variances, key=variances.get)

    # Identify the lowest performer within the root cause factor
    lowest_performer_group = df_stage.groupby(root_cause_factor)['output_qty'].mean()
    lowest_performer_id = lowest_performer_group.idxmin()
    lowest_output = lowest_performer_group.min()

    anomalies_list = [{
        "type": "Stage Bottleneck Identified",
        "stage": target_stage,
        "average_output": round(bottleneck_stage['output_qty'], 2),
        "context": f"Output is low. Drilling down identified **{root_cause_factor}** as the largest source of variability (StdDev: {round(variances[root_cause_factor], 2)})."
    },
        {
            "type": "Lowest Performer",
            "factor": root_cause_factor,
            "id": lowest_performer_id,
            "output": round(lowest_output, 2),
            "context": f"Lowest performing {root_cause_factor} within '{target_stage}' is {lowest_performer_id} with only {round(lowest_output, 2)} units."
        }]

    return {
        "analysis_type": "Production Variability Diagnosis",
        "rag_context_used": rag_context,
        "anomalies": anomalies_list,
        "summary": f"Bottleneck root cause diagnosis for '{target_stage}' complete."
    }


# --- 3. Main Dispatcher Tool for Agent Integration (Updated Signature) ---
# @tool
# def detector(df):
#     """
#     Main tool interface for the agent. Reads the CSV file, extracts the top 'n'
#     rows using df.head(n), and runs a **Defect Correlation Analysis** on the limited
#     data set.
#     """
#
#     try:
#         # Load the DataFrame from the provided file path
#         # Read the entire file first to ensure correct timestamp parsing and defect filtering
#         n=5
#         # df = pd.read_csv(csv_filepath)
#
#         # Ensure 'timestamp' column is in datetime format for time series tools
#         if 'timestamp' in df.columns:
#             df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
#             df = df.dropna(subset=['timestamp'])  # Remove rows where timestamp parsing failed
#
#         # Apply the 'n' row limit by taking the head of the DataFrame
#         df_limited = df.head(n)
#
#     except FileNotFoundError:
#         return {
#             "error": f"File Not Found Error: The CSV file path '{csv_filepath}' is invalid.",
#             "rag_context_used": "N/A"
#         }
#     except Exception as e:
#         return {
#             "error": f"Data Loading Error: Could not read or process the CSV file. Ensure it is correctly formatted. Details: {str(e)}",
#             "rag_context_used": "N/A"
#         }
#
#     # 1. RAG Retrieval - Using a fixed intent for context
#     # We hardcode the query to 'defect' since the dispatch logic is removed.
#     rag_context = retrieve_context('defect')
#
#     # 2. Analysis Execution
#     # Defaulting to Defect Correlation Analysis on the limited data set.
#     return analyze_defect_correlation(df_limited, rag_context)

@tool
def detector(df):
    """
    Main tool interface for the agent. Reads the CSV file from 'csv_filepath',
    extracts the top 'n' rows, and runs a **Defect Correlation Analysis** on the
    limited data set. Returns a JSON string.
    """
    try:
        # df = pd.read_csv(csv_filepath)
        # Ensure 'timestamp' is in datetime format if present
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
            df = df.dropna(subset=['timestamp'])

        # Limit to the top 'n' rows
        df_limited = df.head(5)
        df_limited.show()

    except FileNotFoundError:
        return json.dumps({"error": f"File Not Found Error: The CSV file path '{csv_filepath}' is invalid.",
                           "rag_context_used": "N/A"})
    except Exception as e:
        return json.dumps({"error": f"Data Processing Error: Could not process the DataFrame. Details: {str(e)}",
                           "rag_context_used": "N/A"})

    rag_context = retrieve_context('defect')

    # analyze_defect_correlation now returns a JSON string directly
    return analyze_defect_correlation(df_limited, rag_context)


def recommend_throughput_increase(diagnosis_result: Dict[str, Any]) -> str:
    """
    Internal function: Generates a natural language recommendation based on the
    root cause analysis result.
    """

    summary = diagnosis_result.get("summary", "Analysis incomplete.")
    if "No significant stage bottleneck detected" in summary:
        return "Recommendation: Production is currently stable. Focus on proactive maintenance and process monitoring."

    root_cause = diagnosis_result.get("root_cause_factor")
    performer_id = diagnosis_result.get("lowest_performer_id")
    stage = diagnosis_result.get("target_stage")

    if root_cause and performer_id and stage:
        if root_cause == 'operator_id':
            return f"Recommendation: Operator **{performer_id}** is the largest source of variability in the '{stage}' stage. Provide targeted training or re-evaluate staffing/process for this operator."
        elif root_cause == 'machine_id':
            return f"Recommendation: Machine **{performer_id}** is the primary bottleneck in the '{stage}' stage. Schedule immediate **predictive maintenance** or recalibration for this machine."
        elif root_cause == 'shift':
            return f"Recommendation: Shift **{performer_id}** shows the highest variability in the '{stage}' stage. Investigate procedural differences or staffing issues unique to this shift."

    return "Recommendation: Bottleneck detected, but specific root cause details are missing for a targeted action."


@tool
def bottleneck_analyzer(n: int, csv_filepath: str) -> Dict[str, Any]:
    """
    Analyzes the top 'n' rows of production data to identify bottlenecks, drill down
    to find the root cause (machine, operator, or shift), and provide an actionable recommendation.
    """
    try:
        df = pd.read_csv(csv_filepath)
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
            df = df.dropna(subset=['timestamp'])

        df_limited = df.head(n)

    except FileNotFoundError:
        return {"error": f"File Not Found Error: The CSV file path '{csv_filepath}' is invalid.",
                "rag_context_used": "N/A"}
    except Exception as e:
        return {"error": f"Data Loading Error: Could not read or process the CSV file. Details: {str(e)}",
                "rag_context_used": "N/A"}

    rag_context = retrieve_context('bottleneck')

    # Step 1: Diagnose the variability and find the root cause
    diagnosis_result = diagnose_production_variability(df_limited, rag_context)

    # Step 2: Generate the recommendation
    recommendation = recommend_throughput_increase(diagnosis_result)

    # Combine results for a comprehensive report
    diagnosis_result['recommendation'] = recommendation
    diagnosis_result['analysis_type'] = "Bottleneck Root Cause and Recommendation"

    return diagnosis_result

@tool
def detect_anomalies(data_dict, temp_threshold, vibration_threshold):
    """
    Detect anomalies in the given dictionary based on thresholds for sensor_1_temp
    and sensor_2_vibration.

    Args:
        data_dict (dict): The input dictionary with machine data. Each key represents
                          an identifier (e.g., row index or unique ID) and each value
                          is a dictionary of column values.
        temp_threshold (float): Threshold for sensor_1_temp (e.g., temperatures above the threshold are anomalies).
        vibration_threshold (float): Threshold for sensor_2_vibration (e.g., vibrations above the threshold are anomalies).

    Returns:
        pd.DataFrame: DataFrame containing detected anomalies with reasons.
    """
    anomalies = []

    # Iterate through each row (value) in the dictionary
    for row in data_dict.values():
        reasons = []

        # Check for temperature anomaly
        if row['sensor_1_temp'] > temp_threshold:
            reasons.append("High temperature")

        # Check for vibration anomaly
        if row['sensor_2_vibration'] > vibration_threshold:
            reasons.append("High vibration")

        # If any anomalies are detected, add them to the list
        if reasons:
            anomalies.append({
                "timestamp": row['timestamp'],
                "machine_id": row['machine_id'],
                "sensor_1_temp": row['sensor_1_temp'],
                "sensor_2_vibration": row['sensor_2_vibration'],
                "anomaly_reasons": reasons
            })

    # Convert anomalies list to DataFrame
    anomalies_df = pd.DataFrame(anomalies)
    # Sort anomalies_df by sensor_1_temp and sensor_2_vibration in descending order
    sorted_anomalies_df = anomalies_df.sort_values(
        by=["sensor_1_temp", "sensor_2_vibration"],  # Columns to sort by
        ascending=[False, False]  # False for descending order
    )

    return sorted_anomalies_df