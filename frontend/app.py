
import sys
import json
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import requests

# ==================================================
# 1. PATHS AND CONFIGURATION
# ==================================================

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from backend.database import SessionLocal, PredictionHistory

METRICS_PATH = ROOT_DIR / "ml" / "saved_model" / "metrics.json"
API_URL = "http://127.0.0.1:8000"

# Load model evaluation metrics
with open(METRICS_PATH, "r") as file:
    model_metrics = json.load(file)

best_model = model_metrics["best_model"]

# Streamlit configuration
st.set_page_config(
    page_title="RoboPulse | Industrial Intelligence",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Initialize session state
if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None


# ==================================================
# 2. THEME AND STYLING
# ==================================================

st.markdown("""
<style>

.stApp {
    background: #0B1120;
    color: #E5E7EB;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

[data-testid="stMetric"] {
    background: #151F32;
    border: 1px solid #26354D;
    padding: 18px;
    border-radius: 12px;
}

[data-testid="stMetricValue"] {
    color: #F8FAFC;
}

h1, h2, h3 {
    color: #F8FAFC;
}

p, label {
    color: #CBD5E1;
}

section[data-testid="stSidebar"] {
    background: #101A2B;
    border-right: 1px solid #26354D;
}

div.stButton > button {
    border-radius: 8px;
    font-weight: 600;
    min-height: 42px;
}

hr {
    border-color: #26354D;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. DATABASE FUNCTIONS
# ==================================================

def get_prediction_history():

    db = SessionLocal()

    try:
        records = (
            db.query(PredictionHistory)
            .order_by(PredictionHistory.created_at.desc())
            .all()
        )

        data = [
            {
                "ID": r.id,
                "Machine Type": r.machine_type,
                "Air Temperature (K)": r.air_temperature,
                "Process Temperature (K)": r.process_temperature,
                "Rotational Speed (rpm)": r.rotational_speed,
                "Torque (Nm)": r.torque,
                "Tool Wear (min)": r.tool_wear,
                "Status": r.status,
                "Failure Probability": r.failure_probability,
                "Timestamp": r.created_at,
            }
            for r in records
        ]

        columns = [
            "ID",
            "Machine Type",
            "Air Temperature (K)",
            "Process Temperature (K)",
            "Rotational Speed (rpm)",
            "Torque (Nm)",
            "Tool Wear (min)",
            "Status",
            "Failure Probability",
            "Timestamp",
        ]

        return pd.DataFrame(data, columns=columns)

    finally:
        db.close()


# ==================================================
# 4. SIDEBAR NAVIGATION
# ==================================================

st.sidebar.markdown("# 🤖 RoboPulse")

st.sidebar.caption("INDUSTRIAL INTELLIGENCE PLATFORM")

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Machine Monitoring",
        "Prediction History",
        "Model Performance",
        "Analytics",
    ],
)

st.sidebar.divider()


# ==================================================
# 5. LIVE SYSTEM STATUS
# ==================================================

st.sidebar.markdown("### SYSTEM STATUS")

try:

    health_response = requests.get(
        f"{API_URL}/health",
        timeout=3,
    )

    health_response.raise_for_status()

    health_data = health_response.json()

    if (
        health_data.get("status") == "healthy"
        and health_data.get("model_loaded") is True
    ):

        st.sidebar.success("API Online")
        st.sidebar.caption("ML Model: Loaded")

        if health_data.get("database") == "connected":
            st.sidebar.caption("Database: Connected")
        else:
            st.sidebar.warning("Database: Check required")

    else:
        st.sidebar.warning("API Degraded")

except requests.exceptions.RequestException:

    st.sidebar.error("API Offline")
    st.sidebar.caption("Start the FastAPI server.")

except ValueError:

    st.sidebar.error("Invalid API health response")


st.sidebar.divider()

st.sidebar.markdown("### TECHNOLOGY STACK")

st.sidebar.markdown("""
- Machine Learning
- Random Forest
- FastAPI
- SQLite
- Streamlit
- Plotly
""")

st.sidebar.divider()

if st.sidebar.button(
    "🔄 Refresh Dashboard",
    use_container_width=True,
):
    st.rerun()

st.sidebar.caption("Dataset: UCI AI4I 2020")
st.sidebar.caption("Synthetic industrial dataset")


# ==================================================
# 6. LOAD PREDICTION DATA
# ==================================================

try:

    df = get_prediction_history()

except Exception as error:

    st.error(f"Unable to load prediction history: {error}")

    df = pd.DataFrame(
        columns=[
            "ID",
            "Machine Type",
            "Air Temperature (K)",
            "Process Temperature (K)",
            "Rotational Speed (rpm)",
            "Torque (Nm)",
            "Tool Wear (min)",
            "Status",
            "Failure Probability",
            "Timestamp",
        ]
    )


total_predictions = len(df)

normal_count = int(
    (df["Status"] == "Normal").sum()
)

failure_count = int(
    (df["Status"] == "Potential Failure").sum()
)

avg_probability = (
    df["Failure Probability"].mean() * 100
    if not df.empty else 0
)


# ==================================================
# 7. OVERVIEW
# ==================================================

if page == "Overview":

    st.title("Industrial Monitoring Overview")

    st.caption(
        "Predictive maintenance intelligence and machine health monitoring"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Predictions",
        total_predictions,
    )

    col2.metric(
        "Normal Predictions",
        normal_count,
    )

    col3.metric(
        "Potential Failures",
        failure_count,
    )

    col4.metric(
        "Average Failure Probability",
        f"{avg_probability:.2f}%",
    )

    st.divider()

    left, right = st.columns([1.5, 1])

    with left:

        st.subheader("Recent Machine Activity")

        if not df.empty:

            st.dataframe(
                df.head(8),
                use_container_width=True,
                hide_index=True,
            )

        else:

            st.info("No machine predictions available yet.")

    with right:

        st.subheader("Prediction Distribution")

        if not df.empty:

            counts = df["Status"].value_counts()

            fig = px.pie(
                values=counts.values,
                names=counts.index,
                hole=0.65,
                color_discrete_sequence=[
                    "#16A34A",
                    "#EF4444",
                ],
            )

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(
                    t=20,
                    b=20,
                    l=10,
                    r=10,
                ),
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

        else:

            st.info(
                "Generate predictions to view distribution."
            )

    st.divider()

    st.subheader("Selected ML Model")

    m1, m2, m3 = st.columns(3)

    m1.metric(
        "Model",
        best_model["model"],
    )

    m2.metric(
        "Test Accuracy",
        f"{best_model['accuracy'] * 100:.2f}%",
    )

    m3.metric(
        "Test F1-score",
        f"{best_model['f1_score'] * 100:.2f}%",
    )

    st.caption(
        "Evaluation metrics are measured on the held-out test dataset, "
        "not on live dashboard predictions."
    )


# ==================================================
# 8. MACHINE MONITORING
# ==================================================

elif page == "Machine Monitoring":

    st.title("Machine Monitoring")

    st.caption(
        "Submit sensor readings for an ML-based prediction."
    )

    st.info(
        "This MVP uses the UCI AI4I 2020 synthetic industrial dataset. "
        "It does not connect to physical robot sensors."
    )

    st.subheader("Machine Sensor Parameters")

    machine_type = st.selectbox(
        "Machine Type",
        ["L", "M", "H"],
        index=1,
    )

    col1, col2 = st.columns(2)

    with col1:

        air_temperature = st.number_input(
            "Air Temperature (K)",
            min_value=250.0,
            max_value=350.0,
            value=300.0,
        )

        rotational_speed = st.number_input(
            "Rotational Speed (rpm)",
            min_value=1.0,
            max_value=10000.0,
            value=1500.0,
        )

        tool_wear = st.number_input(
            "Tool Wear (minutes)",
            min_value=0.0,
            max_value=500.0,
            value=120.0,
        )

    with col2:

        process_temperature = st.number_input(
            "Process Temperature (K)",
            min_value=250.0,
            max_value=400.0,
            value=310.0,
        )

        torque = st.number_input(
            "Torque (Nm)",
            min_value=0.0,
            max_value=200.0,
            value=45.0,
        )

    st.divider()

    if st.button(
        "🚀 Generate Prediction",
        type="primary",
        use_container_width=True,
    ):

        payload = {
            "machine_type": machine_type,
            "air_temperature": air_temperature,
            "process_temperature": process_temperature,
            "rotational_speed": rotational_speed,
            "torque": torque,
            "tool_wear": tool_wear,
        }

        try:

            with st.spinner("Analyzing machine sensor readings..."):

                response = requests.post(
                    f"{API_URL}/predict",
                    json=payload,
                    timeout=10,
                )

                response.raise_for_status()

                result = response.json()

                st.session_state.last_prediction = result

        except requests.exceptions.RequestException as error:

            st.error(
                f"Prediction request failed: {error}"
            )

        except (ValueError, KeyError) as error:

            st.error(
                f"Invalid prediction response: {error}"
            )

    # Display the latest prediction
    result = st.session_state.last_prediction

    if result is not None:

        st.divider()

        st.subheader("Prediction Result")

        if result["prediction"] == 1:

            st.error(
                "POTENTIAL MACHINE FAILURE DETECTED",
                icon="🚨",
            )

            st.warning(
                "The model has detected an elevated failure risk. "
                "Review the sensor readings and investigate the machine."
            )

        else:

            st.success(
                "MACHINE STATUS: NORMAL",
                icon="✅",
            )

        r1, r2, r3 = st.columns(3)

        r1.metric(
            "Failure Probability",
            f"{result['failure_probability'] * 100:.2f}%",
        )

        r2.metric(
            "Decision Threshold",
            f"{result['threshold'] * 100:.2f}%",
        )

        r3.metric(
            "Prediction ID",
            result["history_id"],
        )

        st.caption(
            "Prediction saved successfully to the RoboPulse database."
        )

        st.caption(
            f"Model used: {result['model']}"
        )

        st.caption(
            "This is an experimental prediction, not a confirmed "
            "diagnosis of physical machine condition."
        )


# ==================================================
# 9. PREDICTION HISTORY
# ==================================================

elif page == "Prediction History":

    st.title("Prediction History")

    st.caption(
        "Historical machine prediction records from SQLite."
    )

    if not df.empty:

        search = st.text_input(
            "Search by machine type or status",
        )

        filtered_df = df.copy()

        if search:

            filtered_df = filtered_df[
                filtered_df["Machine Type"].str.contains(
                    search,
                    case=False,
                    na=False,
                )
                |
                filtered_df["Status"].str.contains(
                    search,
                    case=False,
                    na=False,
                )
            ]

        st.dataframe(
            filtered_df,
            use_container_width=True,
            hide_index=True,
        )

        st.caption(
            f"Showing {len(filtered_df)} of {total_predictions} records."
        )

        csv_data = filtered_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "⬇️ Download Prediction History",
            data=csv_data,
            file_name="robopulse_prediction_history.csv",
            mime="text/csv",
        )

    else:

        st.info(
            "No prediction history available. "
            "Generate a prediction to get started."
        )


# ==================================================
# 10. MODEL PERFORMANCE
# ==================================================

elif page == "Model Performance":

    st.title("Machine Learning Performance")

    st.caption(
        "Held-out test-set evaluation of trained classifiers."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Accuracy",
        f"{best_model['accuracy'] * 100:.2f}%",
    )

    col2.metric(
        "Precision",
        f"{best_model['precision'] * 100:.2f}%",
    )

    col3.metric(
        "Recall",
        f"{best_model['recall'] * 100:.2f}%",
    )

    col4.metric(
        "F1 Score",
        f"{best_model['f1_score'] * 100:.2f}%",
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Model Comparison")

        comparison = []

        for item in model_metrics["all_models"]:

            metrics = item["test_metrics"]

            comparison.append({
                "Model": item["model"],
                "Accuracy": metrics["accuracy"] * 100,
                "Precision": metrics["precision"] * 100,
                "Recall": metrics["recall"] * 100,
                "F1 Score": metrics["f1_score"] * 100,
            })

        comparison_df = pd.DataFrame(comparison)

        fig = px.bar(
            comparison_df,
            x="Model",
            y=[
                "Precision",
                "Recall",
                "F1 Score",
            ],
            barmode="group",
            template="plotly_dark",
            title="Classifier Evaluation Comparison",
        )

        fig.update_layout(
            yaxis_title="Score (%)",
            legend_title="Evaluation Metric",
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

    with right:

        st.subheader("Confusion Matrix")

        cm = best_model["confusion_matrix"]

        fig = go.Figure(
            data=go.Heatmap(
                z=cm,
                x=[
                    "Predicted Normal",
                    "Predicted Failure",
                ],
                y=[
                    "Actual Normal",
                    "Actual Failure",
                ],
                text=cm,
                texttemplate="%{text}",
                colorscale="Blues",
            )
        )

        fig.update_layout(
            template="plotly_dark",
            xaxis_title="Prediction",
            yaxis_title="Actual",
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

    st.divider()

    st.subheader("Additional Evaluation Metrics")

    a1, a2, a3 = st.columns(3)

    a1.metric(
        "ROC-AUC",
        f"{best_model['roc_auc'] * 100:.2f}%",
    )

    a2.metric(
        "Average Precision",
        f"{best_model['average_precision'] * 100:.2f}%",
    )

    a3.metric(
        "Decision Threshold",
        f"{best_model['threshold'] * 100:.2f}%",
    )

    st.warning(
        "On the held-out test set, the model detected 40 of 68 actual "
        "failures and missed 28. This is an experimental baseline, "
        "not a production-ready failure detection system."
    )


# ==================================================
# 11. ANALYTICS
# ==================================================

elif page == "Analytics":

    st.title("Machine Analytics")

    st.caption(
        "Explore prediction activity and probability trends."
    )

    if not df.empty:

        left, right = st.columns(2)

        with left:

            st.subheader("Prediction Distribution")

            counts = df["Status"].value_counts()

            fig = px.pie(
                values=counts.values,
                names=counts.index,
                hole=0.5,
                template="plotly_dark",
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

        with right:

            st.subheader("Failure Probability Trend")

            chart_df = df.sort_values("Timestamp")

            fig = px.line(
                chart_df,
                x="Timestamp",
                y="Failure Probability",
                markers=True,
                template="plotly_dark",
            )

            fig.update_yaxes(
                tickformat=".0%",
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

        st.divider()

        st.subheader("Machine Type Distribution")

        machine_counts = (
            df["Machine Type"]
            .value_counts()
            .rename_axis("Machine Type")
            .reset_index(name="Predictions")
        )

        fig = px.bar(
            machine_counts,
            x="Machine Type",
            y="Predictions",
            template="plotly_dark",
            title="Predictions by Machine Type",
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

        st.divider()

        st.subheader("Prediction Statistics")

        s1, s2, s3 = st.columns(3)

        s1.metric(
            "Total Records",
            total_predictions,
        )

        s2.metric(
            "Normal Rate",
            f"{normal_count / total_predictions * 100:.2f}%"
            if total_predictions else "0.00%",
        )

        s3.metric(
            "Failure Rate",
            f"{failure_count / total_predictions * 100:.2f}%"
            if total_predictions else "0.00%",
        )

    else:

        st.info(
            "Generate machine predictions to view analytics."
        )


# ==================================================
# 12. FOOTER
# ==================================================

st.divider()

st.caption(
    "RoboPulse | AI Predictive Maintenance MVP | "
    "UCI AI4I 2020 Synthetic Dataset"
)

st.caption(
    "Experimental machine-learning prototype. "
    "Not connected to physical industrial equipment."
)
