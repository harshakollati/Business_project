
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# 1. Page configuration

st.set_page_config(
    page_title="Industrial IoT Anomaly Detection",
    page_icon="🏭",
    layout="wide"
)

st.title("🏭 Industrial IoT Anomaly Detection")
st.write(
    "An AI-based application for detecting abnormal "
    "behaviour in industrial sensor readings."
)

# 2. Load trained model


@st.cache_resource
def load_model():
    return joblib.load("industrial_iot_anomaly_model.pkl")

try:
    bundle = load_model()

    model = bundle["model"]
    imputer = bundle["imputer"]
    threshold = bundle["threshold"]
    features = bundle["features"]
    sensor_features = bundle["sensor_features"]

except Exception as error:
    st.error(f"Could not load the trained model: {error}")
    st.stop()
# 3. Sidebar

st.sidebar.title("Model Information")
st.sidebar.write("Algorithm: Isolation Forest")
st.sidebar.write("Detection type: Unsupervised anomaly detection")
st.sidebar.write(f"Threshold: {threshold:.5f}")

# 4. Upload dataset

st.header("Upload Industrial Sensor Data")

uploaded_file = st.file_uploader(
    r"C:\Users\harsh\Downloads\SKAB\data\other\4.csv",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        df = pd.read_csv(uploaded_file, sep=";")
    except Exception as error:
        st.error(f"Unable to read CSV: {error}")
        st.stop()

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    # 5. Validate columns

    required_columns = sensor_features + ["datetime"]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        st.error(f"Missing columns: {missing_columns}")
        st.stop()

    # 6. Preprocessing

    df["datetime"] = pd.to_datetime(
        df["datetime"],
        errors="coerce"
    )

    df = df.dropna(subset=["datetime"])
    df = df.sort_values("datetime").reset_index(drop=True)

    for col in sensor_features:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    if df.empty:
        st.error("No valid sensor readings found.")
        st.stop()

    # 7. Feature engineering

    for col in sensor_features:

        df[col + "_diff"] = df[col].diff()

        df[col + "_rolling_mean"] = (
            df[col].rolling(10, min_periods=1).mean()
        )

        df[col + "_rolling_std"] = (
            df[col].rolling(10, min_periods=2).std()
        )


    # 8. Model prediction

    try:
        X = imputer.transform(df[features])

        anomaly_scores = -model.decision_function(X)

        predictions = (
            anomaly_scores >= threshold
        ).astype(int)

    except Exception as error:
        st.error(f"Prediction failed: {error}")
        st.stop()

    df["anomaly_score"] = anomaly_scores
    df["predicted_anomaly"] = predictions

    # 9. Detection summary

    total = len(df)
    anomaly_count = int(predictions.sum())
    normal_count = total - anomaly_count

    st.header("Detection Summary")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Readings", total)
    col2.metric("Normal Readings", normal_count)
    col3.metric("Detected Anomalies", anomaly_count)

    st.write(
        f"Anomaly percentage: "
        f"{anomaly_count / total * 100:.2f}%"
    )

    # 10. Sensor visualisation
    st.header("Sensor Monitoring")

    selected_sensor = st.selectbox(
        "Select a sensor",
        sensor_features
    )

    fig, ax = plt.subplots(figsize=(12, 4))

    ax.plot(
        df["datetime"],
        df[selected_sensor],
        label="Sensor Reading"
    )

    detected = df[df["predicted_anomaly"] == 1]

    ax.scatter(
        detected["datetime"],
        detected[selected_sensor],
        color="red",
        label="Detected Anomaly",
        s=25
    )

    ax.set_title(selected_sensor + " Monitoring")
    ax.set_xlabel("Time")
    ax.set_ylabel("Sensor Value")
    ax.legend()

    st.pyplot(fig)
    plt.close(fig)

    # 11. Anomaly score visualisation

    st.header("Anomaly Score Analysis")

    fig, ax = plt.subplots(figsize=(12, 4))

    ax.plot(
        df["datetime"],
        df["anomaly_score"],
        label="Anomaly Score"
    )

    ax.axhline(
        threshold,
        color="red",
        linestyle="--",
        label="Detection Threshold"
    )

    ax.set_xlabel("Time")
    ax.set_ylabel("Anomaly Score")
    ax.legend()

    st.pyplot(fig)
    plt.close(fig)

# 12. Actual vs predicted evaluation

    if "anomaly" in df.columns:

        st.header("Model Evaluation")

        actual = pd.to_numeric(
            df["anomaly"],
            errors="coerce"
        )

        valid = actual.isin([0, 1])

        if valid.any():

            y_true = actual[valid].astype(int)
            y_pred = df.loc[valid, "predicted_anomaly"]

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Accuracy",
                f"{accuracy_score(y_true, y_pred):.3f}"
            )

            col2.metric(
                "Precision",
                f"{precision_score(y_true, y_pred, zero_division=0):.3f}"
            )

            col3.metric(
                "Recall",
                f"{recall_score(y_true, y_pred, zero_division=0):.3f}"
            )

            col4.metric(
                "F1 Score",
                f"{f1_score(y_true, y_pred, zero_division=0):.3f}"
            )

            cm = confusion_matrix(
                y_true,
                y_pred,
                labels=[0, 1]
            )

            fig, ax = plt.subplots(figsize=(5, 4))

            ax.imshow(cm, cmap="Blues")

            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["Normal", "Anomaly"])
            ax.set_yticklabels(["Normal", "Anomaly"])

            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.set_title("Confusion Matrix")

            for i in range(2):
                for j in range(2):
                    ax.text(
                        j, i, cm[i, j],
                        ha="center",
                        va="center"
                    )

            st.pyplot(fig)
            plt.close(fig)
   
# 13. Anomaly records
    st.header("Detected Anomaly Records")

    anomaly_records = df[
        df["predicted_anomaly"] == 1
    ]

    if not anomaly_records.empty:
        st.dataframe(anomaly_records)
    else:
        st.success("No anomalies detected.")

    # 14. Download predictions

    st.header("Download Results")

    csv_data = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Prediction Results",
        data=csv_data,
        file_name="industrial_iot_predictions.csv",
        mime="text/csv"
    )

else:
    st.info(r"C:\Users\harsh\Downloads\SKAB\data\valve1\10.csv")
