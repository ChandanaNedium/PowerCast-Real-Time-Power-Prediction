from dbm import error
import json
from pathlib import Path
import requests
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from ncps.torch import LTC
from ncps.wirings import AutoNCP

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
GRAPHS_DIR = PROJECT_ROOT / "graphs"

st.set_page_config(
    page_title="PowerCast – 20-Min Data Centre Power Forecasting",
    page_icon="⚡",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Model Definitions (must match PowerCast_Complete.ipynb)
# ---------------------------------------------------------------------------
class LNNForecast(nn.Module):
    def __init__(self, in_features: int, units: int = 32, motor_units: int = 16):
        super().__init__()
        self.wiring = AutoNCP(units, motor_units)
        self.lnn_cell = LTC(in_features, self.wiring, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(motor_units, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        out, _ = self.lnn_cell(x)
        delta = self.head(out[:, -1, :])
        return x[:, -1, 0:1] + delta


class LSTMForecast(nn.Module):
    def __init__(self, in_features: int, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=in_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        delta = self.head(out[:, -1, :])
        return x[:, -1, 0:1] + delta


class HybridLNNLSTMForecast(nn.Module):
    def __init__(self, in_features: int, lnn_units: int = 32, lnn_motor: int = 16, lstm_hidden: int = 64):
        super().__init__()
        self.wiring = AutoNCP(lnn_units, lnn_motor)
        self.lnn_cell = LTC(in_features, self.wiring, batch_first=True)
        self.lstm = nn.LSTM(input_size=lnn_motor, hidden_size=lstm_hidden, num_layers=1, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(lstm_hidden, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        lnn_seq, _ = self.lnn_cell(x)
        lstm_seq, _ = self.lstm(lnn_seq)
        delta = self.head(lstm_seq[:, -1, :])
        return x[:, -1, 0:1] + delta


# ---------------------------------------------------------------------------
# Cached Loaders
# ---------------------------------------------------------------------------
@st.cache_resource
def load_saved_models_and_artifacts():
    artifacts = joblib.load(MODELS_DIR / "preprocessing_artifacts.joblib")

    config = json.loads(
        (MODELS_DIR / "model_config.json").read_text(encoding="utf-8")
    )

    return artifacts, config

@st.cache_data
def load_results():
    eval_df = pd.read_csv(RESULTS_DIR / "evaluation_results.csv")
    cls_df = pd.read_csv(RESULTS_DIR / "classification_results.csv")
    band_df = pd.read_csv(RESULTS_DIR / "error_band_results.csv")
    hist_df = pd.read_csv(RESULTS_DIR / "training_history.csv")
    preds_df = pd.read_csv(RESULTS_DIR / "predictions.csv")
    preds_df["Timestamp"] = pd.to_datetime(preds_df["Timestamp"])
    preds_df["Anchor_Timestamp"] = pd.to_datetime(preds_df["Anchor_Timestamp"])
    return eval_df, cls_df, band_df, hist_df, preds_df


@st.cache_data
def load_server_telemetry(server_id: str) -> pd.DataFrame:
    df_m = pd.read_csv(DATA_DIR / "PowerCast_cleaned.csv")
    df_m = df_m[df_m["Series"] == server_id].copy()
    meta_path = DATA_DIR / "PowerCast_segment_metadata.csv"
    if not meta_path.exists():
        meta_path = DATA_DIR / "PowerCast_metadata.csv"
    df_seg = pd.read_csv(meta_path)
    df_seg = df_seg[df_seg["Series"] == server_id].copy()
    merged = df_m.merge(df_seg, on=["Series", "Time"], how="left", validate="one_to_one")
    merged["Time_dt"] = pd.to_datetime(merged["Time"])
    merged = merged.sort_values(["Segment_ID", "Time_dt"]).reset_index(drop=True)
    return merged


def build_causal_features(df_srv: pd.DataFrame, feature_cols: list) -> np.ndarray:
    work = df_srv.copy()
    work["Network_RX_log"] = np.log1p(work["Network_RX"].clip(lower=0))
    work["Network_TX_log"] = np.log1p(work["Network_TX"].clip(lower=0))
    hour_float = work["Time_dt"].dt.hour + work["Time_dt"].dt.minute / 60.0
    dow_int = work["Time_dt"].dt.day_of_week
    work["hour_sin"] = np.sin(2.0 * np.pi * hour_float / 24.0)
    work["hour_cos"] = np.cos(2.0 * np.pi * hour_float / 24.0)
    work["dow_sin"] = np.sin(2.0 * np.pi * dow_int / 7.0)
    work["dow_cos"] = np.cos(2.0 * np.pi * dow_int / 7.0)
    seg_grp = work.groupby("Segment_ID")
    work["Power_diff1"] = seg_grp["Power"].diff().fillna(0.0)
    work["CPU_Load_diff1"] = seg_grp["CPU_Load"].diff().fillna(0.0)
    work["Temp1_diff1"] = seg_grp["CPU1_Temperature"].diff().fillna(0.0)
    return work[feature_cols].to_numpy(dtype=np.float32)


def main():
    st.title("⚡ PowerCast – Short-Term Data Centre Power Consumption Forecasting")
    st.caption("20-Minute-Ahead Forecasting Using LNN, LSTM, and Hybrid LNN–LSTM (with Persistence Baseline)")

    required_files = [
        MODELS_DIR / "preprocessing_artifacts.joblib",
        MODELS_DIR / "model_config.json",
        MODELS_DIR / "lnn_model.pt",
        MODELS_DIR / "lstm_model.pt",
        MODELS_DIR / "hybrid_lnn_lstm_model.pt",
        RESULTS_DIR / "evaluation_results.csv",
        RESULTS_DIR / "predictions.csv",
    ]
    missing = [str(p) for p in required_files if not p.exists()]
    if missing:
        st.error("Missing trained artifacts or evaluation files. Please run `notebooks/PowerCast_Complete.ipynb` first.")
        st.code("\n".join(missing))
        return

    artifacts, config = load_saved_models_and_artifacts()
    eval_df, cls_df, band_df, hist_df, preds_df = load_results()

    best_rmse_row = eval_df.loc[eval_df["RMSE"].idxmin()]
    best_mae_row = eval_df.loc[eval_df["MAE"].idxmin()]

    with st.sidebar:
        st.header("Configuration")
        selected_model = st.selectbox("Select Model", ["LNN", "LSTM", "Hybrid LNN-LSTM", "Persistence"])
        servers = sorted(preds_df["Series"].unique().tolist())
        selected_server = st.selectbox("Select Server (`Series`)", servers)
        st.markdown("---")
        st.metric("Forecast Horizon", f"{config['forecast_minutes']} min ({config['horizon_steps']} steps)")
        st.metric("Sampling Interval", f"{config['sampling_interval_min']} min")
        st.metric("Lookback Window", f"{config['lookback_steps']} steps ({config['lookback_steps'] * config['sampling_interval_min']} min)")
        st.metric("Best Test RMSE Model", f"{best_rmse_row['Model']} ({best_rmse_row['RMSE']:.3f} W)")

    tabs = st.tabs([
        "Overview & Dataset",
        "Live 20-Min Forecast",
        "Actual vs Predicted",
        "Model Metrics & Comparison",
        "Classification & Error Bands",
    ])

    # Tab 1: Overview & Dataset
    with tabs[0]:
        st.subheader("Project Overview")
        st.write(
            "PowerCast forecasts individual data centre server power consumption **20 minutes into the future** "
            "using 2 hours (12 steps × 10 min) of historical telemetry. Three Deep Learning architectures—**LNN** "
            "(implemented via `ncps.torch.LTC` + `AutoNCP`), **LSTM**, and **Hybrid LNN–LSTM**—are trained without "
            "data leakage and compared against a **Persistence** baseline on identical unseen test timestamps."
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Test Sequences", f"{len(preds_df):,}")
        c2.metric("Test Servers", f"{preds_df['Series'].nunique()}")
        c3.metric("Input Features", f"{len(config['feature_cols'])}")
        c4.metric("Inference", "FastAPI Backend")

        st.subheader("Dataset & Historical Power Visualizations")
        g1, g2 = st.columns(2)
        if (GRAPHS_DIR / "01_historical_power_over_time.png").exists():
            g1.image(str(GRAPHS_DIR / "01_historical_power_over_time.png"), caption="Historical Fleet & Server Power Consumption")
        if (GRAPHS_DIR / "03_correlation_heatmap.png").exists():
            g2.image(str(GRAPHS_DIR / "03_correlation_heatmap.png"), caption="Telemetry Pearson Correlation Heatmap")

    # Tab 2: Live 20-Min Forecast using saved models
    with tabs[1]:
        st.subheader(f"Live 20-Minute-Ahead Inference for Server `{selected_server}`")
        st.write("Select a test timestamp to run live inference from the **saved model checkpoints** (`models/*.pt`) without retraining.")

        srv_preds = preds_df[preds_df["Series"] == selected_server].reset_index(drop=True)
        idx_choice = st.slider("Test Sample Index", 0, max(0, len(srv_preds) - 1), min(len(srv_preds) // 2, len(srv_preds) - 1))
        chosen_row = srv_preds.iloc[idx_choice]
        anchor_ts = chosen_row["Anchor_Timestamp"]
        target_ts = chosen_row["Timestamp"]

        df_srv = load_server_telemetry(selected_server)
        anchor_matches = df_srv.index[df_srv["Time_dt"] == anchor_ts].tolist()

        if anchor_matches:
            anc_idx = anchor_matches[0]
            L = artifacts["lookback_steps"]
            H = artifacts["horizon_steps"]
            if anc_idx >= L - 1 and anc_idx + H < len(df_srv):
                seg_id = df_srv.loc[anc_idx, "Segment_ID"]
                win_df = df_srv.iloc[anc_idx - L + 1 : anc_idx + 1]
                if (win_df["Segment_ID"] == seg_id).all():
                    feats = build_causal_features(df_srv, artifacts["feature_cols"])
                    win_raw = feats[anc_idx - L + 1 : anc_idx + 1]
                    win_scaled = artifacts["x_scaler"].transform(win_raw).astype(np.float32)
                    

                    # ------------------------------------------------
                    # POWERCAST FASTAPI INFERENCE
                    # ------------------------------------------------

                    persistence_power = float(df_srv.loc[anc_idx, "Power"])

                    API_URL = "http://127.0.0.1:8001/predict/all"

                    payload = {
                        "sequence": win_scaled.tolist(),
                        "persistence_power": persistence_power,
                    }

                    try:
                        response = requests.post(
                            API_URL,
                            json=payload,
                            timeout=30,
                        )

                        response.raise_for_status()
                        api_result = response.json()

                        st.success("FastAPI connection successful!")

                        predictions = api_result.get("predictions", {})

                        required_models = [
                            "Persistence",
                            "LNN",
                            "LSTM",
                            "Hybrid LNN-LSTM"
                        ]

                        missing = [
                            name for name in required_models
                            if name not in predictions
                        ]

                        if missing:
                            st.error(f"Missing predictions: {missing}")
                            st.stop()

                        live_preds = {
                            name: float(predictions[name])
                            for name in required_models
                        }

                        if api_result.get("status") == "mock":
                            st.warning(
                                "Mock mode is active. These are placeholder "
                                "values, not trained forecasts."
                            )

                    except requests.exceptions.RequestException as e:
                        st.error(f"FastAPI connection failed: {e}")
                        st.stop()

                    except (KeyError, ValueError) as error:
                        st.error(f"PowerCast prediction error: {error}")
                        st.stop()

                    actual_future = float(chosen_row["Actual_Power"])
                    mcols = st.columns(5)
                    mcols[0].metric("Actual Power (t+20m)", f"{actual_future:.2f} W")
                    for col, mname in zip(mcols[1:], ["Persistence", "LNN", "LSTM", "Hybrid LNN-LSTM"]):
                        err = live_preds[mname] - actual_future
                        col.metric(mname, f"{live_preds[mname]:.2f} W", delta=f"{err:+.2f} W err", delta_color="inverse")

                    st.info(f"Anchor Timestamp: `{anchor_ts}`  ->  Target Timestamp (+20 min): `{target_ts}`  |  Segment ID: `{seg_id}`")

                    fig, ax = plt.subplots(figsize=(10, 4))
                    ax.plot(win_df["Time_dt"], win_df["Power"], marker="o", color="#1d3557", label="Historical 2h Power")
                    ax.scatter([target_ts], [actual_future], color="black", s=90, zorder=5, label="Actual (t+20m)")
                    markers = {"Persistence": "x", "LNN": "s", "LSTM": "^", "Hybrid LNN-LSTM": "D"}
                    for mname, val in live_preds.items():
                        ax.scatter([target_ts], [val], marker=markers[mname], s=80, label=f"{mname}: {val:.1f} W")
                    ax.set_title(f"2-Hour Lookback Window & 20-Min-Ahead Forecasts ({selected_server})")
                    ax.set_ylabel("Power (W)")
                    ax.legend()
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)

    # Tab 3: Actual vs Predicted
    with tabs[2]:
        st.subheader(f"Test Trajectory: Actual vs. Predicted ({selected_server})")
        srv_preds = preds_df[preds_df["Series"] == selected_server].reset_index(drop=True)
        n_pts = st.slider("Points to Display", 50, min(600, len(srv_preds)), min(200, len(srv_preds)))
        pred_col_map = {
            "Persistence": "Persistence_Pred",
            "LNN": "LNN_Pred",
            "LSTM": "LSTM_Pred",
            "Hybrid LNN-LSTM": "Hybrid_LNN_LSTM_Pred",
        }
        plot_df = srv_preds.iloc[:n_pts].set_index("Timestamp")[["Actual_Power", pred_col_map[selected_model]]]
        st.line_chart(plot_df)

        st.dataframe(srv_preds.head(20), width="stretch")

    # Tab 4: Model Metrics & Comparison
    with tabs[3]:
        st.subheader("Regression Performance Summary (Original Watts)")
        st.dataframe(eval_df.round(5), width="stretch")

        st.success(
            f"**Best Model by RMSE:** `{best_rmse_row['Model']}` (RMSE = {best_rmse_row['RMSE']:.4f} W, R² = {best_rmse_row['R2']:.5f})  |  "
            f"**Best Model by MAE:** `{best_mae_row['Model']}` (MAE = {best_mae_row['MAE']:.4f} W, MAPE = {best_mae_row['MAPE_%']:.4f}%)"
        )

        c1, c2 = st.columns(2)
        for img_name, col_obj, cap in [
            ("12_mae_comparison.png", c1, "Test MAE Comparison"),
            ("14_rmse_comparison.png", c2, "Test RMSE Comparison"),
            ("15_r2_comparison.png", c1, "Test R² Comparison"),
            ("20_training_time_comparison.png", c2, "Training Time Comparison"),
        ]:
            p = GRAPHS_DIR / img_name
            if p.exists():
                col_obj.image(str(p), caption=cap)

        st.subheader("Training & Validation Loss Curves")
        hc1, hc2, hc3 = st.columns(3)
        for img_name, col_obj, cap in [
            ("05_lnn_training_history.png", hc1, "LNN Loss History"),
            ("06_lstm_training_history.png", hc2, "LSTM Loss History"),
            ("07_hybrid_lnn_lstm_training_history.png", hc3, "Hybrid LNN–LSTM Loss History"),
        ]:
            p = GRAPHS_DIR / img_name
            if p.exists():
                col_obj.image(str(p), caption=cap)

    # Tab 5: Classification & Error Bands
    with tabs[4]:
        st.subheader(f"Operational High-Power Alert Analysis (Threshold >= {config['p75_train_power']:.2f} W)")
        st.dataframe(cls_df.round(5), width="stretch")

        st.subheader("Engineering Error-Tolerance Band Compliance")
        st.dataframe(band_df.round(3), width="stretch")

        if (GRAPHS_DIR / "22_confusion_matrices.png").exists():
            st.image(str(GRAPHS_DIR / "22_confusion_matrices.png"), caption="High-Power Alert Confusion Matrices")
        if (GRAPHS_DIR / "23_classification_metrics_comparison.png").exists():
            st.image(str(GRAPHS_DIR / "23_classification_metrics_comparison.png"), caption="Precision, Recall & F1-Score Comparison")


if __name__ == "__main__":
    main()
