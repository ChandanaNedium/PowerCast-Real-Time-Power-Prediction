# PowerCast – Short-Term Data Centre Power Consumption Forecasting

**PowerCast** forecasts individual data centre server power consumption **20 minutes into the future** (`H = 2` steps at a verified `10-minute` sampling interval) using 2 hours (`L = 12` steps) of historical telemetry across **81 heterogeneous servers**.

It implements a leak-free time-series pipeline in PyTorch and `ncps` comparing a **Persistence** baseline against three deep learning architectures:
- **LNN** (`LNNForecast` via `ncps.torch.LTC` + `AutoNCP(32, 16)` sparse continuous-time ODE wiring)
- **LSTM** (`LSTMForecast`: 2-layer stacked `nn.LSTM` with `hidden_size=64`, `dropout=0.1`)
- **Hybrid LNN–LSTM** (`HybridLNNLSTMForecast`: `LTC` continuous-time front-end feeding an `nn.LSTM` temporal aggregator)

All deep learning models use a **residual power-skip connection** ($\hat{y}_{t+20\text{m}} = \text{Power}_t + f_\theta(X_{t-11:t})$), causal momentum features, training-only `StandardScaler` normalization, and `HuberLoss(delta=0.05)`.

---

## Project Structure

```text
Mini Project/
├── app/
│   └── streamlit_app.py              # Interactive Streamlit dashboard (loads saved artifacts, no retraining)
├── data/
│   ├── PowerCast_cleaned.csv         # 2,736,609 rows x 11 columns across 81 servers
│   └── PowerCast_segment_metadata.csv# 2,736,609 rows x 3 columns (Series, Time, Segment_ID 1–10)
├── graphs/                           # 24 generated EDA, training, residual, comparison & alert PNG plots
├── models/
│   ├── lnn_model.pt                  # Trained LNN checkpoint (6,593 parameters)
│   ├── lstm_model.pt                 # Trained LSTM checkpoint (56,385 parameters)
│   ├── hybrid_lnn_lstm_model.pt      # Trained Hybrid LNN–LSTM checkpoint (29,409 parameters)
│   ├── preprocessing_artifacts.joblib# Training-fitted x_scaler, y_scaler, feature list, horizon config
│   └── model_config.json             # Saved hyperparameters, split boundaries, P75 threshold, winners
├── notebooks/
│   └── PowerCast_Complete.ipynb      # Executed end-to-end notebook (Sections 1–30, all cell outputs saved)
├── results/
│   ├── evaluation_results.csv        # Regression metrics, timings, parameter counts
│   ├── model_comparison.csv          # Copy of evaluation comparison table
│   ├── classification_results.csv    # Operational P75 (>= 280.00 W) high-power alert metrics & confusion counts
│   ├── error_band_results.csv        # Error tolerance bands (<= 5 W, 5–15 W, > 15 W)
│   ├── training_history.csv          # Per-epoch train/val Huber loss, LR, epoch duration
│   └── predictions.csv               # All 409,429 out-of-sample test predictions across all models
├── Project_Report.md                 # Full technical report with observed metrics, plots & conclusions
├── README.md                         # Project documentation and usage guide
└── requirements.txt                  # Python package dependencies
```

---

## Key Verified Results (409,429 Test Sequences)

Evaluated on identical unseen test windows after `2019-05-14 22:30:00` across all **81 servers** (`cpu` execution on Python 3.13.17, `torch==2.15.0+cpu`, `ncps==1.0.1`):

| Model | MAE (W) | MSE (W²) | RMSE (W) | R² | MAPE (%) | WAPE (%) | Params | Train Time (s) | Infer Time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Persistence** | 2.40516 | 76.08428 | 8.72263 | 0.93253 | 1.14781 | 1.30506 | 0 | 0.00 | 0.0016 |
| **LNN (`LTC`)** | 2.42493 | **74.72104** | **8.64413** | **0.93374** | 1.15881 | 1.31579 | **6,593** | 658.76 | 76.9020 |
| **LSTM** | **2.39760** | 75.53114 | 8.69087 | 0.93302 | **1.13244** | **1.30096** | 56,385 | **141.06** | **12.8885** |
| **Hybrid LNN–LSTM** | 2.40632 | 74.85947 | 8.65214 | 0.93361 | 1.14552 | 1.30570 | 29,409 | 458.51 | 51.9564 |

- **Best Test RMSE & R²:** **LNN** (`8.6441 W`, `R² = 0.93374`, **+0.90% RMSE improvement** over Persistence) using only **6,593 parameters** — ~8.5x fewer than LSTM.
- **Best Test MAE, MAPE & WAPE / Fastest DL Training & Inference:** **LSTM** (`2.3976 W`, `1.1324%` MAPE, `91.085%` of predictions within `<= 5 W`, `141.06 s` total training time).
- **Strongest Hybrid Trade-Off:** **Hybrid LNN–LSTM** (`RMSE = 8.6521 W`, `R² = 0.93361`, `+0.81%` RMSE vs Persistence, highest DL high-power alert recall `0.89053` and `F1 = 0.89666`).

---

## Setup & Usage

### 1. Environment Setup (Windows)

A pre-configured virtual environment lives at `.venv/`. To recreate it:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Re-running the Training & Evaluation Notebook

Open and execute [PowerCast_Complete.ipynb](file:///c:/Users/chand/OneDrive/Documents/Mini%20Project/notebooks/PowerCast_Complete.ipynb) in Jupyter/VS Code, or run it headless via `nbconvert` / `nbclient` using `.venv`. All outputs, trained `.pt` weights, evaluation CSVs, and 24 PNG figures in `graphs/` are already generated and saved.

### 3. Launching the Streamlit Dashboard

The dashboard loads the saved checkpoints and evaluation tables directly for live 20-minute-ahead inference without retraining:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

### Dashboard Tabs
1. **Overview & Dataset:** Test sequence counts, server coverage, fleet power history, and telemetry correlation heatmap.
2. **Live 20-Min Forecast:** Pick any server and unseen test timestamp to run live inference from `models/*.pt` and compare against actual `t + 20 min` power.
3. **Actual vs Predicted:** Interactive trajectory slicing across models and servers.
4. **Model Metrics & Comparison:** Regression tables, metric bar charts, training/inference times, and training/validation loss curves.
5. **Classification & Error Bands:** High-power alert analysis (`>= 280.00 W` training P75 threshold), error-tolerance band compliance, confusion matrices, and F1 comparison.
