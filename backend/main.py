import os
import json
from pathlib import Path
from typing import List

import joblib
import numpy as np
import torch
import torch.nn as nn

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from ncps.torch import LTC
from ncps.wirings import AutoNCP


# ============================================================
# POWERCAST PATHS AND SETTINGS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

# true  = temporary mock predictions
# false = load trained LNN, LSTM and Hybrid checkpoints
MOCK_MODE = os.getenv("POWERCAST_MOCK_MODE", "true").lower() == "true"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# MODEL ARCHITECTURES
# These match the classes in your uploaded Streamlit dashboard
# ============================================================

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
    def __init__(
        self,
        in_features: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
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
    def __init__(
        self,
        in_features: int,
        lnn_units: int = 32,
        lnn_motor: int = 16,
        lstm_hidden: int = 64,
    ):
        super().__init__()
        self.wiring = AutoNCP(lnn_units, lnn_motor)
        self.lnn_cell = LTC(in_features, self.wiring, batch_first=True)
        self.lstm = nn.LSTM(
            input_size=lnn_motor,
            hidden_size=lstm_hidden,
            num_layers=1,
            batch_first=True,
        )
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


# ============================================================
# MODEL SERVICE
# ============================================================

class PowerCastModelService:

    def __init__(self):
        self.loaded = False
        self.models = {}
        self.artifacts = None
        self.config = None

    def load_models(self):

        if self.loaded:
            return

        required = [
            MODELS_DIR / "preprocessing_artifacts.joblib",
            MODELS_DIR / "model_config.json",
            MODELS_DIR / "lnn_model.pt",
            MODELS_DIR / "lstm_model.pt",
            MODELS_DIR / "hybrid_lnn_lstm_model.pt",
        ]

        missing = [str(p) for p in required if not p.exists()]

        if missing:
            raise FileNotFoundError(
                "Required trained model files are missing: " + ", ".join(missing)
            )

        self.artifacts = joblib.load(
            MODELS_DIR / "preprocessing_artifacts.joblib"
        )

        self.config = json.loads(
            (MODELS_DIR / "model_config.json").read_text(encoding="utf-8")
        )

        n_features = len(self.artifacts["feature_cols"])
        architectures = self.config.get("architectures", {})

        lnn_cfg = architectures.get(
            "LNN", {"units": 32, "motor_units": 16}
        )

        lstm_cfg = architectures.get(
            "LSTM",
            {"hidden_size": 64, "num_layers": 2, "dropout": 0.1},
        )

        hybrid_cfg = architectures.get(
            "Hybrid LNN-LSTM",
            {"lnn_units": 32, "lnn_motor": 16, "lstm_hidden": 64},
        )

        lnn = LNNForecast(
            n_features,
            units=lnn_cfg["units"],
            motor_units=lnn_cfg["motor_units"],
        ).to(DEVICE)

        lnn.load_state_dict(
            torch.load(
                MODELS_DIR / "lnn_model.pt",
                map_location=DEVICE,
                weights_only=True,
            )
        )
        lnn.eval()

        lstm = LSTMForecast(
            n_features,
            hidden_size=lstm_cfg["hidden_size"],
            num_layers=lstm_cfg["num_layers"],
            dropout=lstm_cfg["dropout"],
        ).to(DEVICE)

        lstm.load_state_dict(
            torch.load(
                MODELS_DIR / "lstm_model.pt",
                map_location=DEVICE,
                weights_only=True,
            )
        )
        lstm.eval()

        hybrid = HybridLNNLSTMForecast(
            n_features,
            lnn_units=hybrid_cfg["lnn_units"],
            lnn_motor=hybrid_cfg["lnn_motor"],
            lstm_hidden=hybrid_cfg["lstm_hidden"],
        ).to(DEVICE)

        hybrid.load_state_dict(
            torch.load(
                MODELS_DIR / "hybrid_lnn_lstm_model.pt",
                map_location=DEVICE,
                weights_only=True,
            )
        )
        hybrid.eval()

        self.models = {
            "LNN": lnn,
            "LSTM": lstm,
            "Hybrid LNN-LSTM": hybrid,
        }

        self.loaded = True

    def predict(self, sequence, persistence_power):

        sequence = np.asarray(sequence, dtype=np.float32)

        if sequence.ndim != 2:
            raise ValueError(
                "Sequence must be a 2D array: lookback_steps x features."
            )

        if MOCK_MODE:
            # Temporary placeholder only.
            # These are NOT trained model forecasts.
            baseline = float(persistence_power)

            return {
                "status": "mock",
                "predictions": {
                    "Persistence": baseline,
                    "LNN": baseline,
                    "LSTM": baseline,
                    "Hybrid LNN-LSTM": baseline,
                },
                "message": (
                    "Mock mode is active. These are placeholder values, "
                    "not trained model predictions."
                ),
            }

        self.load_models()

        expected_steps = int(self.artifacts["lookback_steps"])
        expected_features = len(self.artifacts["feature_cols"])

        if sequence.shape != (expected_steps, expected_features):
            raise ValueError(
                f"Expected sequence shape {(expected_steps, expected_features)}, "
                f"received {sequence.shape}."
            )

        xb = torch.from_numpy(sequence).unsqueeze(0).to(DEVICE)

        predictions = {
            "Persistence": float(persistence_power)
        }

        with torch.no_grad():
            for name, model in self.models.items():
                scaled_prediction = model(xb).cpu().numpy()
                power_prediction = self.artifacts["y_scaler"].inverse_transform(
                    scaled_prediction
                ).ravel()[0]

                predictions[name] = float(power_prediction)

        return {
            "status": "trained",
            "predictions": predictions,
            "message": "Predictions generated using trained PowerCast models.",
        }


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="PowerCast API",
    description="20-minute data-centre power forecasting API",
    version="1.0.0",
)

model_service = PowerCastModelService()


class PredictionRequest(BaseModel):
    sequence: List[List[float]]
    persistence_power: float = Field(...)


@app.get("/")
def home():
    return {
        "project": "PowerCast",
        "api": "running",
        "mode": "mock" if MOCK_MODE else "trained",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "mode": "mock" if MOCK_MODE else "trained",
        "device": str(DEVICE),
    }


@app.post("/predict/all")
def predict_all(request: PredictionRequest):
    try:
        result = model_service.predict(
            request.sequence,
            request.persistence_power,
        )
        return result

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error),
        )