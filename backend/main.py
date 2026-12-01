import json
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from typing import List, Literal, Optional

import joblib
import numpy as np
import pandas as pd
import requests
import shap
import torch
import torch.nn as nn
from fastapi import Depends, FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from config import (
    DATABASE_URL,
    GIOS_STATION_NAME,
    LOMZA_LAT,
    LOMZA_LON,
    SAVED_MODELS_DIR,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------------
# 1. KONFIGURACJA BAZY DANYCH POSTGRESQL
# -----------------------------------------------------------------------------
engine = create_engine(DATABASE_URL, pool_pre_ping=True, pool_size=10, max_overflow=20)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# -----------------------------------------------------------------------------
# 2. DEFINICJA ARCHITEKTURY LSTM (ZGODNA Z TRAIN_PIPELINE.PY)
# -----------------------------------------------------------------------------
class AirQualityLSTM(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int, output_dim: int):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0.0,
        )
        self.fc1 = nn.Linear(hidden_dim, 32)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(32, output_dim)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_step = lstm_out[:, -1, :]
        out = self.relu(self.fc1(last_step))
        return self.fc2(out)


models_store: dict = {}


def load_all_models():
    """Ładuje wytrenowane modele XGBoost, sieć PyTorch LSTM, skalery oraz metadane."""
    meta_path = SAVED_MODELS_DIR / "model_metadata.json"
    if not meta_path.exists():
        logger.warning("Brak pliku model_metadata.json w %s. Uruchom najpierw train_pipeline.py.", SAVED_MODELS_DIR)
        return

    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    models_store["metadata"] = metadata
    models_store["feature_cols"] = metadata["feature_cols"]
    models_store["lookback_window"] = metadata.get("lookback_window", 24)

    models_store["xgb_pm10"] = joblib.load(SAVED_MODELS_DIR / "xgb_pm10.joblib")
    models_store["xgb_no2"] = joblib.load(SAVED_MODELS_DIR / "xgb_no2.joblib")
    models_store["scaler_X"] = joblib.load(SAVED_MODELS_DIR / "scaler_X.joblib")
    models_store["scaler_y"] = joblib.load(SAVED_MODELS_DIR / "scaler_y.joblib")

    lstm_params = metadata["lstm_params"]
    lstm_model = AirQualityLSTM(
        input_dim=lstm_params["input_dim"],
        hidden_dim=lstm_params["hidden_dim"],
        num_layers=lstm_params["num_layers"],
        output_dim=lstm_params["output_dim"],
    )
    weights_path = SAVED_MODELS_DIR / "best_lstm_model.pt"
    lstm_model.load_state_dict(torch.load(weights_path, map_location=torch.device("cpu"), weights_only=True))
    lstm_model.eval()
    models_store["lstm_model"] = lstm_model

    logger.info("Załadowano modele XGBoost oraz PyTorch LSTM z %s.", SAVED_MODELS_DIR)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        load_all_models()
    except Exception as e:
        logger.error("Błąd podczas ładowania modeli ML: %s", e)
    yield
    models_store.clear()


app = FastAPI(
    title="Air Quality Prediction API - Łomża",
    description="System backendowy do monitorowania i prognozowania jakości powietrza (PM10 i NO2) w Łomży.",
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# -----------------------------------------------------------------------------
# 3. SCHEMATY PYDANTIC (DTO)
# -----------------------------------------------------------------------------
class MeasurementDTO(BaseModel):
    timestamp: str = Field(..., example="2026-11-26 14:00:00")
    pm10: Optional[float] = None
    no2: Optional[float] = None
    temperature: Optional[float] = None
    humidity: Optional[float] = None
    wind_speed: Optional[float] = None
    wind_x: Optional[float] = None
    wind_y: Optional[float] = None
    pressure: Optional[float] = None


class PredictionPointDTO(BaseModel):
    timestamp: str
    predicted_pm10: float
    predicted_no2: float
    air_quality_index_pm10: str
    air_quality_index_no2: str


class PredictionDTO(BaseModel):
    prediction_time: str
    predicted_pm10: float
    predicted_no2: float
    model_name: str
    air_quality_index_pm10: str
    air_quality_index_no2: str


class ForecastResponseDTO(BaseModel):
    station_name: str
    model_used: str
    generated_at: str
    forecast: List[PredictionPointDTO]


class HealthStatusDTO(BaseModel):
    status: str
    database_connected: bool
    xgb_loaded: bool
    lstm_loaded: bool
    timestamp: str


class FeatureContributionDTO(BaseModel):
    feature: str
    feature_label: str
    actual_value: float
    shap_value: float
    effect: str


class XAIExplanationDTO(BaseModel):
    target_pollutant: str
    base_value: float
    predicted_value: float
    top_features: List[FeatureContributionDTO]


# -----------------------------------------------------------------------------
# 4. FUNKCJE POMOCNICZE (INŻYNIERIA CECH, PROGNOZA POGODY, PREDYKCJA)
# -----------------------------------------------------------------------------
FEATURE_TRANSLATIONS = {
    "temperature": "Temperatura powietrza",
    "humidity": "Wilgotność względna",
    "wind_speed": "Prędkość wiatru",
    "wind_x": "Składowa wiatru Wx (E-W)",
    "wind_y": "Składowa wiatru Wy (N-S)",
    "pressure": "Ciśnienie atmosferyczne",
    "pm10_lag1": "PM10 (t-1h)",
    "pm10_lag2": "PM10 (t-2h)",
    "pm10_lag24": "PM10 (t-24h)",
    "no2_lag1": "NO2 (t-1h)",
    "no2_lag2": "NO2 (t-2h)",
    "no2_lag24": "NO2 (t-24h)",
    "temperature_lag1": "Temperatura (t-1h)",
    "temperature_lag2": "Temperatura (t-2h)",
    "temperature_lag24": "Temperatura (t-24h)",
    "wind_speed_lag1": "Prędkość wiatru (t-1h)",
    "wind_speed_lag2": "Prędkość wiatru (t-2h)",
    "wind_speed_lag24": "Prędkość wiatru (t-24h)",
    "pm10_roll6_mean": "Średnia PM10 z 6h",
    "pm10_roll24_mean": "Średnia PM10 z 24h",
    "pm10_roll24_std": "Zmienność (STD) PM10 z 24h",
    "no2_roll6_mean": "Średnia NO2 z 6h",
    "no2_roll24_mean": "Średnia NO2 z 24h",
    "no2_roll24_std": "Zmienność (STD) NO2 z 24h",
    "hour_sin": "Pora doby (sin)",
    "hour_cos": "Pora doby (cos)",
    "day_sin": "Pora roku (sin)",
    "day_cos": "Pora roku (cos)",
}


def evaluate_air_quality_index(param: str, value: float) -> str:
    """Klasyfikuje poziom zanieczyszczenia według polskich norm GIOŚ."""
    if param == "pm10":
        if value <= 20.0:
            return "Bardzo dobry"
        elif value <= 50.0:
            return "Dobry"
        elif value <= 80.0:
            return "Umiarkowany"
        elif value <= 110.0:
            return "Dostateczny"
        elif value <= 150.0:
            return "Zły"
        return "Bardzo zły"
    elif param == "no2":
        if value <= 40.0:
            return "Bardzo dobry"
        elif value <= 100.0:
            return "Dobry"
        elif value <= 150.0:
            return "Umiarkowany"
        elif value <= 200.0:
            return "Dostateczny"
        elif value <= 400.0:
            return "Zły"
        return "Bardzo zły"
    return "Nieznany"


def build_feature_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Generuje dokładnie ten sam zestaw 28 cech co podczas treningu w train_pipeline.py."""
    df = raw_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.drop_duplicates(subset=["timestamp"]).set_index("timestamp").sort_index()

    full_range = pd.date_range(start=df.index.min(), end=df.index.max(), freq="1h")
    df = df.reindex(full_range)

    # Uzupełnienie ewentualnych pojedynczych luk bieżących przed predykcją
    df = df.ffill().bfill()

    hour = df.index.hour
    day_of_year = df.index.day_of_year

    df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    df["day_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    df["day_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)

    for col in ["pm10", "no2", "temperature", "wind_speed"]:
        df[f"{col}_lag1"] = df[col].shift(1)
        df[f"{col}_lag2"] = df[col].shift(2)
        df[f"{col}_lag24"] = df[col].shift(24)

    for col in ["pm10", "no2"]:
        df[f"{col}_roll6_mean"] = df[col].shift(1).rolling(window=6, min_periods=1).mean()
        df[f"{col}_roll24_mean"] = df[col].shift(1).rolling(window=24, min_periods=1).mean()
        df[f"{col}_roll24_std"] = df[col].shift(1).rolling(window=24, min_periods=1).std().fillna(0.0)

    return df


def fetch_short_term_weather_forecast(start_ts: pd.Timestamp, hours: int) -> pd.DataFrame:
    """Pobiera prognozę pogody z Open-Meteo dla godzin t+1 ... t+hours."""
    try:
        url = (
            f"https://api.open-meteo.com/v1/forecast?"
            f"latitude={LOMZA_LAT}&longitude={LOMZA_LON}&"
            f"forecast_days=3&hourly=temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,surface_pressure&"
            f"timezone=Europe%2FWarsaw"
        )
        resp = requests.get(url, timeout=8)
        resp.raise_for_status()
        hourly = resp.json()["hourly"]

        w_df = pd.DataFrame({
            "timestamp": pd.to_datetime(hourly["time"]).tz_localize(None),
            "temperature": hourly["temperature_2m"],
            "humidity": hourly["relative_humidity_2m"],
            "wind_speed": hourly["wind_speed_10m"],
            "wind_direction": hourly["wind_direction_10m"],
            "pressure": hourly["surface_pressure"],
        })
        wd_rad = np.deg2rad(w_df["wind_direction"])
        w_df["wind_x"] = w_df["wind_speed"] * np.cos(wd_rad)
        w_df["wind_y"] = w_df["wind_speed"] * np.sin(wd_rad)
        w_df = w_df.drop(columns=["wind_direction"]).set_index("timestamp")
        return w_df
    except Exception as e:
        logger.warning("Nie udało się pobrać prognozy pogody z Open-Meteo (%s). Używam ostatniego odczytu.", e)
        return pd.DataFrame()


def generate_multi_step_forecast(db: Session, hours: int, model_type: str) -> list[dict]:
    """Wyznacza rekurencyjną prognozę stężeń PM10 i NO2 na N godzin do przodu."""
    required_keys = ["xgb_pm10", "xgb_no2", "lstm_model", "scaler_X", "scaler_y", "feature_cols"]
    if not all(k in models_store for k in required_keys):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Modele predykcyjne nie są załadowane. Uruchom najpierw train_pipeline.py.",
        )

    # Pobieramy ostatnie 60 godzin z bazy (wystarcza na okno 24h dla LSTM + opóźnienia lag24)
    query = text("""
        SELECT timestamp, pm10, no2, temperature, humidity, wind_speed, wind_x, wind_y, pressure
        FROM air_quality_measurements
        ORDER BY timestamp DESC
        LIMIT 60;
    """)
    rows = db.execute(query).fetchall()
    if len(rows) < 30:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Zbyt mało danych historycznych w bazie (<30h), aby wyznaczyć prognozę.",
        )

    history_df = pd.DataFrame(
        rows,
        columns=["timestamp", "pm10", "no2", "temperature", "humidity", "wind_speed", "wind_x", "wind_y", "pressure"],
    ).sort_values("timestamp").reset_index(drop=True)

    latest_ts = pd.to_datetime(history_df["timestamp"].iloc[-1])
    weather_forecast_df = fetch_short_term_weather_forecast(latest_ts, hours)
    feature_cols = models_store["feature_cols"]
    lookback = models_store["lookback_window"]

    working_df = history_df.copy()
    predictions = []

    for step in range(1, hours + 1):
        target_ts = latest_ts + timedelta(hours=step)

        # Pogoda dla docelowej godziny t+step z prognozy Open-Meteo (lub z ostatniego znanego wiersza)
        if not weather_forecast_df.empty and target_ts in weather_forecast_df.index:
            w_row = weather_forecast_df.loc[target_ts]
            weather_vals = {
                "temperature": float(w_row["temperature"]),
                "humidity": float(w_row["humidity"]),
                "wind_speed": float(w_row["wind_speed"]),
                "wind_x": float(w_row["wind_x"]),
                "wind_y": float(w_row["wind_y"]),
                "pressure": float(w_row["pressure"]),
            }
        else:
            last_row = working_df.iloc[-1]
            weather_vals = {
                "temperature": float(last_row["temperature"]),
                "humidity": float(last_row["humidity"]),
                "wind_speed": float(last_row["wind_speed"]),
                "wind_x": float(last_row["wind_x"]),
                "wind_y": float(last_row["wind_y"]),
                "pressure": float(last_row["pressure"]),
            }

        # Dopisujemy tymczasowy wiersz dla target_ts, aby wyliczyć jego cechy lag/rolling
        temp_row = pd.DataFrame([{
            "timestamp": target_ts,
            "pm10": np.nan,
            "no2": np.nan,
            **weather_vals,
        }])
        extended_df = pd.concat([working_df, temp_row], ignore_index=True)
        feat_df = build_feature_dataframe(extended_df)

        if model_type == "xgb":
            X_step = feat_df.iloc[[-1]][feature_cols]
            pred_pm10 = float(models_store["xgb_pm10"].predict(X_step)[0])
            pred_no2 = float(models_store["xgb_no2"].predict(X_step)[0])
        else:
            # Dla LSTM pobieramy ostatnie 24 godziny cech wejściowych
            window_df = feat_df.iloc[-lookback:][feature_cols]
            X_scaled = models_store["scaler_X"].transform(window_df)
            X_tensor = torch.tensor(X_scaled[np.newaxis, :, :], dtype=torch.float32)
            with torch.no_grad():
                pred_scaled = models_store["lstm_model"](X_tensor).numpy()
            pred_inv = models_store["scaler_y"].inverse_transform(pred_scaled)[0]
            pred_pm10, pred_no2 = float(pred_inv[0]), float(pred_inv[1])

        final_pm10 = round(max(0.0, pred_pm10), 2)
        final_no2 = round(max(0.0, pred_no2), 2)

        predictions.append({
            "timestamp": target_ts.strftime("%Y-%m-%d %H:%M"),
            "predicted_pm10": final_pm10,
            "predicted_no2": final_no2,
            "air_quality_index_pm10": evaluate_air_quality_index("pm10", final_pm10),
            "air_quality_index_no2": evaluate_air_quality_index("no2", final_no2),
        })

        # Zapisujemy przewidzianą wartość do working_df na potrzeby kolejnego kroku (t+step+1)
        new_confirmed_row = pd.DataFrame([{
            "timestamp": target_ts,
            "pm10": final_pm10,
            "no2": final_no2,
            **weather_vals,
        }])
        working_df = pd.concat([working_df, new_confirmed_row], ignore_index=True)

    return predictions


# -----------------------------------------------------------------------------
# 5. ENDPOINTY REST API
# -----------------------------------------------------------------------------
@app.get("/", tags=["System"])
def root():
    return {
        "system": "Inteligentny System Monitorowania i Prognozowania Jakości Powietrza w Łomży",
        "station": GIOS_STATION_NAME,
        "version": "1.1.0",
        "docs_url": "/docs",
    }


@app.get("/api/v1/health", response_model=HealthStatusDTO, tags=["System"])
def health_check(db: Session = Depends(get_db)):
    db_ok = False
    try:
        db.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        db_ok = False

    xgb_ok = "xgb_pm10" in models_store and "xgb_no2" in models_store
    lstm_ok = "lstm_model" in models_store

    return {
        "status": "healthy" if (db_ok and xgb_ok and lstm_ok) else "degraded",
        "database_connected": db_ok,
        "xgb_loaded": xgb_ok,
        "lstm_loaded": lstm_ok,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


@app.get("/api/v1/models/metrics", tags=["System"])
def get_models_metrics():
    """Zwraca metryki ewaluacji modeli (MAE, RMSE, R2) zapisane podczas treningu."""
    if "metadata" not in models_store:
        raise HTTPException(status_code=503, detail="Metadane modeli nie są dostępne.")
    return models_store["metadata"]


@app.get("/api/v1/measurements/latest", response_model=MeasurementDTO, tags=["Pomiary"])
def get_latest_measurement(db: Session = Depends(get_db)):
    query = text("""
        SELECT timestamp, pm10, no2, temperature, humidity, wind_speed, wind_x, wind_y, pressure
        FROM air_quality_measurements
        ORDER BY timestamp DESC
        LIMIT 1;
    """)
    result = db.execute(query).fetchone()
    if not result:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Brak pomiarów w bazie danych.")

    return {
        "timestamp": result[0].strftime("%Y-%m-%d %H:%M:%S"),
        "pm10": round(result[1], 2) if result[1] is not None else None,
        "no2": round(result[2], 2) if result[2] is not None else None,
        "temperature": round(result[3], 1) if result[3] is not None else None,
        "humidity": round(result[4], 1) if result[4] is not None else None,
        "wind_speed": round(result[5], 1) if result[5] is not None else None,
        "wind_x": round(result[6], 2) if result[6] is not None else None,
        "wind_y": round(result[7], 2) if result[7] is not None else None,
        "pressure": round(result[8], 1) if result[8] is not None else None,
    }


@app.get("/api/v1/measurements/history", response_model=List[MeasurementDTO], tags=["Pomiary"])
def get_historical_measurements(
    limit: int = Query(48, ge=1, le=720, description="Liczba ostatnich godzin (domyślnie 48)"),
    db: Session = Depends(get_db),
):
    query = text("""
        SELECT timestamp, pm10, no2, temperature, humidity, wind_speed, wind_x, wind_y, pressure
        FROM air_quality_measurements
        ORDER BY timestamp DESC
        LIMIT :limit_val;
    """)
    rows = db.execute(query, {"limit_val": limit}).fetchall()

    return [
        {
            "timestamp": r[0].strftime("%Y-%m-%d %H:%M"),
            "pm10": round(r[1], 2) if r[1] is not None else None,
            "no2": round(r[2], 2) if r[2] is not None else None,
            "temperature": round(r[3], 1) if r[3] is not None else None,
            "humidity": round(r[4], 1) if r[4] is not None else None,
            "wind_speed": round(r[5], 1) if r[5] is not None else None,
            "wind_x": round(r[6], 2) if r[6] is not None else None,
            "wind_y": round(r[7], 2) if r[7] is not None else None,
            "pressure": round(r[8], 1) if r[8] is not None else None,
        }
        for r in reversed(rows)
    ]


@app.get("/api/v1/predict/next-hour", response_model=PredictionDTO, tags=["Predykcja AI"])
def predict_next_hour(
    model: Literal["xgb", "lstm"] = Query("xgb", description="Wybór modelu: xgb lub lstm"),
    db: Session = Depends(get_db),
):
    """Wyznacza prognozę stężenia PM10 i NO2 na najbliższą godzinę (t+1)."""
    preds = generate_multi_step_forecast(db=db, hours=1, model_type=model)
    first = preds[0]
    model_label = "XGBoost Regressor" if model == "xgb" else "PyTorch LSTM"

    return {
        "prediction_time": f"{first['timestamp']}:00",
        "predicted_pm10": first["predicted_pm10"],
        "predicted_no2": first["predicted_no2"],
        "model_name": model_label,
        "air_quality_index_pm10": first["air_quality_index_pm10"],
        "air_quality_index_no2": first["air_quality_index_no2"],
    }


@app.get("/api/v1/predict/forecast", response_model=ForecastResponseDTO, tags=["Predykcja AI"])
def predict_forecast_horizon(
    hours: int = Query(12, ge=1, le=24, description="Horyzont prognozy w godzinach (1-24)"),
    model: Literal["xgb", "lstm"] = Query("xgb", description="Wybór modelu: xgb lub lstm"),
    db: Session = Depends(get_db),
):
    """Wyznacza wielogodzinną prognozę (t+1 ... t+N) do prezentacji na wykresie."""
    preds = generate_multi_step_forecast(db=db, hours=hours, model_type=model)
    model_label = "XGBoost Regressor" if model == "xgb" else "PyTorch LSTM"

    return {
        "station_name": GIOS_STATION_NAME,
        "model_used": model_label,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "forecast": preds,
    }


@app.get("/api/v1/explain/next-hour", response_model=XAIExplanationDTO, tags=["Explainable AI (XAI)"])
def explain_next_hour_prediction(
    target: Literal["pm10", "no2"] = Query("pm10", description="Wybór zanieczyszczenia: pm10 lub no2"),
    db: Session = Depends(get_db),
):
    """Oblicza wartości SHAP dla prognozy t+1h modelu XGBoost."""
    model_key = f"xgb_{target}"
    if model_key not in models_store or "feature_cols" not in models_store:
        raise HTTPException(status_code=503, detail="Model XGBoost nie jest załadowany.")

    model = models_store[model_key]
    feature_cols = models_store["feature_cols"]

    query = text("""
        SELECT timestamp, pm10, no2, temperature, humidity, wind_speed, wind_x, wind_y, pressure
        FROM air_quality_measurements
        ORDER BY timestamp DESC
        LIMIT 48;
    """)
    rows = db.execute(query).fetchall()
    if len(rows) < 25:
        raise HTTPException(status_code=400, detail="Niewystarczająca liczba danych historycznych w bazie.")

    history_df = pd.DataFrame(
        rows,
        columns=["timestamp", "pm10", "no2", "temperature", "humidity", "wind_speed", "wind_x", "wind_y", "pressure"],
    ).sort_values("timestamp").reset_index(drop=True)

    target_ts = pd.to_datetime(history_df["timestamp"].iloc[-1]) + timedelta(hours=1)
    weather_forecast_df = fetch_short_term_weather_forecast(target_ts, 1)

    if not weather_forecast_df.empty and target_ts in weather_forecast_df.index:
        w_row = weather_forecast_df.loc[target_ts]
        weather_vals = {
            "temperature": float(w_row["temperature"]),
            "humidity": float(w_row["humidity"]),
            "wind_speed": float(w_row["wind_speed"]),
            "wind_x": float(w_row["wind_x"]),
            "wind_y": float(w_row["wind_y"]),
            "pressure": float(w_row["pressure"]),
        }
    else:
        last_row = history_df.iloc[-1]
        weather_vals = {
            "temperature": float(last_row["temperature"]),
            "humidity": float(last_row["humidity"]),
            "wind_speed": float(last_row["wind_speed"]),
            "wind_x": float(last_row["wind_x"]),
            "wind_y": float(last_row["wind_y"]),
            "pressure": float(last_row["pressure"]),
        }

    temp_row = pd.DataFrame([{"timestamp": target_ts, "pm10": np.nan, "no2": np.nan, **weather_vals}])
    feat_df = build_feature_dataframe(pd.concat([history_df, temp_row], ignore_index=True))
    X_pred = feat_df.iloc[[-1]][feature_cols]

    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X_pred)[0]

    raw_base_val = explainer.expected_value
    base_val = float(raw_base_val[0]) if isinstance(raw_base_val, (list, np.ndarray)) else float(raw_base_val)
    predicted_val = float(model.predict(X_pred)[0])

    contributions = []
    for col, act_val, s_val in zip(X_pred.columns, X_pred.iloc[0], shap_vals):
        s_val_float = float(s_val)
        contributions.append({
            "feature": col,
            "feature_label": FEATURE_TRANSLATIONS.get(col, col),
            "actual_value": round(float(act_val), 2),
            "shap_value": round(s_val_float, 2),
            "effect": "Podwyższa zanieczyszczenie" if s_val_float > 0 else "Obniża zanieczyszczenie",
        })

    top_contributions = sorted(contributions, key=lambda x: abs(x["shap_value"]), reverse=True)[:6]

    return {
        "target_pollutant": target.upper(),
        "base_value": round(base_val, 2),
        "predicted_value": round(max(0.0, predicted_val), 2),
        "top_features": top_contributions,
    }