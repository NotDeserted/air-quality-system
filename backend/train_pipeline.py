import json
import math
from datetime import datetime

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sqlalchemy import create_engine
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from config import DATABASE_URL, SAVED_MODELS_DIR

TARGETS = ["pm10", "no2"]
LOOKBACK_WINDOW = 24
BATCH_SIZE = 64
EPOCHS = 35
LEARNING_RATE = 0.001
RANDOM_SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PLOTS_DIR = SAVED_MODELS_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = RANDOM_SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# 1. POBIERANIE DANYCH Z POSTGRESQL I INŻYNIERIA CECH NA CIĄGŁEJ SIATCE 1H
def load_and_engineer_features() -> tuple[pd.DataFrame, list[str]]:
    print("1. Pobieranie danych szeregów czasowych z PostgreSQL...")
    engine = create_engine(DATABASE_URL)
    query = """
        SELECT timestamp, pm10, no2, temperature, humidity, wind_speed, wind_x, wind_y, pressure
        FROM air_quality_measurements
        ORDER BY timestamp ASC;
    """
    df = pd.read_sql(query, con=engine)
    if df.empty:
        raise RuntimeError("Tabela air_quality_measurements jest pusta. Załaduj dane historyczne (load_to_postgres.py).")

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.drop_duplicates(subset=["timestamp"]).set_index("timestamp").sort_index()

    # Wymuszamy ciągłą siatkę godzinową, aby luki w odczytach GIOŚ nie sklejały odległych dat
    full_range = pd.date_range(start=df.index.min(), end=df.index.max(), freq="1h")
    df = df.reindex(full_range)
    df.index.name = "timestamp"

    print(f"2. Generowanie cech czasowych, opóźnieniowych i kroczących (siatka: {len(df)} godz.)...")
    hour = df.index.hour
    day_of_year = df.index.day_of_year

    df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    df["day_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    df["day_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)

    # Cechy opóźnione (Lags) liczone ściśle po prawdziwych godzinach
    for col in ["pm10", "no2", "temperature", "wind_speed"]:
        df[f"{col}_lag1"] = df[col].shift(1)
        df[f"{col}_lag2"] = df[col].shift(2)
        df[f"{col}_lag24"] = df[col].shift(24)

    # Statystyki kroczące z shift(1) (brak wycieku danych z godziny docelowej)
    for col in ["pm10", "no2"]:
        df[f"{col}_roll6_mean"] = df[col].shift(1).rolling(window=6, min_periods=6).mean()
        df[f"{col}_roll24_mean"] = df[col].shift(1).rolling(window=24, min_periods=24).mean()
        df[f"{col}_roll24_std"] = df[col].shift(1).rolling(window=24, min_periods=24).std()

    feature_cols = [c for c in df.columns if c not in TARGETS]
    print(f"   Wygenerowano {len(feature_cols)} cech wejściowych.")
    return df, feature_cols


# 2. BUDOWA SEKWENCJI Z ZACHOWANIEM CIĄGŁOŚCI OKNA 24H
class TimeSeriesDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def build_valid_sequences(
    features_scaled: np.ndarray,
    targets_scaled: np.ndarray,
    timestamps: pd.DatetimeIndex,
    lookback: int,
) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """Tworzy okna o długości `lookback`, odrzucając sekwencje zawierające brakujące godziny (NaN)."""
    X_seq, y_seq, valid_ts = [], [], []
    for i in range(len(features_scaled) - lookback):
        window_x = features_scaled[i : i + lookback]
        target_y = targets_scaled[i + lookback]
        if not np.isnan(window_x).any() and not np.isnan(target_y).any():
            X_seq.append(window_x)
            y_seq.append(target_y)
            valid_ts.append(timestamps[i + lookback])
    return np.array(X_seq), np.array(y_seq), pd.DatetimeIndex(valid_ts)


# 3. ARCHITEKTURA SIECI NEURONOWEJ PYTORCH LSTM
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


# 4. GENEROWANIE RZECZYWISTYCH WYKRESÓW DO PRACY DYPLOMOWEJ
def save_training_plots(train_losses: list[float], val_losses: list[float], xgb_model: xgb.XGBRegressor):
    # Wykres 1: Krzywa uczenia LSTM
    plt.figure(figsize=(9, 5), dpi=300)
    epochs_range = range(1, len(train_losses) + 1)
    plt.plot(epochs_range, train_losses, label="Strata treningowa (Train MSE)", color="#2563eb", linewidth=2)
    plt.plot(epochs_range, val_losses, label="Strata walidacyjna (Val MSE)", color="#dc2626", linewidth=2, linestyle="--")
    plt.title("Przebieg procesu uczenia sieci PyTorch LSTM (Łomża)", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Epoka (Epoch)", fontsize=11)
    plt.ylabel("Funkcja straty (MSE)", fontsize=11)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "lstm_training_loss.png")
    plt.close()

    # Wykres 2: Ważność cech w modelu XGBoost dla PM10
    plt.figure(figsize=(9, 5), dpi=300)
    xgb.plot_importance(
        xgb_model,
        max_num_features=10,
        importance_type="gain",
        color="#2563eb",
        height=0.55,
        title=None,
    )
    plt.title("Istotność cech w modelu referencyjnym XGBoost (PM10)", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Średni zysk informacyjny (Gain)", fontsize=11)
    plt.ylabel("Cecha wejściowa", fontsize=11)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "xgb_feature_importance.png")
    plt.close()


# 5. GŁÓWNY POTOK TRENINGU I EWALUACJI
def main():
    set_seed()
    df, feature_cols = load_and_engineer_features()

    # Wyznaczamy granice 70% / 15% / 15% na podstawie rzeczywistych, kompletnych pomiarów
    # (chroni podział przed wielomiesięczną luką między archiwum a bieżącymi danymi z 2026 r.)
    valid_timestamps = df.dropna(subset=feature_cols + TARGETS).index
    if len(valid_timestamps) < 100:
        raise RuntimeError(
            f"Zbyt mało kompletnych wierszy treningowych ({len(valid_timestamps)}). "
            "Upewnij się, że w PostgreSQL znajduje się pełny zbiór historyczny."
        )

    train_cutoff_ts = valid_timestamps[int(len(valid_timestamps) * 0.70)]
    val_cutoff_ts = valid_timestamps[int(len(valid_timestamps) * 0.85)]

    df_train = df.loc[:train_cutoff_ts]
    df_val = df.loc[train_cutoff_ts + pd.Timedelta(hours=1) : val_cutoff_ts]
    df_test = df.loc[val_cutoff_ts + pd.Timedelta(hours=1) :]

    # Kompletne wiersze bez braków dla modeli tablicowych (XGBoost) i dopasowania skalerów
    train_clean = df_train.dropna(subset=feature_cols + TARGETS)
    val_clean = df_val.dropna(subset=feature_cols + TARGETS)

    if len(train_clean) < 100:
        raise RuntimeError(
            f"Zbyt mało kompletnych wierszy treningowych ({len(train_clean)}). "
            "Upewnij się, że w PostgreSQL znajduje się pełny zbiór historyczny."
        )

    print(f"\n3. Podział chronologiczny (kompletne próbki):")
    print(f"   Train: {len(train_clean)} | Val: {len(val_clean)} | Zakres testowy: {df_test.index.min()} -> {df_test.index.max()}")

    # --- MODEL 1: XGBOOST ---
    print(f"\n4. Trenowanie modeli referencyjnych XGBoost ({', '.join(t.upper() for t in TARGETS)})...")
    xgb_models = {}
    for target in TARGETS:
        model = xgb.XGBRegressor(
            n_estimators=500,
            learning_rate=0.03,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            early_stopping_rounds=30,
            random_state=RANDOM_SEED,
        )
        model.fit(
            train_clean[feature_cols],
            train_clean[target],
            eval_set=[(val_clean[feature_cols], val_clean[target])],
            verbose=False,
        )
        xgb_models[target] = model

    # --- MODEL 2: PYTORCH LSTM ---
    print(f"\n5. Trenowanie sieci głębokiej PyTorch LSTM (urządzenie: {DEVICE})...")
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()

    # Skalery dopasowywane WYŁĄCZNIE na zbiorze treningowym (brak data leakage)
    scaler_X.fit(train_clean[feature_cols])
    scaler_y.fit(train_clean[TARGETS])

    X_train_seq, y_train_seq, _ = build_valid_sequences(
        scaler_X.transform(df_train[feature_cols]),
        scaler_y.transform(df_train[TARGETS]),
        df_train.index,
        LOOKBACK_WINDOW,
    )
    X_val_seq, y_val_seq, _ = build_valid_sequences(
        scaler_X.transform(df_val[feature_cols]),
        scaler_y.transform(df_val[TARGETS]),
        df_val.index,
        LOOKBACK_WINDOW,
    )
    X_test_seq, _, test_timestamps = build_valid_sequences(
        scaler_X.transform(df_test[feature_cols]),
        scaler_y.transform(df_test[TARGETS]),
        df_test.index,
        LOOKBACK_WINDOW,
    )

    print(f"   Ciągłe sekwencje 24h -> Train: {len(X_train_seq)} | Val: {len(X_val_seq)} | Test: {len(X_test_seq)}")

    train_loader = DataLoader(TimeSeriesDataset(X_train_seq, y_train_seq), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TimeSeriesDataset(X_val_seq, y_val_seq), batch_size=BATCH_SIZE, shuffle=False)

    model_lstm = AirQualityLSTM(
        input_dim=len(feature_cols),
        hidden_dim=64,
        num_layers=2,
        output_dim=len(TARGETS),
    ).to(DEVICE)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model_lstm.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)

    lstm_weights_path = SAVED_MODELS_DIR / "best_lstm_model.pt"
    best_val_loss = float("inf")
    train_losses, val_losses = [], []

    for epoch in range(1, EPOCHS + 1):
        model_lstm.train()
        train_loss = 0.0
        for b_X, b_y in train_loader:
            b_X, b_y = b_X.to(DEVICE), b_y.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model_lstm(b_X), b_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model_lstm.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item() * b_X.size(0)
        train_loss /= len(train_loader.dataset)

        model_lstm.eval()
        val_loss = 0.0
        with torch.no_grad():
            for b_X, b_y in val_loader:
                b_X, b_y = b_X.to(DEVICE), b_y.to(DEVICE)
                val_loss += criterion(model_lstm(b_X), b_y).item() * b_X.size(0)
        val_loss /= len(val_loader.dataset)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model_lstm.state_dict(), lstm_weights_path)

        if epoch % 5 == 0 or epoch == 1:
            print(f"   Epoka {epoch:02d}/{EPOCHS:02d} | Train Loss: {train_loss:.5f} | Val Loss: {val_loss:.5f}")

    # --- PORÓWNANIE METRYK NA IDENTYCZNYM ZBIORZE TESTOWYM ---
    model_lstm.load_state_dict(torch.load(lstm_weights_path, map_location=DEVICE, weights_only=True))
    model_lstm.eval()

    with torch.no_grad():
        X_test_tensor = torch.tensor(X_test_seq, dtype=torch.float32).to(DEVICE)
        lstm_preds_scaled = model_lstm(X_test_tensor).cpu().numpy()

    lstm_preds = scaler_y.inverse_transform(lstm_preds_scaled)

    # Ewaluacja XGBoost na dokładnie tych samych znacznikach czasu co LSTM
    df_test_aligned = df_test.loc[test_timestamps]
    y_test_actual = df_test_aligned[TARGETS].values

    print("\n=========================================================================")
    print(f"      PORÓWNANIE METRYK MODELI NA ZBIORZE TESTOWYM (N = {len(test_timestamps)} próbek)")
    print("=========================================================================")

    metrics_records = []
    for idx, target in enumerate(TARGETS):
        actual = y_test_actual[:, idx]
        p_xgb = np.maximum(0.0, xgb_models[target].predict(df_test_aligned[feature_cols]))
        p_lstm = np.maximum(0.0, lstm_preds[:, idx])

        metrics_records.append({
            "Parametr": target.upper(),
            "XGB_MAE": round(float(mean_absolute_error(actual, p_xgb)), 2),
            "XGB_RMSE": round(float(math.sqrt(mean_squared_error(actual, p_xgb))), 2),
            "XGB_R2": round(float(r2_score(actual, p_xgb)), 3),
            "LSTM_MAE": round(float(mean_absolute_error(actual, p_lstm)), 2),
            "LSTM_RMSE": round(float(math.sqrt(mean_squared_error(actual, p_lstm))), 2),
            "LSTM_R2": round(float(r2_score(actual, p_lstm)), 3),
        })

    print(pd.DataFrame(metrics_records).to_string(index=False))
    print("=========================================================================\n")

    # Zapis modeli, skalerów i metadanych do katalogu saved_models/
    joblib.dump(xgb_models["pm10"], SAVED_MODELS_DIR / "xgb_pm10.joblib")
    joblib.dump(xgb_models["no2"], SAVED_MODELS_DIR / "xgb_no2.joblib")
    joblib.dump(scaler_X, SAVED_MODELS_DIR / "scaler_X.joblib")
    joblib.dump(scaler_y, SAVED_MODELS_DIR / "scaler_y.joblib")

    metadata = {
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "targets": TARGETS,
        "feature_cols": feature_cols,
        "lookback_window": LOOKBACK_WINDOW,
        "lstm_params": {"input_dim": len(feature_cols), "hidden_dim": 64, "num_layers": 2, "output_dim": len(TARGETS)},
        "test_metrics": metrics_records,
    }
    with open(SAVED_MODELS_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    save_training_plots(train_losses, val_losses, xgb_models["pm10"])
    print(f"Zapisano komplet modeli i wykresów w katalogu: {SAVED_MODELS_DIR}")


if __name__ == "__main__":
    main()