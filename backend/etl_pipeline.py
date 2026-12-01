import time
import logging
import requests
import numpy as np
import pandas as pd
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from sqlalchemy import create_engine, func
from sqlalchemy.orm import sessionmaker
from sqlalchemy.dialects.postgresql import insert

from config import (
    DATABASE_URL,
    GIOS_API_URL,
    GIOS_STATION_ID,
    GIOS_STATION_NAME,
    TARGET_PARAMS,
    LOMZA_LAT,
    LOMZA_LON,
)
from models import Base, AirQualityMeasurement

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def create_robust_session() -> requests.Session:
    """Tworzy sesję HTTP z automatycznym ponawianiem prób dla błędów sieciowych i 429/5xx."""
    session = requests.Session()
    session.headers.update({
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/128.0.0.0 Safari/537.36"
        ),
        "Accept": "application/ld+json, application/json, */*",
    })
    retry_strategy = Retry(
        total=3,
        backoff_factor=1.5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def extract_list_from_jsonld(payload: dict | list, expected_key_fragment: str) -> list:
    """Wyciąga listę rekordów ze struktury JSON-LD zwracanej przez GIOŚ API v1."""
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key, value in payload.items():
            if expected_key_fragment.lower() in key.lower() and isinstance(value, list):
                return value
        for value in payload.values():
            if isinstance(value, list):
                return value
    return []


def get_station_sensors(session: requests.Session, station_id: int) -> list[dict]:
    """Pobiera listę stanowisk pomiarowych dla stacji w Łomży."""
    url = f"{GIOS_API_URL}/station/sensors/{station_id}?page=0&size=50"
    resp = session.get(url, timeout=20)
    resp.raise_for_status()

    sensors_raw = extract_list_from_jsonld(resp.json(), "Lista stanowisk")
    parsed_sensors = []
    for s in sensors_raw:
        s_id = s.get("Identyfikator stanowiska") or s.get("id")
        p_code = (
            s.get("Wskaźnik - kod")
            or s.get("Kod wskaźnika")
            or (s.get("param", {}) or {}).get("paramCode")
        )
        parsed_sensors.append({"id": s_id, "code": p_code})
    return parsed_sensors


def fetch_gios_measurements(session: requests.Session) -> pd.DataFrame:
    """Pobiera bieżące pomiary godzinowe (do 3 dób wstecz) dla PM10 oraz NO2."""
    all_sensors = get_station_sensors(session, GIOS_STATION_ID)
    candidate_sensors = [s for s in all_sensors if s["code"] in TARGET_PARAMS]

    df_dict: dict[str, pd.DataFrame] = {}
    for sensor in candidate_sensors:
        param = sensor["code"]
        sensor_id = sensor["id"]
        if param in df_dict:
            continue

        url = f"{GIOS_API_URL}/data/getData/{sensor_id}?page=0&size=100"
        resp = session.get(url, timeout=20)
        if resp.status_code != 200:
            logger.warning("Stanowisko %s (%s) zwróciło HTTP %s.", sensor_id, param, resp.status_code)
            continue

        values_list = extract_list_from_jsonld(resp.json(), "Lista danych")
        if not values_list:
            continue

        df = pd.DataFrame(values_list)
        date_col = next((c for c in ["Data", "date"] if c in df.columns), None)
        val_col = next((c for c in ["Wartość", "value"] if c in df.columns), None)
        if not date_col or not val_col:
            continue

        df = df[[date_col, val_col]].rename(columns={date_col: "timestamp", val_col: param.lower()})
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df[param.lower()] = pd.to_numeric(df[param.lower()], errors="coerce")

        # Odrzucamy rekordy bez daty/wartości oraz niefizyczne wartości ujemne
        df = df.dropna(subset=["timestamp", param.lower()])
        df = df[df[param.lower()] >= 0.0].drop_duplicates(subset=["timestamp"])

        if not df.empty:
            logger.info("GIOŚ: pobrano %d poprawnych rekordów dla %s.", len(df), param)
            df_dict[param] = df

        time.sleep(0.3)

    if not df_dict:
        raise RuntimeError("Żadne stanowisko GIOŚ nie zwróciło poprawnych danych.")

    dfs = list(df_dict.values())
    merged_gios = dfs[0]
    for next_df in dfs[1:]:
        merged_gios = pd.merge(merged_gios, next_df, on="timestamp", how="outer")

    # Upewniamy się, że obie kolumny istnieją, nawet jeśli jeden z czujników miał awarię
    for col in ["pm10", "no2"]:
        if col not in merged_gios.columns:
            merged_gios[col] = np.nan

    return merged_gios.sort_values("timestamp").reset_index(drop=True)


def fetch_weather_data(session: requests.Session) -> pd.DataFrame:
    """Pobiera godzinowe dane meteorologiczne z Open-Meteo dopasowane do okna ostatnich 3 dób."""
    url = (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude={LOMZA_LAT}&longitude={LOMZA_LON}&"
        f"past_days=3&forecast_days=1&"
        f"hourly=temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,surface_pressure&"
        f"timezone=Europe%2FWarsaw"
    )
    resp = session.get(url, timeout=20)
    resp.raise_for_status()

    hourly = resp.json()["hourly"]
    weather_df = pd.DataFrame({
        "timestamp": pd.to_datetime(hourly["time"]).tz_localize(None),
        "temperature": hourly["temperature_2m"],
        "humidity": hourly["relative_humidity_2m"],
        "wind_speed": hourly["wind_speed_10m"],
        "wind_direction": hourly["wind_direction_10m"],
        "pressure": hourly["surface_pressure"],
    })

    # Przeliczenie kierunku wiatru (0-360 st.) na składowe ortogonalne (Wx, Wy)
    wd_rad = np.deg2rad(weather_df["wind_direction"])
    weather_df["wind_x"] = weather_df["wind_speed"] * np.cos(wd_rad)
    weather_df["wind_y"] = weather_df["wind_speed"] * np.sin(wd_rad)

    return weather_df.drop(columns=["wind_direction"])


def upsert_measurements(df: pd.DataFrame) -> int:
    """Zapisuje lub aktualizuje rekordy w PostgreSQL (idempotentny UPSERT)."""
    engine = create_engine(DATABASE_URL, pool_pre_ping=True)
    Base.metadata.create_all(engine)

    # Zamiana NaN/NaT na None przed zapisem do PostgreSQL
    clean_df = df.astype(object).where(pd.notnull(df), None)

    records = []
    for _, row in clean_df.iterrows():
        records.append({
            "timestamp": row["timestamp"],
            "station_id": GIOS_STATION_ID,
            "station_name": GIOS_STATION_NAME,
            "pm10": row.get("pm10"),
            "no2": row.get("no2"),
            "temperature": row.get("temperature"),
            "humidity": row.get("humidity"),
            "pressure": row.get("pressure"),
            "wind_speed": row.get("wind_speed"),
            "wind_x": row.get("wind_x"),
            "wind_y": row.get("wind_y"),
        })

    if not records:
        return 0

    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()
    try:
        stmt = insert(AirQualityMeasurement).values(records)
        upsert_stmt = stmt.on_conflict_do_update(
            index_elements=["timestamp"],
            set_={
                "station_id": stmt.excluded.station_id,
                "station_name": stmt.excluded.station_name,
                # COALESCE chroni istniejące w bazie pomiary przed nadpisaniem przez NULL przy opóźnieniu jednego czujnika
                "pm10": func.coalesce(stmt.excluded.pm10, AirQualityMeasurement.pm10),
                "no2": func.coalesce(stmt.excluded.no2, AirQualityMeasurement.no2),
                "temperature": func.coalesce(stmt.excluded.temperature, AirQualityMeasurement.temperature),
                "humidity": func.coalesce(stmt.excluded.humidity, AirQualityMeasurement.humidity),
                "pressure": func.coalesce(stmt.excluded.pressure, AirQualityMeasurement.pressure),
                "wind_speed": func.coalesce(stmt.excluded.wind_speed, AirQualityMeasurement.wind_speed),
                "wind_x": func.coalesce(stmt.excluded.wind_x, AirQualityMeasurement.wind_x),
                "wind_y": func.coalesce(stmt.excluded.wind_y, AirQualityMeasurement.wind_y),
            },
        )
        session.execute(upsert_stmt)
        session.commit()
        return len(records)
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def run_etl() -> bool:
    """Główny punkt wejścia potoku ETL."""
    session = create_robust_session()
    try:
        gios_df = fetch_gios_measurements(session)
        weather_df = fetch_weather_data(session)

        # Łączymy wszystkie godziny z pomiarami GIOŚ z odpowiadającą im pogodą
        merged_df = pd.merge(gios_df, weather_df, on="timestamp", how="left")
        saved_count = upsert_measurements(merged_df)

        latest_ts = merged_df["timestamp"].max()
        logger.info("ETL zakończony sukcesem. Zsynchronizowano %d rekordów (najnowszy: %s).", saved_count, latest_ts)
        return True
    except Exception as e:
        logger.error("Błąd krytyczny podczas wykonywania ETL: %s", e)
        return False


if __name__ == "__main__":
    run_etl()