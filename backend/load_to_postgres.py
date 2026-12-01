import pandas as pd
import numpy as np
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.dialects.postgresql import insert

from config import DATABASE_URL, DATA_DIR, GIOS_STATION_ID, GIOS_STATION_NAME
from models import Base, AirQualityMeasurement

CSV_FILE = DATA_DIR / "lomza_historical_dataset_3y.csv"


def load_dataset_to_postgres():
    if not CSV_FILE.exists():
        print(f"[BŁĄD] Plik {CSV_FILE} nie istnieje!")
        return

    engine = create_engine(DATABASE_URL, echo=False)
    Base.metadata.create_all(engine)

    df = pd.read_csv(CSV_FILE)
    df["date"] = pd.to_datetime(df["date"])

    wind_dir_col = next((col for col in ["wind_direction", "wind_direction_10m", "wind_dir"] if col in df.columns), None)
    if "wind_x" not in df.columns and wind_dir_col is not None:
        wd_rad = np.deg2rad(df[wind_dir_col])
        df["wind_x"] = df["wind_speed"] * np.cos(wd_rad)
        df["wind_y"] = df["wind_speed"] * np.sin(wd_rad)
    elif "wind_x" not in df.columns:
        df["wind_x"] = np.nan
        df["wind_y"] = np.nan

    df = df.astype(object).where(pd.notnull(df), None)

    records = [
        {
            "timestamp": row["date"],
            "station_id": GIOS_STATION_ID,
            "station_name": GIOS_STATION_NAME,
            "pm10": row.get("PM10"),
            "no2": row.get("NO2"),
            "temperature": row.get("temperature"),
            "humidity": row.get("humidity"),
            "wind_speed": row.get("wind_speed"),
            "wind_x": row.get("wind_x"),
            "wind_y": row.get("wind_y"),
            "pressure": row.get("pressure"),
        }
        for _, row in df.iterrows()
    ]

    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()
    batch_size = 500
    try:
        for i in range(0, len(records), batch_size):
            batch = records[i : i + batch_size]
            stmt = insert(AirQualityMeasurement).values(batch)
            update_dict = {
                c.name: c for c in stmt.excluded if c.name not in ("id", "timestamp", "station_id")
            }
            upsert_stmt = stmt.on_conflict_do_update(index_elements=["timestamp"], set_=update_dict)
            session.execute(upsert_stmt)
            session.commit()

        count = session.query(AirQualityMeasurement).count()
        print(f"[SUKCES] Liczba rekordów w tabeli '{AirQualityMeasurement.__tablename__}': {count}")
    except Exception as e:
        session.rollback()
        print(f"[BŁĄD ZAPISU] {e}")
    finally:
        session.close()


if __name__ == "__main__":
    load_dataset_to_postgres()