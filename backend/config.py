import os
from pathlib import Path
from dotenv import load_dotenv

# Ścieżka do głównego katalogu projektu (jeden poziom wyżej niż backend/)
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / "Dane.env")

# Konfiguracja PostgreSQL (ujednolicony sterownik psycopg v3 dla całego projektu)
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD", "")
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_NAME = os.getenv("DB_NAME", "air_quality_lomza")

DATABASE_URL = f"postgresql+psycopg://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

# Konfiguracja stacji GIOŚ oraz współrzędnych Łomży
GIOS_API_URL = "https://api.gios.gov.pl/pjp-api/v1/rest"
GIOS_STATION_ID = int(os.getenv("GIOS_STATION_ID", "618"))
GIOS_STATION_NAME = os.getenv("GIOS_STATION_NAME", "Łomża, ul. Sikorskiego")
TARGET_PARAMS = ["PM10", "NO2"]

LOMZA_LAT = float(os.getenv("LOMZA_LAT", "53.1783"))
LOMZA_LON = float(os.getenv("LOMZA_LON", "22.0594"))

# Katalogi na dane i wytrenowane modele
DATA_DIR = Path(__file__).resolve().parent / "data"
SAVED_MODELS_DIR = Path(__file__).resolve().parent / "saved_models"
SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)