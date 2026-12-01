import os
import glob
import time
import requests
import pandas as pd
import numpy as np

# Konfiguracja ścieżek i koordynatów dla Łomży
DATA_DIR = "data/gios_raw"
LOMZA_LAT = 53.1783
LOMZA_LON = 22.0594


def parse_gios_excel(file_path: str, param_name: str) -> pd.DataFrame:
    """
    Wczytuje plik Excel z GIOŚ, przeszukuje 6 pierwszych wierszy metadanych
    w celu automatycznego odnalezienia kolumny ze stacji w Łomży.
    """
    file_name = os.path.basename(file_path)
    print(f" -> Przetwarzanie: {file_name} [{param_name}]...")
    
    try:
        # Odczyt pierwszych 6 wierszy nagłówkowych
        df_raw = pd.read_excel(file_path, header=None, engine="openpyxl")
        header_rows = df_raw.iloc[0:6]
        
        lomza_col_idx = None
        for col_idx in range(1, df_raw.shape[1]):
            col_metadata = " ".join(header_rows.iloc[:, col_idx].dropna().astype(str).values)
            if any(term in col_metadata for term in ["Łomża", "PdLomSikorsk", "Sikorskiego"]):
                lomza_col_idx = col_idx
                break
                
        if lomza_col_idx is None:
            print(f"   [OSTRZEŻENIE] Nie znaleziono kolumny dla Łomży w {file_name}")
            return pd.DataFrame()

        # Pobieramy wiersze od indeksu 6 (właściwe odczyty)
        data_df = df_raw.iloc[6:, [0, lomza_col_idx]].copy()
        data_df.columns = ["date", param_name]
        
        # Konwersja daty oraz zamiana ewentualnych przecinków dziesiętnych na kropki
        data_df["date"] = pd.to_datetime(data_df["date"], errors="coerce")
        data_df[param_name] = pd.to_numeric(
            data_df[param_name].astype(str).str.replace(",", "."), 
            errors="coerce"
        )
        
        # Odrzucenie wierszy z pustą datą i sortowanie chronologiczne
        data_df = data_df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
        print(f"   [OK] Pobrano {len(data_df)} wierszy z pliku {file_name}")
        return data_df

    except Exception as e:
        print(f"   [BŁĄD] Problem podczas odczytu pliku {file_name}: {e}")
        return pd.DataFrame()


def fetch_historical_weather(start_date: str, end_date: str) -> pd.DataFrame:
    """Pobiera historyczne dane meteorologiczne z Open-Meteo Archive API (w tym kierunek wiatru)."""
    print(f"\n3. Pobieram historię pogody z Open-Meteo ({start_date} do {end_date})...")
    url = (
        f"https://archive-api.open-meteo.com/v1/archive?"
        f"latitude={LOMZA_LAT}&longitude={LOMZA_LON}&"
        f"start_date={start_date}&end_date={end_date}&"
        f"hourly=temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,surface_pressure&"
        f"timezone=Europe%2FWarsaw"
    )
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()

    hourly = resp.json()["hourly"]
    weather_df = pd.DataFrame({
        "date": pd.to_datetime(hourly["time"]),
        "temperature": hourly["temperature_2m"],
        "humidity": hourly["relative_humidity_2m"],
        "wind_speed": hourly["wind_speed_10m"],
        "wind_direction": hourly["wind_direction_10m"], # Dodano kierunek wiatru
        "pressure": hourly["surface_pressure"]
    })
    weather_df["date"] = weather_df["date"].dt.tz_localize(None)
    return weather_df


def build_historical_dataset():
    print("=== ROZPOCZĘCIE TWORZENIA ZBIORU TRENINGOWEGO (2023–2025) ===")
    
    pm10_files = sorted(glob.glob(os.path.join(DATA_DIR, "*PM10_1g.xlsx")))
    no2_files = sorted(glob.glob(os.path.join(DATA_DIR, "*NO2_1g.xlsx")))

    if not pm10_files or not no2_files:
        print(f"[BŁĄD KRYTYCZNY] Brak plików PM10 lub NO2 w katalogu '{DATA_DIR}'.")
        return

    print("\n1. Wczytywanie i sczepianie plików PM10...")
    pm10_dfs = [parse_gios_excel(f, "PM10") for f in pm10_files]
    pm10_dfs = [df for df in pm10_dfs if not df.empty]
    df_pm10_all = pd.concat(pm10_dfs, ignore_index=True).drop_duplicates(subset=["date"])

    print("\n2. Wczytywanie i sczepianie plików NO2...")
    no2_dfs = [parse_gios_excel(f, "NO2") for f in no2_files]
    no2_dfs = [df for df in no2_dfs if not df.empty]
    df_no2_all = pd.concat(no2_dfs, ignore_index=True).drop_duplicates(subset=["date"])

    print("\n------------------------------------------------------------")
    print("Łączenie szeregów czasowych zanieczyszczeń...")
    air_df = pd.merge(df_pm10_all, df_no2_all, on="date", how="outer").sort_values("date").reset_index(drop=True)

    # Czyszczenie: Interpolacja liniowa dla krótkich braków w odczytach (maksymalnie 3 godziny z rzędu)
    air_df["PM10"] = air_df["PM10"].interpolate(method="linear", limit=3)
    air_df["NO2"] = air_df["NO2"].interpolate(method="linear", limit=3)

    start_str = air_df["date"].min().strftime("%Y-%m-%d")
    end_str = air_df["date"].max().strftime("%Y-%m-%d")

    # Pobieranie odpowiadających danych meteorologicznych
    weather_df = fetch_historical_weather(start_str, end_str)

    print("\n4. Łączenie zanieczyszczeń z danymi pogodowymi...")
    final_df = pd.merge(air_df, weather_df, on="date", how="inner")

    # 5. Inżynieria cech: Przeliczenie kierunku wiatru na wektory ortogonalne Wx, Wy
    print("5. Przeliczanie kierunku wiatru na wektory (wind_x, wind_y)...")
    if "wind_speed" in final_df.columns and "wind_direction" in final_df.columns:
        wd_rad = final_df["wind_direction"] * np.pi / 180
        final_df["wind_x"] = final_df["wind_speed"] * np.cos(wd_rad)
        final_df["wind_y"] = final_df["wind_speed"] * np.sin(wd_rad)
        final_df = final_df.drop(columns=["wind_direction"])

    output_csv = "data/lomza_historical_dataset_3y.csv"
    final_df.to_csv(output_csv, index=False)
    
    print("\n--- SUKCES! ZBIÓR DANYCH GOTOWY ---")
    print(f"Łączna liczba wierszy w zbiorze: {len(final_df)}")
    print(f"Zakres czasowy danych: od {final_df['date'].min()} do {final_df['date'].max()}")
    print("\nPierwsze 5 wierszy:")
    print(final_df.head())
    print(f"\nPlik został zapisany pod nazwą: {output_csv}")


if __name__ == "__main__":
    build_historical_dataset()