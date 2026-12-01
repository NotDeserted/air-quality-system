from sqlalchemy import Column, Integer, Float, DateTime, String, Index
from sqlalchemy.orm import declarative_base

# Obiekt Base, który musi istnieć w tym pliku, aby load_to_postgres.py mógł go zaimportować
Base = declarative_base()

class AirQualityMeasurement(Base):
    __tablename__ = "air_quality_measurements"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, nullable=False, unique=True, index=True)
    station_id = Column(Integer, nullable=False, default=618)
    station_name = Column(String, nullable=False, default="Łomża, ul. Sikorskiego")
    
    # Zanieczyszczenia
    pm10 = Column(Float, nullable=True)
    no2 = Column(Float, nullable=True)
    
    # Pogoda
    temperature = Column(Float, nullable=True)
    humidity = Column(Float, nullable=True)
    pressure = Column(Float, nullable=True)
    
    # Wiatr - zachowujemy prędkość dla UI, dodajemy wektory dla AI
    wind_speed = Column(Float, nullable=True)
    wind_x = Column(Float, nullable=True)
    wind_y = Column(Float, nullable=True)

    __table_args__ = (
        Index("idx_station_timestamp", "station_id", "timestamp"),
    )