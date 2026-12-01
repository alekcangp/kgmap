"""Общие настройки и геометрия постера."""
import math
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
CACHE = BUILD / "cache"
OUT = ROOT / "out"
CACHE.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

# --- лист ---
# постер 290 x 390 см; A4-листы повторяют графику листа 2450 x 3800 мм,
# поэтому эталонный размер можно переопределить переменными окружения
W_MM = float(os.environ.get("POSTER_W_MM", 2900.0))
H_MM = float(os.environ.get("POSTER_H_MM", 3900.0))

# --- объект ---
LAT0, LON0 = 55.3637, 73.2166
SITE_NAME = "КРУТАЯ ГОРКА"
SITE_CITY = "Омск, микрорайон Крутая Горка, ул. Полтавцева, 2/1"

# локальная равнопромежуточная проекция (ошибка < 0.1 % на 1.5 км)
M_PER_DEG_LON = 111320.0 * math.cos(math.radians(LAT0))
M_PER_DEG_LAT = 110574.0

# --- область данных ---
BBOX = dict(south=55.3520, west=73.2080, north=55.3660, east=73.2290)

# --- отметка «Вы здесь» (у западного торца здания базы, 74 м севернее старта)
HERE_LAT, HERE_LON = 55.364367, 73.216197
HERE_MAP_KEY = "5A"           # показываем только на основной карте

DISTANCES = [
    dict(key="1A", file="1A.gpx", label="1А", color="#E8590C", tile="T1", len_km=1.0),
    dict(key="1B", file="1B.gpx", label="1Б", color="#A61E4D", tile="T1", len_km=1.0),
    # дистанция 5Б — круг 2,5 км по треку 5B.gpx
    dict(key="5B", file="5B.gpx", label="5Б", color="#0B7285", tile="T4", len_km=2.5,
         trim_m=2440),
    dict(key="3A", file="3A.gpx", label="3А", color="#2F9E44", tile="T2", len_km=3.0),
    # 3Б — один круг «Тягуна»: запись содержит два одинаковых круга, второй
    # не нужен; берём первый круг и выбег к финишной створе из конца записи
    dict(key="3B", file="3B.gpx", label="3Б", color="#0C8599", tile="T4", len_km=1.5,
         lap_m=1480, tail_m=108),
    dict(key="5A", file="5A.gpx", label="5А", color="#6741D9", tile="T3", len_km=5.0),
]
DIST_BY_KEY = {d["key"]: d for d in DISTANCES}

# порядок дистанций в таблицах и профилях
DIST_VIEW = [DIST_BY_KEY[k] for k in ("1A", "1B", "3A", "3B", "5A", "5B")]

# --- палитра ---
COL_CLIMB = "#C92A2A"
COL_DESC = "#1971C2"
COL_FLAT = "#ADB5BD"
COL_INK = "#1A1D21"
COL_INK_SOFT = "#4A5259"
COL_RULE = "#C9CFD4"
COL_PAPER = "#FBFAF7"
COL_WATER = "#8FB6D3"
COL_FOREST = "#5C7A5C"
COL_FIELD = "#DCD9C6"
COL_BUILD = "#C9C3B8"


def merc(lat, lon):
    """lat/lon -> локальные метры."""
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    return (lon - LON0) * M_PER_DEG_LON, (lat - LAT0) * M_PER_DEG_LAT


def load_dem():
    """Мозаика высот: dict(lon=1d, lat=1d, ele=2d[lat, lon])."""
    z = np.load(CACHE / "dem.npz")
    return dict(lon=z["lon"], lat=z["lat"], ele=z["ele"].astype(float))
