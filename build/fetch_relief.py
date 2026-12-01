"""Скачивание реального рельефа (Terrarium DEM, z15) и сборка мозаики."""
import io
import math
import time

import numpy as np
import requests
from PIL import Image

from common import BBOX, CACHE

Z = 15
TILE = 256
URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"


def lonlat_to_pixel(lon, lat, z=Z):
    n = 2 ** z * TILE
    x = (lon + 180.0) / 360.0 * n
    y = (1.0 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2.0 * n
    return x, y


def fetch(tx, ty, tries=4):
    for i in range(tries):
        try:
            r = requests.get(URL.format(z=Z, x=tx, y=ty), timeout=45)
            if r.status_code == 200 and r.headers.get("content-type", "").startswith("image"):
                a = np.array(Image.open(io.BytesIO(r.content)).convert("RGB")).astype(np.float32)
                return a[:, :, 0] * 256.0 + a[:, :, 1] + a[:, :, 2] / 256.0 - 32768.0
        except Exception as exc:  # noqa: BLE001
            print("  retry", tx, ty, exc)
        time.sleep(2 + 3 * i)
    raise RuntimeError(f"tile {tx}/{ty} недоступен")


def main():
    x0, y0 = lonlat_to_pixel(BBOX["west"], BBOX["north"])
    x1, y1 = lonlat_to_pixel(BBOX["east"], BBOX["south"])
    tx0, ty0 = int(x0 // TILE), int(y0 // TILE)
    tx1, ty1 = int(x1 // TILE), int(y1 // TILE)
    w = (tx1 - tx0 + 1) * TILE
    h = (ty1 - ty0 + 1) * TILE
    print(f"DEM z{Z}: тайлы {tx0}..{tx1} x {ty0}..{ty1} -> {w}x{h} px")
    grid = np.zeros((h, w), np.float32)
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            grid[(ty - ty0) * TILE:(ty - ty0 + 1) * TILE,
                 (tx - tx0) * TILE:(tx - tx0 + 1) * TILE] = fetch(tx, ty)
            print(f"  tile {tx},{ty} ok")

    n = 2 ** Z * TILE
    lons = (np.arange(tx0 * TILE, (tx1 + 1) * TILE) + 0.5) / n * 360.0 - 180.0
    ys = (np.arange(ty0 * TILE, (ty1 + 1) * TILE) + 0.5) / n
    lats = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * ys))))

    np.savez_compressed(CACHE / "dem.npz", lon=lons, lat=lats, ele=grid)
    print(f"сохранено {CACHE / 'dem.npz'}  высоты {grid.min():.0f}..{grid.max():.0f} м")


if __name__ == "__main__":
    main()
