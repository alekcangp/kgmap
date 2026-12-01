"""Скачивание спутниковой подложки (Esri World Imagery, z18) и склейка мозаики."""
import io
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor

import requests
from PIL import Image

from common import BBOX, CACHE, LAT0, LON0, M_PER_DEG_LAT, M_PER_DEG_LON, merc

Z = 18
TILE = 256
URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
TILE_DIR = CACHE / "sat_tiles"
MARGIN_M = 320.0        # запас по краям: панели карт шире BBOX и не должны упираться в край мозаики

# безоблачная мозаика Sentinel-2 (EOX) — источник лесных массивов для векторных подложек
S2_Z = 16
S2_URL = "https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2020_3857/default/g/{z}/{y}/{x}.jpg"
S2_DIR = CACHE / "s2_tiles"


def tile_xy(lon, lat, z=Z):
    n = 2 ** z
    x = (lon + 180.0) / 360.0 * n
    y = (1.0 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2.0 * n
    return x, y


def fetch(tx, ty, tries=5):
    p = TILE_DIR / str(Z) / str(tx) / f"{ty}.jpg"
    if p.exists():
        return Image.open(p).convert("RGB")
    p.parent.mkdir(parents=True, exist_ok=True)
    for i in range(tries):
        try:
            r = requests.get(URL.format(z=Z, x=tx, y=ty),
                             headers={"User-Agent": "Mozilla/5.0 ski-trail-poster/1.0"},
                             timeout=30)
            if r.status_code == 200 and r.headers.get("content-type", "").startswith("image"):
                p.write_bytes(r.content)
                return Image.open(io.BytesIO(r.content)).convert("RGB")
            print("  ->", tx, ty, r.status_code, flush=True)
        except Exception as exc:  # noqa: BLE001
            print("  retry", tx, ty, exc, flush=True)
        time.sleep(1.5 + 2 * i)
    raise RuntimeError(f"tile {tx}/{ty} недоступен")


def expanded_bbox():
    """BBOX плюс MARGIN_M по всем сторонам (в локальных метрах)."""
    xw, ys = merc(BBOX["south"], BBOX["west"])
    xe, yn = merc(BBOX["north"], BBOX["east"])
    return dict(south=LAT0 + (float(ys) - MARGIN_M) / M_PER_DEG_LAT,
                west=LON0 + (float(xw) - MARGIN_M) / M_PER_DEG_LON,
                north=LAT0 + (float(yn) + MARGIN_M) / M_PER_DEG_LAT,
                east=LON0 + (float(xe) + MARGIN_M) / M_PER_DEG_LON)


def fetch_s2(tx, ty, tries=5):
    p = S2_DIR / str(S2_Z) / str(tx) / f"{ty}.jpg"
    if p.exists():
        return Image.open(p).convert("RGB")
    p.parent.mkdir(parents=True, exist_ok=True)
    for i in range(tries):
        try:
            r = requests.get(S2_URL.format(z=S2_Z, x=tx, y=ty),
                             headers={"User-Agent": "Mozilla/5.0 ski-trail-poster/1.0"},
                             timeout=30)
            if r.status_code == 200 and r.headers.get("content-type", "").startswith("image"):
                p.write_bytes(r.content)
                return Image.open(io.BytesIO(r.content)).convert("RGB")
            print("  -> s2", tx, ty, r.status_code, flush=True)
        except Exception as exc:  # noqa: BLE001
            print("  retry s2", tx, ty, exc, flush=True)
        time.sleep(1.0 + 2 * i)
    raise RuntimeError(f"s2 tile {tx}/{ty} недоступен")


def main_s2():
    """Мозаика Sentinel-2 cloudless (EOX) для лесного слоя."""
    bb = expanded_bbox()
    x0f, y0f = tile_xy(bb["west"], bb["north"], S2_Z)
    x1f, y1f = tile_xy(bb["east"], bb["south"], S2_Z)
    tx0, ty0 = int(x0f), int(y0f)
    tx1, ty1 = int(x1f), int(y1f)
    w, h = (tx1 - tx0 + 1) * TILE, (ty1 - ty0 + 1) * TILE
    tiles = [(tx, ty) for tx in range(tx0, tx1 + 1) for ty in range(ty0, ty1 + 1)]
    print(f"sentinel-2 z{S2_Z}: тайлов {len(tiles)}, мозаика {w}x{h} px", flush=True)
    grid = Image.new("RGB", (w, h))
    with ThreadPoolExecutor(max_workers=12) as ex:
        for (tx, ty), img in zip(tiles, ex.map(lambda t: fetch_s2(*t), tiles)):
            grid.paste(img, ((tx - tx0) * TILE, (ty - ty0) * TILE))
    grid.save(CACHE / "s2.jpg", quality=94, subsampling=0)
    (CACHE / "s2_meta.json").write_text(json.dumps(
        dict(z=S2_Z, tile=TILE, tx0=tx0, ty0=ty0, width=w, height=h,
             attribution="Sentinel-2 cloudless (EOX) 2020")), encoding="utf-8")
    print("сохранено", CACHE / "s2.jpg", grid.size, flush=True)


def main():
    bb = expanded_bbox()
    x0f, y0f = tile_xy(bb["west"], bb["north"])
    x1f, y1f = tile_xy(bb["east"], bb["south"])
    tx0, ty0 = int(x0f), int(y0f)
    tx1, ty1 = int(x1f), int(y1f)
    w, h = (tx1 - tx0 + 1) * TILE, (ty1 - ty0 + 1) * TILE
    tiles = [(tx, ty) for tx in range(tx0, tx1 + 1) for ty in range(ty0, ty1 + 1)]
    print(f"спутник z{Z}: тайлов {len(tiles)}, мозаика {w}x{h} px", flush=True)
    grid = Image.new("RGB", (w, h))
    done = 0
    with ThreadPoolExecutor(max_workers=12) as ex:
        for (tx, ty), img in zip(tiles, ex.map(lambda t: fetch(*t), tiles)):
            grid.paste(img, ((tx - tx0) * TILE, (ty - ty0) * TILE))
            done += 1
            if done % 20 == 0:
                print(f"  {done}/{len(tiles)}", flush=True)
    grid.save(CACHE / "sat.jpg", quality=92, subsampling=0)
    (CACHE / "sat_meta.json").write_text(json.dumps(
        dict(z=Z, tile=TILE, tx0=tx0, ty0=ty0, width=w, height=h,
             attribution="Esri World Imagery")), encoding="utf-8")
    print("сохранено", CACHE / "sat.jpg", grid.size, flush=True)


if __name__ == "__main__":
    import sys

    if "s2" in sys.argv[1:]:
        main_s2()
    else:
        main()
