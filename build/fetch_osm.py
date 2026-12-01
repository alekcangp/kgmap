"""Скачивание векторной подложки OpenStreetMap (Overpass) с повторами и зеркалами."""
import json
import time

import requests

from common import BBOX, CACHE

MIRRORS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]

BBOX_STR = f'{BBOX["south"]},{BBOX["west"]},{BBOX["north"]},{BBOX["east"]}'

QUERY = f"""
[out:json][timeout:90];
(
  way["natural"~"^(water|wood|scrub|grassland|wetland)$"]({BBOX_STR});
  way["landuse"~"^(forest|meadow|grass|farmland|residential|allotments|industrial|cemetery|recreation_ground|railway)$"]({BBOX_STR});
  way["leisure"~"^(park|pitch|sports_centre|playground|garden)$"]({BBOX_STR});
  way["waterway"]({BBOX_STR});
  way["building"]({BBOX_STR});
  way["highway"]({BBOX_STR});
  way["railway"]({BBOX_STR});
  way["power"="line"]({BBOX_STR});
  way["man_made"~"^(pier|tower)$"]({BBOX_STR});
  way["piste:type"]({BBOX_STR});
  way["route"="ski"]({BBOX_STR});
);
out geom;
"""

FIELDS = ("natural", "landuse", "leisure", "waterway", "building", "highway",
          "railway", "power", "man_made", "piste:type", "route", "surface", "name", "area")


def fetch():
    for url in MIRRORS:
        for attempt in range(3):
            try:
                print(f"  {url} попытка {attempt + 1}")
                r = requests.post(url, data={"data": QUERY},
                                  headers={"User-Agent": "ski-trail-poster/1.0"}, timeout=120)
                if r.status_code == 200 and r.text.lstrip().startswith("{"):
                    return r.json()
                print("   ->", r.status_code, r.text[:120].replace("\n", " "))
            except Exception as exc:  # noqa: BLE001
                print("   -> ошибка", exc)
            time.sleep(3 + attempt * 4)
    return None


def main():
    data = fetch()
    feats = []
    if data:
        for el in data.get("elements", []):
            geom = el.get("geometry")
            if not geom:
                continue
            tags = {k: v for k, v in el.get("tags", {}).items() if k in FIELDS}
            if not tags:
                continue
            feats.append(dict(
                type=el.get("type"),
                closed=bool(geom and geom[0] == geom[-1]),
                coords=[[p["lat"], p["lon"]] for p in geom],
                tags=tags,
            ))
    payload = dict(count=len(feats), features=feats)
    (CACHE / "osm.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"OSM объектов: {len(feats)}")


if __name__ == "__main__":
    main()
