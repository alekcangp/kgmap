"""Проверка PDF и подготовка JPEG-превью."""
import json
import math
import re

from PIL import Image

from common import CACHE, DISTANCES, OUT
from process_tracks import build_raw, total_climb

PDF = OUT / "ski_trails_poster_2900x3900.pdf"
PNG = OUT / "preview.png"
JPG = OUT / "ski_trails_poster_preview.jpg"
MM_PER_PT = 25.4 / 72.0

EXPECT = {"1А": (2, 2), "1Б": (0, 0), "5Б": (2, 2), "3А": (4, 4), "3Б": (2, 2),
          "5А": (6, 6)}
PARTS = {"1А": ["1↓", "7↑", "7↓", "8↑"]}


def main():
    raw = PDF.read_bytes()
    boxes = re.findall(rb"/MediaBox\s*\[\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*\]", raw)
    if not boxes:
        raise SystemExit("MediaBox не найден")
    x0, y0, x1, y1 = (float(v) for v in boxes[0])
    w_mm, h_mm = (x1 - x0) * MM_PER_PT, (y1 - y0) * MM_PER_PT
    pages = re.findall(rb"/Count (\d+)", raw)[:1]
    print(f"MediaBox: {w_mm:.1f} x {h_mm:.1f} мм; страниц: {pages}")
    assert abs(w_mm - 2900) < 2 and abs(h_mm - 3900) < 2, "неверный размер листа"

    fonts = {f.decode() for f in re.findall(rb"/BaseFont\s*/([A-Za-z0-9+#\-]+)", raw)}
    print("шрифты:", sorted(fonts), "| встроено:", raw.count(b"/FontFile2"),
          "| размер PDF:", f"{PDF.stat().st_size / 1e6:.1f} МБ")
    assert any("Arial" in f for f in fonts), "Arial не встроен"

    im = Image.open(PNG).convert("RGB")
    im.save(JPG, quality=88, optimize=True, progressive=True)
    print("превью:", JPG.name, im.size, f"{JPG.stat().st_size / 1e6:.1f} МБ")

    data = json.loads((CACHE / "tracks.json").read_text(encoding="utf-8"))
    segs = data["segments"]
    for typ, name, cnt in (("climb", "подъёмы", 8), ("descent", "спуски", 7)):
        nums = sorted(s["num"] for s in segs if s["type"] == typ)
        assert nums == list(range(1, cnt + 1)), f"{name}: номера {nums}"
    assert len(segs) == 15, f"склонов {len(segs)}"

    raw = build_raw(verbose=False)
    for d in DISTANCES:
        t = data["tracks"][d["key"]]
        climbs = [s for s in t["segments"] if s["dir"] == "up"]
        descents = [s for s in t["segments"] if s["dir"] == "down"]
        got = (len(climbs), len(descents))
        assert got == EXPECT[t["label"]], f'{t["label"]}: {got} вместо {EXPECT[t["label"]]}'
        tc = total_climb(raw[d["key"]]["e_raw"])
        assert abs(tc - t["tc"]) < 0.6, f'{t["label"]}: набор {t["tc"]} вместо {tc:.1f}'
        phds = [abs(s["phd"]) for s in t["segments"]]
        if climbs:
            assert abs(t["mc"] - max(s["phd"] for s in climbs)) < 0.05, \
                f'{t["label"]}: MC {t["mc"]} не совпадает с наибольшим склоном'
        nums = [f'{s["num"]}{"↑" if s["dir"] == "up" else "↓"}' for s in t["segments"]]
        if t["label"] in PARTS:
            assert nums == PARTS[t["label"]], f'{t["label"]}: участки {nums}'
        pts = t["pts"]
        gap = math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1])
        assert 30 <= gap <= 70, f'{t["label"]}: старт↔финиш {gap:.0f} м'
        if d.get("trim_m"):
            assert 2350 <= t["length_m"] <= 2500, f'{t["label"]}: длина {t["length_m"]}'
        if d.get("lap_m"):
            assert 1400 <= t["length_m"] <= 1750, f'{t["label"]}: длина {t["length_m"]}'
        print(f'{t["label"]:>3}: {t["length_m"] / 1000:.2f} км (номинал '
              f'{t["length_nom"] / 1000:.1f})  {got[0]}↑/{got[1]}↓  '
              f'набор {t["tc"]:.0f} м (профиль {tc:.1f})  старт↔финиш {gap:.0f} м  '
              f'участки {nums}  OK')


if __name__ == "__main__":
    main()
