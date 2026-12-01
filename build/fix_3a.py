"""3A.gpx -> формат как у остальных треков, без дублей и скачков высоты.

Что делает:
  1. сохраняет исходник в build/cache/3A_raw.gpx (один раз);
  2. убирает подряд идущие точки с одинаковыми координатами;
  3. на участке 0,54-0,80 км, где 3А идёт по коридору трассы 5,
     подмешивает высоту трассы 5 (плавно, по расстоянию до неё);
  4. на участке 1,60-1,90 км (скачок барометра +6,7 / -11,3 м)
     берёт форму рельефа (DEM) и плавно приводит её к высоте трека;
  5. пишет простой GPX (trkpt lat/lon/ele/time, без extensions)
     с именем «Дистанция 3А»;
  6. переименовывает треки в 2.gpx, 3B.gpx, 5.gpx (с бэкапами).
"""
import shutil
from xml.etree import ElementTree as ET

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from common import CACHE, ROOT, load_dem, merc

SRC = ROOT / "3A.gpx"
RAW = CACHE / "3A_raw.gpx"
STAMP = CACHE / "3A_src.stamp"
NS = "{http://www.topografix.com/GPX/1/1}"


def read_points(path):
    root = ET.parse(path).getroot()
    return [(float(p.get("lat")), float(p.get("lon")),
             float(p.findtext(NS + "ele") or 0.0), p.findtext(NS + "time"))
            for p in root.iter(NS + "trkpt")]


def read_track(path):
    root = ET.parse(path).getroot()
    return np.array([[float(p.get("lat")), float(p.get("lon")),
                      float(p.findtext(NS + "ele") or 0.0)]
                     for p in root.iter(NS + "trkpt")], dtype=float)


def smoothstep(v):
    v = np.clip(v, 0.0, 1.0)
    return v * v * (3.0 - 2.0 * v)


def block(s, lo, hi, ramp):
    return smoothstep((s - lo) / ramp) * smoothstep((hi - s) / ramp)


def terrain(lat, lon, sigma=5.0):
    """Высота рельефа (DEM z15) в точках трека, слегка сглаженная."""
    d = load_dem()
    f = RegularGridInterpolator((d["lat"], d["lon"]), d["ele"],
                                bounds_error=False, fill_value=np.nan)
    z = f(np.column_stack([lat, lon]))
    z = np.where(np.isnan(z), np.nanmedian(z), z)
    return gaussian_filter1d(z, sigma, mode="nearest")


def write_gpx(path, lat, lon, ele, times):
    lines = ['<?xml version="1.0" encoding="utf-8"?>\n',
             '<gpx creator="Garmin Desktop App" version="1.1" '
             'xmlns="http://www.topografix.com/GPX/1/1">\n',
             '  <metadata>\n',
             f'    <time>{times[0]}</time>\n',
             f'    <bounds minlat="{lat.min():.9f}" minlon="{lon.min():.9f}" '
             f'maxlat="{lat.max():.9f}" maxlon="{lon.max():.9f}"/>\n',
             '  </metadata>\n',
             '  <trk>\n    <name>Дистанция 3А</name>\n    <trkseg>\n']
    for la, lo, el, t in zip(lat, lon, ele, times):
        stamp = f'<time>{t}</time>' if t else ''
        lines.append(f'      <trkpt lat="{la:.9f}" lon="{lo:.9f}">'
                     f'<ele>{el:.1f}</ele>{stamp}</trkpt>\n')
    lines += ['    </trkseg>\n  </trk>\n</gpx>\n']
    path.write_text("".join(lines), encoding="utf-8")


def rename_track(path, old, new):
    if not path.exists():
        return
    txt = path.read_text(encoding="utf-8-sig")
    tag = f"<name>{old}</name>"
    if tag not in txt:
        print(f'{path.name}: «{old}» не найден')
        return
    bak = CACHE / f"{path.stem}_raw.gpx"
    if not bak.exists():
        shutil.copy2(path, bak)
    path.write_text(txt.replace(tag, f"<name>{new}</name>"), encoding="utf-8-sig")
    print(f'{path.name}: «{old}» -> «{new}»')


def main():
    sig = f"{SRC.stat().st_size}:{SRC.stat().st_mtime_ns}"
    stamp = STAMP.read_text().strip() if STAMP.exists() else None
    if not RAW.exists() or (stamp is not None and stamp != sig):
        shutil.copy2(SRC, RAW)
        print("новый исходник ->", RAW.name)

    pts = read_points(RAW)
    lat = np.array([p[0] for p in pts])
    lon = np.array([p[1] for p in pts])
    ele = np.array([p[2] for p in pts])
    times = [p[3] for p in pts]

    x, y = merc(lat, lon)
    step = np.hypot(np.diff(x), np.diff(y))
    keep = np.concatenate([[True], step > 0.1])
    lat, lon, ele = lat[keep], lon[keep], ele[keep]
    times = [t for t, k in zip(times, keep) if k]
    x, y = x[keep], y[keep]
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    print(f"точек {len(pts)} -> {len(lat)} (убраны дубли)")

    # высота трассы 5 на общем коридоре
    t5 = read_track(ROOT / "5.gpx")
    x5, y5 = merc(t5[:, 0], t5[:, 1])
    d5, i5 = cKDTree(np.column_stack([x5, y5])).query(np.column_stack([x, y]))
    w5 = np.clip((8.0 - d5) / 6.0, 0.0, 1.0) * block(s, 540.0, 800.0, 40.0)
    ele = (1.0 - w5) * ele + w5 * t5[i5, 2]
    print(f"высота трассы 5 подмешана на {int((w5 > 0.5).sum())} точках")

    # остаточный излом на выходе из коридора
    ele_cor = gaussian_filter1d(ele, 5.0, mode="nearest")
    ele = (1.0 - block(s, 540.0, 820.0, 40.0)) * ele + block(s, 540.0, 820.0, 40.0) * ele_cor

    # Ступени 1,68 и 1,81 км: скачок барометра (+6,7 и -11,3 м) на плато,
    # которое завышено на ~5 м. Рельеф (DEM z15, подтверждено SRTM30m) там
    # плавный холм с вершиной ~113 м, поэтому линейная замена неверна:
    # берём форму рельефа и плавно приводим её к высоте трека по краям.
    dem = terrain(lat, lon)
    lo, hi, ramp = 1600.0, 1900.0, 80.0
    i0 = int(np.searchsorted(s, lo + ramp))
    i1 = int(np.searchsorted(s, hi - ramp))
    o0 = float(np.median(ele[i0 - 40:i0] - dem[i0 - 40:i0]))
    o1 = float(np.median(ele[i1:i1 + 40] - dem[i1:i1 + 40]))
    seam = dem + o0 + (o1 - o0) * (s - s[i0]) / (s[i1] - s[i0])
    w2 = block(s, lo, hi, ramp)
    ele = (1.0 - w2) * ele + w2 * seam
    print(f"участок 1,56-1,96 км: рельеф, смещение {o0:+.1f} -> {o1:+.1f} м")

    write_gpx(SRC, lat, lon, ele, times)
    STAMP.write_text(f"{SRC.stat().st_size}:{SRC.stat().st_mtime_ns}")

    # проверка записанного файла
    from process_tracks import resample, total_climb
    ss, _x, _y, e = resample(read_track(SRC))
    de = np.abs(np.diff(e))
    print(f"3А: {len(lat)} точек, {ss[-1] / 1000:.2f} км, высоты {e.min():.1f}-{e.max():.1f} м")
    print(f"    TC {total_climb(e):.1f} м, макс. шаг {de.max():.2f} м на {ss[1] - ss[0]:.0f} м")
    i = int(np.argmax(de))
    print(f"    самый резкий шаг: {ss[i]:.0f} м ({e[i]:.1f} -> {e[i + 1]:.1f})")

    rename_track(ROOT / "2.gpx", "Дистанция 5Б", "Дистанция 2")
    rename_track(ROOT / "3B.gpx", "Дистанция 3", "Дистанция 3Б")
    rename_track(ROOT / "5.gpx", "Дистанция 5А", "Дистанция 5")


if __name__ == "__main__":
    main()
