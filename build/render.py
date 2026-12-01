"""Компоновка и отрисовка постера 2900 x 3900 мм (палитра Okabe-Ito)."""
import gc
import json
import os
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import qrcode
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.textpath import TextPath
from matplotlib.ticker import FuncFormatter
from PIL import Image, ImageFilter
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

from common import (CACHE, COL_RULE, DIST_VIEW, H_MM, HERE_LAT, HERE_LON, HERE_MAP_KEY,
                    LAT0, LON0, M_PER_DEG_LAT, M_PER_DEG_LON, OUT, ROOT, SITE_CITY,
                    SITE_NAME, W_MM, load_dem, merc)

plt.rcParams.update({
    "font.family": "Arial",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

# --- пересчёт макета 3000 x 5000 мм в текущий размер листа ---
SX = W_MM / 3000.0
SY = H_MM / 5000.0
U = min(SX, SY)


def dx(v):
    """Горизонтальная координата/размер из макета 3000 мм."""
    return v * SX


def dy(v):
    """Вертикальная координата/размер из макета 5000 мм."""
    return v * SY


PT = 2.8346 * U
CAP = 3.94 * U

# --- подложка: relief | satellite | scheme; каталог вывода задаётся снаружи ---
BASEMAP = os.environ.get("BASEMAP", "light").strip().lower()
OUT_DIR = Path(os.environ.get("OUT_DIR", str(OUT))).resolve()
OUT_DIR.mkdir(parents=True, exist_ok=True)

# --- палитра Okabe-Ito ---
TRACK = "#FFDE1A"
CLIMB = "#D55E00"
DESCENT = "#0072B2"
FLAT = "#999999"
WATER = "#56B4E9"
FOREST = "#009E73"
FOREST_FILL = "#C6DFC0"
# цвет и прозрачность леса под каждую подложку: на белой — светло-зелёный, на рельефе — темнее фона
FOREST_STYLE = {"light": ("#C6DFC0", 0.82), "relief": ("#87AE80", 0.38),
                "scheme": ("#9CC095", 0.45)}
INK = "#000000"
INK_SOFT = "#4A5259"
PAPER = "#FFFFFF"
NAVY = "#14304A"
# градиент шапки: тёмный верх -> более светлый низ
NAVY_TOP = "#0E2036"
NAVY_BOT = "#27527A"
# горная панорама по низу шапки: задний (светлее) и передний (темнее) хребты
RIDGE_BACK = "#2C5C86"
RIDGE_FRONT = "#0E2740"
HERE_RED = "#CC1F1F"

# ориентация карт: юг вверху, север внизу (ось Y панели инвертирована).
# Цифры, подписи, стрелка севера и масштабная линейка рисуются отдельно
# и остаются читаемыми при любой ориентации.
FLIP_Y = True

M = dx(110.0)
HEADER = dict(x0=M, x1=W_MM - M, y0=dy(4500.0), y1=dy(4900.0))
BAND = dict(x0=M, x1=W_MM - M, y0=dy(110.0), y1=dy(1554.0))
GRID = [
    dict(id="T1", x0=M, x1=dx(1590.0), y0=dy(3460.0), y1=dy(4470.0)),
    dict(id="T2", x0=dx(1642.0), x1=W_MM - M, y0=dy(3460.0), y1=dy(4470.0)),
    dict(id="T3", x0=M, x1=dx(1590.0), y0=dy(1624.0), y1=dy(3420.0)),
    dict(id="T4", x0=dx(1642.0), x1=W_MM - M, y0=dy(1624.0), y1=dy(3420.0)),
]

NICE = [150, 175, 200, 225, 250, 275, 300, 325, 350, 375, 400, 425, 450, 475, 500, 550, 600,
        650, 700, 750, 800, 850, 900, 950, 1000, 1050, 1100, 1200, 1250, 1300, 1350, 1400,
        1500, 2000, 2500, 3000]


def T(ax, x, y, s, cap=20, weight="normal", color=INK, ha="left", va="baseline",
      rot=0.0, alpha=1.0, zorder=20, **kw):
    return ax.text(x, y, s, fontsize=cap * CAP, fontweight=weight, color=color, ha=ha,
                   va=va, rotation=rot, alpha=alpha, zorder=zorder,
                   rotation_mode="anchor", **kw)


# ---------------------------------------------------------------- рельеф
dem = load_dem()
_lat, _lon, _ele = dem["lat"], dem["lon"], dem["ele"]
if _lat[0] > _lat[-1]:
    _lat, _ele = _lat[::-1], _ele[::-1, :]
RGI = RegularGridInterpolator((_lat, _lon), _ele, bounds_error=False, fill_value=None)
ELE_SMOOTH = gaussian_filter(_ele, 1.0)


def hillshade(ele, dx, dy, az=315.0, alt=45.0):
    gy, gx = np.gradient(ele, dy, dx)
    nx, ny, nz = -gx, -gy, np.ones_like(ele)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz)
    a, z = np.radians(alt), np.radians(az)
    lx, ly, lz = -np.cos(a) * np.sin(z), np.cos(a) * np.cos(z), np.sin(a)
    return np.clip((nx * lx + ny * ly + nz * lz) / norm, 0.0, 1.0)


def relief_rgb(x0, x1, y0, y1, px=2800):
    py = max(64, int(px * (y1 - y0) / (x1 - x0)))
    gx = np.linspace(x0, x1, px, dtype=np.float32)
    gy = np.linspace(y0, y1, py, dtype=np.float32)
    # интерполяция полосами: пиковое ОЗУ не зависит от высоты панели
    E = np.empty((py, px), dtype=np.float32)
    step = 256
    for r0 in range(0, py, step):
        r1 = min(py, r0 + step)
        XX, YY = np.meshgrid(gx, gy[r0:r1])
        E[r0:r1] = RGI(np.stack([np.ravel(YY / M_PER_DEG_LAT + LAT0),
                                 np.ravel(XX / M_PER_DEG_LON + LON0)], axis=-1)).reshape(XX.shape)
        del XX, YY
    E = gaussian_filter(E, 0.8)
    sx, sy = (x1 - x0) / px, (y1 - y0) / py
    low = np.array([0.66, 0.75, 0.62], dtype=np.float32)
    mid = np.array([0.86, 0.90, 0.84], dtype=np.float32)
    high = np.array([1.0, 1.0, 0.985], dtype=np.float32)
    out = np.empty((py, px, 3), dtype=np.uint8)
    for r0 in range(0, py, step):
        r1 = min(py, r0 + step)
        band = E[r0:r1]
        sh = (0.58 * hillshade(band, sx, sy, 315) + 0.28 * hillshade(band, sx, sy, 45)
              + 0.14 * hillshade(band, sx, sy, 135))
        sh = np.clip((sh - 0.10) / 0.80, 0.0, 1.0) ** 0.82
        t = np.clip((band - 74.0) / 48.0, 0, 1)[..., None]
        tint = np.where(t < 0.5, low + (mid - low) * (t / 0.5),
                        mid + (high - mid) * ((t - 0.5) / 0.5))
        rgb = tint * (0.26 + 1.06 * sh)[..., None]
        rgb[..., 2] *= 1.0 + 0.10 * (1.0 - sh)
        rgb[..., 0] *= 1.0 - 0.06 * (1.0 - sh)
        np.clip(rgb, 0, 1, out=rgb)
        out[r0:r1] = (rgb * 255).astype(np.uint8)
    return out


# ---------------------------------------------------------------- спутник
def load_sat():
    meta = json.loads((CACHE / "sat_meta.json").read_text(encoding="utf-8"))
    img = np.asarray(Image.open(CACHE / "sat.jpg").convert("RGB"))
    return img, meta


SAT, SAT_META = (None, None)
if BASEMAP in ("satellite", "sat3d"):
    try:
        SAT, SAT_META = load_sat()
    except Exception as exc:  # noqa: BLE001
        print("спутник недоступен (%s), берём рельеф" % exc)
        BASEMAP = "relief"


def sat_rgb(x0, x1, y0, y1, px=3000):
    """Спутниковый снимок, приведённый к локальным метрам; чуть светлее и мягче."""
    py = max(64, int(px * (y1 - y0) / (x1 - x0)))
    gx = np.linspace(x0, x1, px, dtype=np.float64)
    gy = np.linspace(y0, y1, py, dtype=np.float64)
    n = 2 ** SAT_META["z"]
    t = SAT_META["tile"]
    lon = np.radians(gx / M_PER_DEG_LON + LON0)
    lat = np.radians(gy / M_PER_DEG_LAT + LAT0)
    tx = (np.degrees(lon) + 180.0) / 360.0 * n * t
    ty = (1.0 - np.log(np.tan(lat) + 1.0 / np.cos(lat)) / np.pi) / 2.0 * n * t
    MX, MY = np.meshgrid((tx - SAT_META["tx0"] * t).astype(np.float32),
                         (ty - SAT_META["ty0"] * t).astype(np.float32))
    out = np.empty((py, px, 3), dtype=np.float32)
    for c in range(3):
        out[..., c] = map_coordinates(SAT[..., c].astype(np.float32), [MY, MX],
                                      order=1, mode="nearest")
    gray = out.mean(axis=2, keepdims=True)
    out = out * 0.86 + gray * 0.14
    out = out * 0.90 + 255.0 * 0.10
    np.clip(out, 0, 255, out=out)
    return out.astype(np.uint8)


# ---------------------------------------------------------------- лес (Sentinel-2)
def load_forest():
    meta = json.loads((CACHE / "forest_meta.json").read_text(encoding="utf-8"))
    img = np.asarray(Image.open(CACHE / "forest.png").convert("L"))
    return img, meta


FOREST_MASK, FOREST_META = (None, None)
if BASEMAP in FOREST_STYLE:
    try:
        FOREST_MASK, FOREST_META = load_forest()
    except Exception as exc:  # noqa: BLE001
        print("маска леса недоступна (%s), лес берём только из OSM" % exc)


def forest_rgba(x0, x1, y0, y1, px=2400):
    """Полутоновая маска леса, приведённая к локальным метрам, в цвете подложки."""
    py = max(64, int(px * (y1 - y0) / (x1 - x0)))
    gx = np.linspace(x0, x1, px, dtype=np.float64)
    gy = np.linspace(y0, y1, py, dtype=np.float64)
    n = 2 ** FOREST_META["z"]
    t = FOREST_META["tile"]
    lon = np.radians(gx / M_PER_DEG_LON + LON0)
    lat = np.radians(gy / M_PER_DEG_LAT + LAT0)
    tx = (np.degrees(lon) + 180.0) / 360.0 * n * t
    ty = (1.0 - np.log(np.tan(lat) + 1.0 / np.cos(lat)) / np.pi) / 2.0 * n * t
    MX, MY = np.meshgrid((tx - FOREST_META["tx0"] * t).astype(np.float32),
                         (ty - FOREST_META["ty0"] * t).astype(np.float32))
    a = map_coordinates(FOREST_MASK.astype(np.float32), [MY, MX], order=1, mode="nearest")
    out = np.empty((py, px, 4), dtype=np.uint8)
    hex_col = FOREST_STYLE[BASEMAP][0].lstrip("#")
    out[..., 0], out[..., 1], out[..., 2] = (int(hex_col[0:2], 16), int(hex_col[2:4], 16),
                                            int(hex_col[4:6], 16))
    out[..., 3] = np.clip(a * FOREST_STYLE[BASEMAP][1], 0, 255).astype(np.uint8)
    return out


def dem_grid(x0, x1, y0, y1, px):
    """Высоты DEM на сетке панели (полосами, чтобы не раздувать ОЗУ)."""
    py = max(64, int(px * (y1 - y0) / (x1 - x0)))
    gx = np.linspace(x0, x1, px, dtype=np.float32)
    gy = np.linspace(y0, y1, py, dtype=np.float32)
    E = np.empty((py, px), dtype=np.float32)
    step = 256
    for r0 in range(0, py, step):
        r1 = min(py, r0 + step)
        XX, YY = np.meshgrid(gx, gy[r0:r1])
        E[r0:r1] = RGI(np.stack([np.ravel(YY / M_PER_DEG_LAT + LAT0),
                                 np.ravel(XX / M_PER_DEG_LON + LON0)], axis=-1)).reshape(XX.shape)
        del XX, YY
    return gaussian_filter(E, 0.8)


def light_rgb(x0, x1, y0, y1, px=2600):
    """Светлая векторная основа: бумага + очень мягкая отмывка склонов."""
    py = max(64, int(px * (y1 - y0) / (x1 - x0)))
    E = dem_grid(x0, x1, y0, y1, px)
    sx, sy = (x1 - x0) / px, (y1 - y0) / py
    sh = (0.62 * hillshade(E, sx, sy, 315) + 0.28 * hillshade(E, sx, sy, 45)
          + 0.10 * hillshade(E, sx, sy, 135))
    sh = gaussian_filter(sh, 1.2)
    shade = np.clip((sh - 0.15) / 0.70, 0.0, 1.0)
    f = 1.0 - 0.14 * (1.0 - shade)
    rgb = np.array([252.0, 252.0, 248.0], dtype=np.float32)[None, None, :] * f[..., None]
    rgb[..., 2] *= 1.010                      # тени чуть холоднее бумаги
    np.clip(rgb, 0.0, 255.0, out=rgb)
    return rgb.astype(np.uint8)


def sat3d_rgb(x0, x1, y0, y1, px=2800):
    """Спутник + отмывка рельефа: фактура леса уже на снимке, объём даёт светотень."""
    img = sat_rgb(x0, x1, y0, y1, px).astype(np.float32) / 255.0
    img = np.power(img, 0.58) * 1.34          # снимок тёмный: поднимаем к печатной яркости
    lum = img.mean(axis=2, keepdims=True)
    img = lum + (img - lum) * 1.22            # чуть больше цвета для печати
    np.clip(img, 0.0, 1.0, out=img)
    pil = Image.fromarray((img * 255).astype(np.uint8))
    pil = pil.filter(ImageFilter.UnsharpMask(radius=2.0, percent=120, threshold=2))
    img = np.asarray(pil, dtype=np.float32)
    py, w = img.shape[:2]
    E = dem_grid(x0, x1, y0, y1, w)
    sx, sy = (x1 - x0) / w, (y1 - y0) / py
    sh = (0.62 * hillshade(E, sx, sy, 315) + 0.28 * hillshade(E, sx, sy, 45)
          + 0.10 * hillshade(E, sx, sy, 135))
    sh = gaussian_filter(sh, 1.2)
    light = 0.74 + 0.50 * np.clip((sh - 0.15) / 0.68, 0.0, 1.0)
    img *= light[..., None]
    img = (img - 128.0) * 1.08 + 128.0        # чуть контраста, чтобы объём не «плыл»
    np.clip(img, 0.0, 255.0, out=img)
    return img.astype(np.uint8)


# ---------------------------------------------------------------- OSM
def load_osm():
    p = CACHE / "osm.json"
    if not p.exists():
        return []
    data = json.loads(p.read_text(encoding="utf-8"))
    feats = []
    for f in data.get("features", []):
        x, y = merc([c[0] for c in f["coords"]], [c[1] for c in f["coords"]])
        feats.append(dict(x=np.asarray(x), y=np.asarray(y), closed=f["closed"], tags=f["tags"]))
    return feats


def osm_kind(tags):
    if "building" in tags:
        return "building"
    if tags.get("natural") == "water" or "waterway" in tags:
        return "water"
    if tags.get("natural") == "wood" or tags.get("landuse") == "forest":
        return "forest"
    if tags.get("natural") in ("scrub", "grassland") or tags.get("landuse") in (
            "meadow", "grass", "farmland", "allotments", "recreation_ground"):
        return "field"
    if tags.get("leisure") in ("park", "garden", "pitch", "playground", "sports_centre"):
        return "field"
    if tags.get("landuse") in ("residential", "industrial", "cemetery"):
        return "urban"
    if tags.get("highway"):
        return "road"
    if tags.get("power") == "line":
        return "power"
    if tags.get("piste:type") or tags.get("route") == "ski":
        return "piste"
    if tags.get("man_made"):
        return "building"
    return "other"


ROAD_W = {"motorway": 2.2, "trunk": 2.0, "primary": 1.7, "secondary": 1.4, "tertiary": 1.2,
          "residential": 0.95, "unclassified": 0.85, "service": 0.7, "living_street": 0.8,
          "track": 0.55, "path": 0.45, "footway": 0.4, "cycleway": 0.45, "bridleway": 0.4,
          "steps": 0.4, "ski": 0.6}


def draw_osm(ax, x0, x1, y0, y1, feats):
    def inside(f):
        return not (f["x"].max() < x0 or f["x"].min() > x1 or f["y"].max() < y0 or f["y"].min() > y1)

    polys = {"forest": [], "field": [], "water": [], "urban": [], "building": []}
    lines = {"road": [], "power": [], "piste": []}
    for f in feats:
        if not inside(f):
            continue
        kind = osm_kind(f["tags"])
        if kind in polys and f["closed"]:
            polys[kind].append(np.column_stack([f["x"], f["y"]]))
        elif kind in lines:
            lines[kind].append(np.column_stack([f["x"], f["y"]]))

    style = {
        "field": dict(facecolor="#DCD9C6", edgecolor="none", alpha=0.62, zorder=1.4),
        "forest": dict(facecolor=FOREST, edgecolor="none", alpha=0.24, zorder=1.5),
        "urban": dict(facecolor="#D8D3C6", edgecolor="none", alpha=0.45, zorder=1.3),
        "water": dict(facecolor=WATER, edgecolor="#3D8FBF", linewidth=0.4 * PT, alpha=0.95, zorder=2.6),
        "building": dict(facecolor="#C9C3B8", edgecolor="#8D877D", linewidth=0.3 * PT,
                         alpha=0.95, zorder=2.8),
    }
    if BASEMAP in ("satellite", "sat3d"):
        for kind in ("field", "forest", "urban"):
            style[kind]["alpha"] = 0.0
        style["water"]["alpha"] = 0.35
        style["building"].update(facecolor="none", edgecolor="#FFFFFF", alpha=0.8,
                                 linewidth=0.4 * PT)
    elif BASEMAP == "scheme":
        style["field"]["alpha"] = 0.75
        style["forest"]["alpha"] = 0.30
        style["urban"]["alpha"] = 0.5
    elif BASEMAP == "light":
        style["field"].update(facecolor="#F3F4EE", alpha=0.55)
        style["urban"].update(facecolor="#F0EEE7", alpha=0.70)
        style["forest"]["alpha"] = 0.0
        style["water"].update(facecolor="#CFE6F2", edgecolor="#9CC4D8", linewidth=0.35 * PT,
                              alpha=0.90)
        style["building"].update(facecolor="#E4E2DB", edgecolor="#B8B4AC",
                                 linewidth=0.25 * PT, alpha=0.95)
    for kind, geoms in polys.items():
        if not geoms or (kind == "forest" and FOREST_MASK is not None):
            continue
        ax.add_collection(PatchCollection([Polygon(g, closed=True) for g in geoms],
                                          **dict(style[kind])))
    piste_col = "#B4B0A8" if BASEMAP == "light" else "#8C6D4F"
    if lines["piste"]:
        ax.add_collection(LineCollection(lines["piste"], colors=piste_col, linewidths=0.9 * PT,
                                         linestyles=(0, (4, 3)), alpha=0.8, zorder=2.4))
    if lines["power"]:
        ax.add_collection(LineCollection(lines["power"], colors="#7A7A7A", linewidths=0.5 * PT,
                                         linestyles=(0, (6, 4)), alpha=0.75, zorder=2.5))
    if lines["road"]:
        segs, widths, colors = [], [], []
        for f in feats:
            if osm_kind(f["tags"]) != "road" or not inside(f):
                continue
            segs.append(np.column_stack([f["x"], f["y"]]))
            widths.append(ROAD_W.get(f["tags"].get("highway"), 0.6) * 1.6)
            minor = f["tags"].get("highway") in ("track", "path", "footway")
            if BASEMAP == "light":
                colors.append("#F4F2EB" if minor else "#FFFFFF")
            else:
                colors.append("#E8E2D6" if minor else "#FFFFFF")
        road_case = "#C7C4BC" if BASEMAP == "light" else "#6E6A63"
        ax.add_collection(LineCollection(segs, colors=road_case,
                                         linewidths=[w + 0.5 * PT for w in widths],
                                         zorder=3.0, capstyle="round", joinstyle="round", alpha=0.9))
        ax.add_collection(LineCollection(segs, colors=colors, linewidths=widths, zorder=3.1,
                                         capstyle="round", joinstyle="round"))


def draw_contours(ax, x0, x1, y0, y1):
    if BASEMAP == "satellite":
        col, alpha, lw, lab = "#FFFFFF", 0.26, 0.45, 0.0
    elif BASEMAP == "sat3d":
        col, alpha, lw, lab = "#3A4046", 0.18, 0.45, 0.0
    elif BASEMAP == "light":
        col, alpha, lw, lab = "#8FA0AC", 0.50, 0.45, 0.60
    elif BASEMAP == "scheme":
        col, alpha, lw, lab = "#6E8090", 0.65, 0.5, 0.75
    else:
        col, alpha, lw, lab = "#5F6F7B", 0.30, 0.45, 0.45
    X, Y = merc(_lat[:, None] * np.ones((1, len(_lon))),
                np.ones((len(_lat), 1)) * _lon[None, :])
    cs = ax.contour(np.asarray(X), np.asarray(Y), ELE_SMOOTH, levels=np.arange(76, 124, 2),
                    colors=col, linewidths=lw * PT, alpha=alpha, zorder=4)
    idx = [lv for lv in cs.levels if abs(lv % 10) < 1e-6]
    if idx and lab > 0:
        try:
            ax.clabel(cs, levels=idx, inline=True, fmt="%d", fontsize=11 * CAP,
                      colors=col, zorder=5, alpha=lab)
        except Exception:  # noqa: BLE001
            pass


# ---------------------------------------------------------------- трассы
def offset_line(x, y, dist_m):
    if dist_m == 0 or len(x) < 2:
        return x, y
    dx, dy = np.gradient(x), np.gradient(y)
    ln = np.hypot(dx, dy)
    ln[ln == 0] = 1.0
    return x - dy / ln * dist_m, y + dx / ln * dist_m


BAR_RESERVE_MM = 56.0     # полоса под линейку внизу узких карт, мм на бумаге


def bar_len(mm_per_m):
    """Длина масштабной линейки: ~175 мм на бумаге, одинаково на всех картах."""
    return min((40, 100, 200, 400), key=lambda t: abs(t * mm_per_m - 230.0 * U))


def bar_reserve(rect):
    """Низ узких карт (T1) освобождаем под линейку: иначе она ложится на трассу."""
    return BAR_RESERVE_MM if (rect["x1"] - rect["x0"]) < 700.0 else 0.0


def rect_dist(px, py, rect):
    dx = max(rect[0] - px, 0.0, px - rect[1])
    dy = max(rect[2] - py, 0.0, py - rect[3])
    return float(np.hypot(dx, dy))


HERE_X, HERE_Y = merc(HERE_LAT, HERE_LON)
HERE_X, HERE_Y = float(HERE_X), float(HERE_Y)

# ручные позиции номеров, где авто-раскладка ставит их на чужой участок (дистанция 5А)
LABEL_FIX = {
    ("5А", "climb", 2): (150.0, -690.0),
    ("5А", "climb", 4): (268.0, -884.0),
    ("5А", "descent", 4): (200.0, -770.0),
}

# смещение номера от середины склона (м): одинаково на 3Б и 5Б
LABEL_OFFSET = {("3Б", "climb", 6): (-4.0, 62.0), ("5Б", "climb", 6): (-4.0, 62.0),
                # 3А — метка 6 над верхним изломом склона, как на 3Б
                ("3А", "climb", 6): (-52.0, 70.0),
                # 5А — метка 6 выше трассы, не поверх линии
                ("5А", "climb", 6): (-37.0, 78.0),
                # 1А — спуск 7 в сторону, как на 3Б
                ("1А", "descent", 7): (-105.0, 0.0),
                # 1А — подъём 7 у верхней кромки карты обрезался: ставим справа
                # от трассы, ниже верхнего излома
                ("1А", "climb", 7): (72.0, -30.0)}
# 1 и 7 на 5Б ставятся тем же смещением, что на 3Б
LABEL_SHARE = {}

# цифры на профилях высот: сдвиг вдоль трассы (км) от середины полосы склона
# цифры на профилях высот: сдвиг вдоль трассы (км) от середины полосы склона
# парные «7↑» и «7↓» стоят вплотную — разводим влево/вправо
PROFILE_FIX = {("1А", "climb", 7): -0.026, ("1А", "descent", 7): +0.026,
               ("3Б", "climb", 7): -0.026, ("3Б", "descent", 7): +0.026,
               ("5Б", "climb", 7): -0.026, ("5Б", "descent", 7): +0.026}
LAB_DROP = 3.77  # насколько ниже линии профиля ставить цифру, м (~1 см на листе)
LAB_WIN = 10     # полширины окна под цифрой, отсчёты профиля (~40 м)

# краткая характеристика трассы — мелкой строкой под заголовком карты
TRACK_DESC = {
    "1А": "скоростная трасса",
    "1Б": "разминочная трасса",
    "3А": "динамичная трасса с рельефом",
    "3Б": "трасса с затяжным подъёмом",
    "5А": "основная трасса",
    "5Б": "трасса с петлями и затяжным подъёмом",
}

# опасные спуски — выделяются на картах красным кольцом вокруг номера
DANGER_DESCENTS = {2, 4, 6}

# дополнительные стрелки (позиции — в метрах по трассе, не в отсчётах профиля):
# на 5Б выезд со старта наложен на обратный ход трассы, поэтому авто-выбор
# там стрелку пропускает
ARROW_FIX = {"3Б": [(150, 1.0), (560, 1.0), (980, 1.0), (1360, 1.0)],
             "5Б": [(32, 0.72), (144, 0.80), (2160, 1.0)]}
# авто-стрелки, которые нужно убрать (метры по трассе): на 5Б стрелка попадала
# на выноску номера 6
ARROW_SKIP = {"5Б": [2212]}


def isolation(x, y, gap=60, k=256):
    """Расстояние от каждой точки трека до ближайшей несоседней части линии.

    Мало́е значение — линия сливается со встречным проходом (стартовый стадион).
    """
    pts = np.column_stack([x, y])
    k = min(k, len(pts))
    dist, idx = cKDTree(pts).query(pts, k=k)
    out = np.full(len(pts), np.inf)
    for i in range(len(pts)):
        sel = np.abs(idx[i] - i) > gap
        if sel.any():
            out[i] = float(dist[i][sel].min())
    return out


def draw_track(ax, track, mm_per_m, placed, here=False):
    pts = np.array(track["pts"], dtype=float)
    x, y = pts[:, 0], pts[:, 1]
    w_in = 9.6 * U          # одинаковая толщина трека на всех дистанциях

    extra = 0.6 * U if BASEMAP == "sat3d" else 0.0     # на фотофактуре нужен контраст
    ax.plot(x, y, color="white", lw=(w_in + 6.6 * U + extra) * PT, solid_capstyle="round",
            zorder=9.6)
    ax.plot(x, y, color=INK, lw=(w_in + 3.2 * U + extra) * PT, solid_capstyle="round",
            zorder=10)
    ax.plot(x, y, color=TRACK, lw=w_in * PT, solid_capstyle="round", zorder=11)

    covered = np.zeros(len(x), dtype=bool)
    for s in track["segments"]:
        covered[s["i0"]:s["i1"] + 1] = True
    i = 0
    while i < len(covered):
        if covered[i]:
            i += 1
            continue
        j = i
        while j < len(covered) and not covered[j]:
            j += 1
        if j - i >= 4:
            ax.plot(x[i:j], y[i:j], color=FLAT, lw=w_in * 0.42 * PT,
                    solid_capstyle="butt", zorder=11.6)
        i = j

    # ---- старт и финиш (рисуем до кружков: их плашки резервируют место)
    ax.plot([x[0]], [y[0]], marker="^", markersize=30 * PT, markerfacecolor=INK,
            markeredgecolor="white", markeredgewidth=1.8 * PT, zorder=16)
    fx, fy = x[-1], y[-1]
    xl_, xr_ = ax.get_xlim()
    right_ = 1.0 if xr_ > xl_ else -1.0        # «вправо по листу» в координатах карты
    gap_pt = 14.0 * 2.8346                     # 14 мм между маркером и плашкой

    rend = fig.canvas.get_renderer()

    def make_plate(text, px, py):
        return ax.annotate(text, xy=(px, py), xytext=(0, 0),
                           textcoords="offset points", fontsize=13 * CAP,
                           fontweight="bold", color=INK, ha="center", va="center",
                           zorder=17, bbox=dict(boxstyle="round,pad=0.28",
                                                facecolor="white", edgecolor=INK,
                                                linewidth=0.6 * PT, alpha=0.92))

    def plate_mm(ann):
        bb = ann.get_window_extent(rend)
        tl = ax.transData.inverted().transform((bb.x0, bb.y0))
        tr = ax.transData.inverted().transform((bb.x1, bb.y1))
        return abs(tr[0] - tl[0]) * mm_per_m

    ann_start = make_plate("СТАРТ", x[0], y[0])
    cell = 8.0 * U / mm_per_m        # сторона клетки ~8 мм на печати
    x0f, y0f = fx - cell, fy - cell
    for ix in (0, 1):
        for iy in (0, 1):
            ax.add_patch(Rectangle((x0f + ix * cell, y0f + iy * cell), cell, cell,
                                   facecolor=INK if ix == iy else "white",
                                   edgecolor=INK, linewidth=0.6 * PT, zorder=16))
    ann_fin = make_plate("ФИНИШ", fx, fy)

    # плашки — на одной горизонтали и разведены по горизонтали в разные стороны
    # от своих значков, чтобы не закрывать треугольник старта и клетчатый финиш
    w_s, w_f = plate_mm(ann_start), plate_mm(ann_fin)
    to_l_s = (x[0] - xl_) * right_ * mm_per_m        # мм до левой кромки
    to_r_s = (xr_ - x[0]) * right_ * mm_per_m        # мм до правой кромки
    to_l_f = (fx - xl_) * right_ * mm_per_m
    to_r_f = (xr_ - fx) * right_ * mm_per_m
    start_left = (x[0] - fx) * right_ < 0            # старт левее финиша на листе
    if start_left and (to_l_s < w_s + gap_pt / 2.8346 or
                       to_r_f < w_f + gap_pt / 2.8346):
        start_left = False                           # места нет — меняем стороны
    elif not start_left and (to_r_s < w_s + gap_pt / 2.8346 or
                             to_l_f < w_f + gap_pt / 2.8346):
        start_left = True
    y_mid = (y[0] + fy) / 2.0                        # общая горизонталь плашек
    sgn = -1.0 if FLIP_Y else 1.0                    # знак «вверх по листу»
    dy_s = sgn * (y_mid - y[0]) * mm_per_m * 2.8346
    dy_f = sgn * (y_mid - fy) * mm_per_m * 2.8346
    if start_left:
        ann_start.xyann, f_ha = (-gap_pt, dy_s), "left"
        ann_fin.xyann, s_ha_ = (gap_pt, dy_f), "right"
        ann_start.set_ha("right")
        ann_fin.set_ha("left")
    else:
        ann_start.xyann = (gap_pt, dy_s)
        ann_fin.xyann = (-gap_pt, dy_f)
        ann_start.set_ha("left")
        ann_fin.set_ha("right")
    # страховка: если плашки всё равно налезли (маркеры у самой кромки) —
    # аккуратно разводим их по вертикали
    s_x, s_y = ann_start.xyann
    f_x, f_y = ann_fin.xyann
    for extra in (0.0, 26.0, 44.0, 62.0):
        ann_start.xyann = (s_x, s_y + extra)
        ann_fin.xyann = (f_x, f_y - extra)
        if not ann_start.get_window_extent(rend).overlaps(
                ann_fin.get_window_extent(rend)):
            break

    u = 1.0 / mm_per_m                      # метров в 1 мм бумаги
    xa0, xa1 = ax.get_xlim()
    xlo, xhi = min(xa0, xa1), max(xa0, xa1)
    yl0, yl1 = ax.get_ylim()                # при юге вверху yl0 — низ панели
    ya0, ya1 = min(yl0, yl1), max(yl0, yl1)

    def axrect(fx0, fx1, fy0, fy1):
        return (xa0 + fx0 * (xa1 - xa0), xa0 + fx1 * (xa1 - xa0),
                ya0 + fy0 * (ya1 - ya0), ya0 + fy1 * (ya1 - ya0))

    # --- занятые места: плашки «СТАРТ»/«ФИНИШ», километровые отметки,
    #     северная стрелка и масштабная линейка
    def text_rect(ann, pad_mm=1.0):
        bb = ann.get_window_extent(fig.canvas.get_renderer())
        ax0_, ay0_ = ax.transData.inverted().transform((bb.x0, bb.y0))
        ax1_, ay1_ = ax.transData.inverted().transform((bb.x1, bb.y1))
        p = pad_mm * U * u
        return (min(ax0_, ax1_) - p, max(ax0_, ax1_) + p,
                min(ay0_, ay1_) - p, max(ay0_, ay1_) + p)

    busy = [text_rect(ann_fin), text_rect(ann_start),
            (fx - cell - 3 * U * u, fx + cell + 3 * U * u,
             fy - cell - 3 * U * u, fy + cell + 3 * U * u),
            (x[0] - 15 * U * u, x[0] + 15 * U * u, y[0] - 15 * U * u, y[0] + 15 * U * u)]
    prof_s = np.array(track["profile"]["s"])
    km_marks = []
    for km_s in range(1, int(prof_s[-1] // 1000) + 1):
        i_s = int(np.argmin(np.abs(prof_s - km_s * 1000)))
        # отметка у самой кромки трассы не нужна: там уже плашки «Старт»/«Финиш»
        if prof_s[i_s] < 30.0 or prof_s[-1] - prof_s[i_s] < 30.0:
            continue
        km_marks.append((km_s, i_s))
        busy.append((x[i_s] - 9.0 * U * u, x[i_s] + 9.0 * U * u,
                     y[i_s] - 9.0 * U * u, y[i_s] + 9.0 * U * u))
    # северная стрелка стоит в правом верхнем углу листа: при инверсии оси
    # верх панели соответствует меньшим y
    busy.append(axrect(0.900, 1.0, 0.0, 0.12) if FLIP_Y else axrect(0.900, 1.0, 0.880, 1.0))
    if here:
        r_h = 14.0 * U / mm_per_m
        busy.append((HERE_X - 2.6 * r_h, HERE_X + 2.6 * r_h,
                     HERE_Y - 1.2 * r_h, HERE_Y + 3.6 * r_h))
    bar_m = bar_len(mm_per_m)
    y_bot = ya1 if FLIP_Y else ya0          # низ панели на бумаге
    busy.append((xa0 + 18 * U * u, xa0 + 26 * U * u + bar_m + 5 * U * u,
                 y_bot - 46 * U * u, y_bot - 12 * U * u))

    r = 26.0 * U / mm_per_m
    seen = set()
    stat = []
    for s in sorted(track["segments"], key=lambda s: -abs(s["phd"])):
        a, b = s["i0"], s["i1"]
        if b - a < 2:
            continue
        up = s["phd"] > 0
        off = (w_in * 0.13) / mm_per_m * (1 if up else -1)
        bx, by = offset_line(x[a:b + 1], y[a:b + 1], off)
        ax.plot(bx, by, color=CLIMB if up else DESCENT, lw=w_in * 0.62 * PT,
                solid_capstyle="butt", zorder=12)
        if (s["type"], s["num"]) in seen:
            continue
        seen.add((s["type"], s["num"]))

        i = a + (b - a) // 2
        key = (track["label"], s["type"], s["num"])
        off = LABEL_OFFSET.get(key)
        if off is None and track["label"] == "5Б":
            off = LABEL_SHARE.get((s["type"], s["num"]))
        fix = None
        if off is not None:
            px, py = x[i] + off[0], y[i] + off[1]
            best, dmm = 0.0, float(np.hypot(off[0], off[1]) / u)
        else:
            fix = LABEL_FIX.get(key)
        if off is None and fix is not None:
            px, py = fix
            best, dmm = 0.0, float(np.hypot(px - x[i], py - y[i]) / u)
        elif off is None:
            keep = np.abs(np.arange(len(x)) - i) > 25
            cands = []
            for ang in np.arange(0.0, 360.0, 45.0):
                nx, ny = np.cos(np.radians(ang)), np.sin(np.radians(ang))
                for dmm in (58.0 * U, 86.0 * U, 114.0 * U, 146.0 * U):
                    qx, qy = x[i] + nx * dmm * u, y[i] + ny * dmm * u
                    if qx < xlo + r or qx > xhi - r or qy < ya0 + r or qy > ya1 - r:
                        continue
                    clr = np.min(np.hypot(x[keep] - qx, y[keep] - qy)) - r if keep.any() else 9e9
                    for bx_, by_ in placed:
                        clr = min(clr, np.hypot(qx - bx_, qy - by_) - 2 * r - 12 * u)
                    for rc in busy:
                        clr = min(clr, rect_dist(qx, qy, rc) - r - 12 * U * u)
                    cands.append((clr - 0.22 * dmm * u, clr, dmm, qx, qy))
            if cands:
                cands.sort(key=lambda c: -c[0])
                _, best, dmm, px, py = cands[0]
            else:
                best, dmm, px, py = 0.0, 0.0, x[i], y[i] + 3 * r
            if track["label"] == "3Б":
                LABEL_SHARE[(s["type"], s["num"])] = (px - x[i], py - y[i])
        placed.append((px, py))
        stat.append((s["type"], s["num"], best / u, dmm))
        if os.environ.get("DBG_LABELS"):
            print("   метка %s %s %d i=%d x=%.0f y=%.0f px=%.0f py=%.0f d=(%.0f, %.0f)"
                  % (track["label"], s["type"], s["num"], i, x[i], y[i], px, py,
                     px - x[i], py - y[i]))
        col = CLIMB if s["type"] == "climb" else DESCENT
        vx, vy = px - x[i], py - y[i]
        vl = np.hypot(vx, vy) or 1.0
        ax.plot([x[i], px - vx / vl * r], [y[i], py - vy / vl * r], color=col,
                lw=1.15 * PT, alpha=0.95, zorder=13.5)
        ax.plot([x[i]], [y[i]], marker="o", markersize=5 * PT, markerfacecolor="white",
                markeredgecolor=col, markeredgewidth=0.9 * PT, zorder=13.6)
        ax.add_patch(Circle((px, py), r, facecolor="white",
                            edgecolor=col, linewidth=1.6 * PT, zorder=14.5))
        if s["type"] == "descent" and s["num"] in DANGER_DESCENTS:
            ax.add_patch(Circle((px, py), r * 1.30, facecolor="none", edgecolor=HERE_RED,
                                linewidth=2.4 * PT, zorder=14.6))
        ax.text(px, py, str(s["num"]), fontsize=23.0 * CAP, color=INK,
                ha="center", va="center_baseline", zorder=15)

    # стрелки: по одной на равный отрезок трека, но только там, где линия
    # не сливается со встречным проходом (иначе на стартовом стадионе 5Б
    # направление не читается)
    n_arrows = 8
    iso = isolation(x, y)
    lo, hi = int(len(x) * 0.05), int(len(x) * 0.95)
    w_m = w_in * U / mm_per_m
    picks = []
    for b in range(n_arrows):
        c0 = int(lo + (hi - lo) * b / n_arrows)
        c1 = min(len(x), max(c0 + 1, int(lo + (hi - lo) * (b + 1) / n_arrows)))
        seg = np.arange(c0, c1)
        for k in seg[np.argsort(-iso[seg])]:
            if any(abs(k - p) < len(x) * 0.05 for p, _sc in picks):
                continue
            if iso[k] >= w_m:
                picks.append((int(k), 1.0))
            break
    s_arrow = np.array(track["profile"]["s"])

    def arrow_i(m_):
        """Метры по трассе -> отсчёт профиля."""
        return int(np.argmin(np.abs(s_arrow - m_)))

    skip = [arrow_i(m_) for m_ in ARROW_SKIP.get(track["label"], [])]
    if skip:
        picks = [(i, sc) for i, sc in picks
                 if all(abs(i - k) >= 10 for k in skip)]
    for m_, sc in ARROW_FIX.get(track["label"], []):
        k = arrow_i(m_)
        if all(abs(k - p) >= 12 for p, _sc in picks):
            picks.append((k, sc))
    if os.environ.get("DBG_ARROWS"):
        print("   стрелки", track["label"],
              [(int(i), round(float(x[i])), round(float(y[i])), sc) for i, sc in picks])
    for i, sc in picks:
        j = min(i + 3, len(x) - 1)
        dx_, dy_ = x[j] - x[i], y[j] - y[i]
        ln = np.hypot(dx_, dy_)
        if ln < 1e-6:
            continue
        ux, uy = dx_ / ln, dy_ / ln
        a = min(34.0 * U, 22.0 * U / mm_per_m) * sc
        tip = (x[i] + ux * a, y[i] + uy * a)
        left = (x[i] - uy * a * 0.45, y[i] + ux * a * 0.45)
        right = (x[i] + uy * a * 0.45, y[i] - ux * a * 0.45)
        ax.add_patch(Polygon([tip, left, right], closed=True, facecolor=INK,
                             edgecolor="white", linewidth=0.5 * PT, zorder=13, alpha=0.9))

    for km, i in km_marks:
        ax.plot([x[i]], [y[i]], marker="o", markersize=17 * PT, markerfacecolor="white",
                markeredgecolor=INK, markeredgewidth=1.6 * PT, zorder=15)
        ax.text(x[i], y[i], str(km), fontsize=11 * CAP, ha="center", va="center_baseline",
                color=INK, zorder=16, fontweight="bold")

    return stat


def panel_rects(tile):
    inner = dict(x0=tile["x0"] + dx(42), x1=tile["x1"] - dx(42),
                 y0=tile["y0"] + dy(40), y1=tile["y1"])
    if tile["id"] == "T1":
        gap = dx(56)
        w = (inner["x1"] - inner["x0"] - gap) / 2
        return [dict(x0=inner["x0"], x1=inner["x0"] + w, y0=inner["y0"],
                     y1=inner["y1"] - dy(150), head_top=inner["y1"]),
                dict(x0=inner["x0"] + w + gap, x1=inner["x1"], y0=inner["y0"],
                     y1=inner["y1"] - dy(150), head_top=inner["y1"])]
    return [dict(x0=inner["x0"], x1=inner["x1"], y0=inner["y0"],
                 y1=inner["y1"] - dy(150), head_top=inner["y1"])]


def split_tiles(tile):
    """T4 делится на два самостоятельных блока с отдельными рамками."""
    if tile["id"] != "T4":
        return [tile]
    gap = dy(40)
    h = (tile["y1"] - tile["y0"] - gap) / 2      # блоки одинаковой высоты
    return [dict(id="T4a", x0=tile["x0"], x1=tile["x1"],
                 y0=tile["y1"] - h, y1=tile["y1"]),
            dict(id="T4b", x0=tile["x0"], x1=tile["x1"],
                 y0=tile["y0"], y1=tile["y0"] + h)]


def track_bbox(keys):
    allp = np.vstack([np.array(TRACKS[k]["pts"], dtype=float)[:, :2] for k in keys])
    return allp[:, 0].min(), allp[:, 0].max(), allp[:, 1].min(), allp[:, 1].max()


def fit_scale(keys, rect, reserve=0.0):
    bx0, bx1, by0, by1 = track_bbox(keys)
    pad = 0.085
    wm, hm = (bx1 - bx0) * (1 + 2 * pad), (by1 - by0) * (1 + 2 * pad)
    mm_per_m = min((rect["x1"] - rect["x0"]) / wm,
                   (rect["y1"] - rect["y0"] - reserve) / hm)
    denom = 1000.0 / mm_per_m
    for n in NICE:
        if n >= denom:
            return n
    return int(np.ceil(denom / 500.0) * 500)


TRACKS = json.loads((CACHE / "tracks.json").read_text(encoding="utf-8"))["tracks"]
SEGMENTS = json.loads((CACHE / "tracks.json").read_text(encoding="utf-8"))["segments"]
OSM = load_osm()

fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4))
page = fig.add_axes([0, 0, 1, 1])
page.set_xlim(0, W_MM)
page.set_ylim(0, H_MM)
page.set_aspect("equal")
page.axis("off")
page.add_patch(Rectangle((0, 0), W_MM, H_MM, facecolor=PAPER, edgecolor="none", zorder=-10))


def rule(x0, y0, x1, y1, lw=0.9, color=COL_RULE, zorder=2):
    page.plot([x0, x1], [y0, y1], color=color, linewidth=lw * PT, zorder=zorder,
              solid_capstyle="butt")


def draw_ridge(x0, x1, y_base, height, color, alpha, seed, zorder):
    """Декоративный силуэт горного хребта вдоль низа шапки."""
    rng = np.random.default_rng(seed)
    n = 700
    t = np.linspace(0.0, 1.0, n)
    h = 0.6 * gaussian_filter(rng.normal(0.0, 1.0, n), 14) \
        + 0.4 * gaussian_filter(rng.normal(0.0, 1.0, n), 5)
    h -= h.min()
    if h.max() > 0:
        h /= h.max()
    h = h ** 1.35                      # вершины острее, склоны положе
    xs = x0 + t * (x1 - x0)
    ys = y_base + h * height
    page.fill(np.concatenate([[x0], xs, [x1]]),
              np.concatenate([[y_base], ys, [y_base]]),
              color=color, alpha=alpha, zorder=zorder, linewidth=0)


def dms(v, pos, neg):
    """Градусы/минуты/секунды с округлением секунд до целых."""
    hem = pos if v >= 0 else neg
    tot = round(abs(v) * 3600.0)
    d, rem = divmod(int(tot), 3600)
    m, s = divmod(rem, 60)
    return f"{d}\u00b0{m:02d}\u2032{s:02d}\u2033 {hem}"


def draw_header(layout):
    h = HEADER
    # вместо плоского тёмно-синего — мягкий вертикальный градиент
    top = np.array(mcolors.to_rgb(NAVY_TOP))
    bot = np.array(mcolors.to_rgb(NAVY_BOT))
    n = 256
    t = np.linspace(0.0, 1.0, n)[:, None]
    grad = (top[None, :] * (1.0 - t) + bot[None, :] * t)[:, None, :]
    page.imshow(grad, extent=[h["x0"], h["x1"], h["y0"], h["y1"]], origin="upper",
                aspect="auto", zorder=1, interpolation="bilinear")
    # горная панорама по низу шапки (вариант «г»)
    yb = h["y0"] + dy(6)
    draw_ridge(h["x0"], h["x1"], yb, dy(122), RIDGE_BACK, 0.55, 11, 1.04)
    draw_ridge(h["x0"], h["x1"], yb, dy(74), RIDGE_FRONT, 0.88, 23, 1.08)
    page.add_patch(Rectangle((h["x0"], h["y0"]), h["x1"] - h["x0"], dy(7),
                             facecolor=TRACK, edgecolor="none", zorder=1.2))
    logo = Image.open(CACHE / "logo.png").convert("RGBA")
    d = 300.0 * U
    ax = fig.add_axes([(h["x0"] + dx(42)) / W_MM, (h["y0"] + dy(50)) / H_MM,
                       d / W_MM, d / H_MM])
    ax.imshow(logo, zorder=2, interpolation="bilinear")
    ax.set_axis_off()
    ax.patch.set_visible(False)

    cy = (h["y0"] + h["y1"]) / 2          # ось симметрии шапки
    tx = h["x0"] + dx(42) + d + dx(52)
    T(page, tx, cy + dy(14), "СХЕМА ЛЫЖНЫХ ТРАСС", cap=64, weight="bold", color="white")
    T(page, tx + dx(4), cy - dy(88), "Центр лыжного спорта", cap=34, color="#BFD3E4")

    rx = h["x1"] - dx(46)
    T(page, rx, cy + dy(30), SITE_NAME, cap=42, weight="bold", color="white", ha="right")
    T(page, rx, cy - dy(32), SITE_CITY, cap=21, color="#BFD3E4", ha="right")
    T(page, rx, cy - dy(80),
      f'СШ «КРУТАЯ ГОРКА» · {dms(HERE_LAT, "с. ш.", "ю. ш.")} '
      f'{dms(HERE_LON, "в. д.", "з. д.")}',
      cap=18.5, color="#9FB6CA", ha="right")


def draw_tile_frame(tile):
    x0, x1, y0, y1 = tile["x0"], tile["x1"], tile["y0"], tile["y1"]
    page.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor="white",
                             edgecolor="#23282E", linewidth=3.2 * PT, zorder=1))
    page.add_patch(Rectangle((x0 + dx(16), y0 + dy(16)), (x1 - x0) - 2 * dx(16),
                             (y1 - y0) - 2 * dy(16), facecolor="none",
                             edgecolor=COL_RULE, linewidth=0.7 * PT, zorder=1.1))
    rule(x0 + dx(42), y1 - dy(142), x1 - dx(42), y1 - dy(142), lw=1.0, color=COL_RULE)


def draw_panel_head(tile, rect, key, scale_txt):
    tr = TRACKS[key]
    y = rect.get("head_top", tile["y1"])
    desc = TRACK_DESC.get(tr["label"], "")
    # «Трасса 1А · 1 км» крупно, характеристика — мелкой строкой ниже
    T(page, rect["x0"], y - dy(78), f'Трасса {tr["label"]} · {km_half(tr["length_m"])}',
      cap=30, weight="bold", color=INK)
    T(page, rect["x0"], y - dy(118), desc, cap=18, color=INK_SOFT)
    T(page, rect["x1"], y - dy(80), scale_txt, cap=23, weight="bold", color=INK, ha="right")


def draw_here(ax, mm_per_m):
    """Отметка «Вы здесь»: красный круг с точкой и плашкой над ним."""
    r = 14.0 * U / mm_per_m
    ax.add_patch(Circle((HERE_X, HERE_Y), r, facecolor="white", edgecolor=HERE_RED,
                        linewidth=2.6 * PT, alpha=0.97, zorder=19))
    ax.add_patch(Circle((HERE_X, HERE_Y), r * 0.42, facecolor=HERE_RED, edgecolor="none",
                        zorder=19.5))
    # get_ylim()[1] — верх панели на бумаге; при юге вверху «выше» — меньшие y
    top = ax.get_ylim()[1]
    up = ((HERE_Y - top) if FLIP_Y else (top - HERE_Y)) * mm_per_m > 52.0 * U
    ax.annotate("ВЫ ЗДЕСЬ", xy=(HERE_X, HERE_Y), xytext=(0, (34 if up else -34) * PT),
                textcoords="offset points", fontsize=15 * CAP, fontweight="bold",
                color=HERE_RED, ha="center", va="center", zorder=20,
                bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor=HERE_RED,
                          linewidth=1.4 * PT, alpha=0.97))


def draw_panel(keys, rect, denom):
    ax = fig.add_axes([rect["x0"] / W_MM, rect["y0"] / H_MM,
                       (rect["x1"] - rect["x0"]) / W_MM, (rect["y1"] - rect["y0"]) / H_MM])
    mm_per_m = 1000.0 / denom
    w_m = (rect["x1"] - rect["x0"]) / mm_per_m
    h_m = (rect["y1"] - rect["y0"]) / mm_per_m
    bx0, bx1, by0, by1 = track_bbox(keys)
    sd = 1.0 if FLIP_Y else -1.0        # «вниз по листу» в координатах карты
    # узкая панель: карта уходит вверх, внизу остаётся полоса под линейку
    reserve = bar_reserve(rect)
    cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2 + sd * 0.5 * reserve / mm_per_m
    x0, x1 = cx - w_m / 2, cx + w_m / 2
    y0, y1 = cy - h_m / 2, cy + h_m / 2
    # разворот на 180°: юг вверху, север внизу — инвертируем ОБЕ оси,
    # иначе карта получается зеркальной (инверсия только Y)
    ax.set_xlim(x1, x0) if FLIP_Y else ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0) if FLIP_Y else ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)

    if BASEMAP == "satellite":
        ax.imshow(sat_rgb(x0, x1, y0, y1), extent=[x0, x1, y0, y1], origin="lower",
                  interpolation="bilinear", resample=True, zorder=0, aspect="auto")
    elif BASEMAP == "sat3d":
        ax.imshow(sat3d_rgb(x0, x1, y0, y1), extent=[x0, x1, y0, y1], origin="lower",
                  interpolation="bilinear", resample=True, zorder=0, aspect="auto")
    elif BASEMAP == "scheme":
        ax.set_facecolor("#F7F5EF")
    elif BASEMAP == "light":
        ax.set_facecolor("#FCFCF8")
        ax.imshow(light_rgb(x0, x1, y0, y1), extent=[x0, x1, y0, y1], origin="lower",
                  interpolation="bilinear", resample=True, zorder=0, aspect="auto")
    else:
        ax.imshow(relief_rgb(x0, x1, y0, y1), extent=[x0, x1, y0, y1], origin="lower",
                  interpolation="nearest", resample=False, zorder=0, aspect="auto")
    if FOREST_MASK is not None:
        ax.imshow(forest_rgba(x0, x1, y0, y1), extent=[x0, x1, y0, y1], origin="lower",
                  interpolation="bilinear", resample=True, zorder=1.55, aspect="auto")
    draw_osm(ax, x0, x1, y0, y1, OSM)
    draw_contours(ax, x0, x1, y0, y1)

    placed = []
    stats = []
    for k in keys:
        stats.extend(draw_track(ax, TRACKS[k], mm_per_m, placed,
                                here=(k == HERE_MAP_KEY)))
    if HERE_MAP_KEY in keys:
        draw_here(ax, mm_per_m)

    # северная стрелка — в миллиметрах, чтобы на всех карточках пропорции совпадали;
    # при юге вверху она стоит у верхней кромки и смотрит вниз листа (на север)
    mu = U / mm_per_m                   # мм на бумаге -> метры на карте
    xl, xr = ax.get_xlim()              # xl — левая кромка листа, xr — правая
    right = 1.0 if xr > xl else -1.0    # «вправо по листу» в координатах карты
    nx = xr - right * 24.0 * mu
    ny = ax.get_ylim()[1] + sd * 40.0 * mu     # центр иглы под верхней кромкой
    # classic split needle: остриё на север, раздвоенный хвост с выемкой;
    # пропорции из SVG 10 x 24, выемка 1/6 высоты
    needle_w = 20.0 * mu
    needle_h = 46.0 * mu
    half_w = needle_w / 2.0
    tip_y = ny + needle_h / 2.0
    tail_y = ny - needle_h / 2.0
    notch_y = tail_y + needle_h / 6.0
    spine = [(nx, tip_y), (nx - half_w, tail_y), (nx, notch_y),
             (nx + half_w, tail_y)]
    # белая halo-обводка, чтобы игла не терялась на светлой карте
    ax.add_patch(Polygon(spine, closed=True, facecolor="none", edgecolor="white",
                         linewidth=2.4 * PT, joinstyle="round", zorder=17.8,
                         clip_on=False))
    # половины: +X — чёрная, -X — белая
    ax.add_patch(Polygon([(nx, tip_y), (nx + half_w, tail_y), (nx, notch_y)],
                         closed=True, facecolor=INK, edgecolor="none",
                         zorder=18, clip_on=False))
    ax.add_patch(Polygon([(nx, tip_y), (nx - half_w, tail_y), (nx, notch_y)],
                         closed=True, facecolor="white", edgecolor="none",
                         zorder=18, clip_on=False))
    ax.add_patch(Polygon(spine, closed=True, facecolor="none", edgecolor=INK,
                         linewidth=0.9 * PT, joinstyle="round", zorder=18.1,
                         clip_on=False))
    ax.plot([nx, nx], [notch_y, tip_y], color=INK, lw=0.9 * PT,
            solid_capstyle="butt", zorder=18.2, clip_on=False)
    # «С» у северного острия; плашка и буква центрируются отдельно,
    # чтобы глиф стоял ровно по середине прямоугольника
    label_w, label_h = 21.0 * mu, 23.0 * mu
    label_cy = tip_y + 3.0 * mu + label_h / 2.0
    ax.add_patch(Rectangle((nx - label_w / 2.0, label_cy - label_h / 2.0),
                           label_w, label_h, facecolor="white", edgecolor="none",
                           alpha=0.95, zorder=19, clip_on=False))
    # глиф «С» в шрифте сидит выше центра метрического бокса — опускаем
    ax.text(nx, label_cy + sd * 2.2 * mu, "С", fontsize=18 * CAP,
            fontweight="bold", ha="center", va="center", color=INK, zorder=20)

    bar_m = bar_len(mm_per_m)
    # линейка — в метрах карты: толщина и подписи одинаковы на всех плитках
    bx = xl + right * 24.0 * mu                  # 24 мм от левой кромки листа
    by = ax.get_ylim()[0] - sd * 20.0 * mu     # низ панели, 20 мм от кромки
    hbar = 2.6 * mu                       # 2,6 мм на печати
    seg = bar_m / 4
    bar_a, bar_b = sorted([by, by - sd * hbar])
    for i in range(4):
        ax.add_patch(Rectangle((bx + right * i * seg, bar_a), right * seg,
                               bar_b - bar_a,
                               facecolor=INK if i % 2 == 0 else "white", edgecolor=INK,
                               linewidth=0.9 * PT, zorder=18, clip_on=False))
    y_bar_lab = by - sd * (hbar + 1.6 * mu)
    txt = [ax.text(bx + right * i * seg, y_bar_lab, str(int(i * bar_m / 4)),
                   fontsize=13 * CAP, ha="center", va="bottom", color=INK, zorder=18)
           for i in range(5)]
    txt.append(ax.text(bx + right * (bar_m + 20.0 * mu), y_bar_lab, "м",
                       fontsize=13 * CAP, ha="left", va="bottom", color=INK, zorder=18))
    # белая подложка ровно по габаритам подписей и полосы
    rend = fig.canvas.get_renderer()
    gx0 = gy0 = np.inf
    gx1 = gy1 = -np.inf
    for t in txt:
        bb = t.get_window_extent(rend)
        (tx0, ty0), (tx1, ty1) = (ax.transData.inverted().transform((bb.x0, bb.y0)),
                                  ax.transData.inverted().transform((bb.x1, bb.y1)))
        gx0, gx1 = min(gx0, tx0), max(gx1, tx1)
        gy0, gy1 = min(gy0, ty0), max(gy1, ty1)
    gx0, gx1 = min(gx0, bx), max(gx1, bx + right * bar_m)
    gy0, gy1 = min(gy0, bar_a), max(gy1, bar_b)
    pad = 3.0 * mu
    ax.add_patch(Rectangle((gx0 - pad, gy0 - pad), (gx1 - gx0) + 2 * pad,
                           (gy1 - gy0) + 2 * pad, facecolor="white", edgecolor="none",
                           alpha=0.86, zorder=17, clip_on=False))
    return stats


def main():
    plan = {"T1": [["1A"], ["1B"]], "T2": [["3A"]], "T3": [["5A"]],
            "T4a": [["3B"]], "T4b": [["5B"]]}
    layout = []
    for tile in GRID:
        for sub in split_tiles(tile):
            rects = panel_rects(sub)
            keys_list = plan[sub["id"]]
            denoms = [fit_scale(keys, r, bar_reserve(r))
                      for keys, r in zip(keys_list, rects)]
            layout.append((sub, keys_list, rects, denoms))

    draw_header(layout)
    for tile, keys_list, rects, denoms in layout:
        draw_tile_frame(tile)
        for keys, rect, denom in zip(keys_list, rects, denoms):
            if rect["head_top"] != tile["y1"]:
                rule(rect["x0"], rect["head_top"] - dy(142), rect["x1"],
                     rect["head_top"] - dy(142), lw=1.0, color=COL_RULE)
            draw_panel_head(tile, rect, keys[0], f"1:{denom}")
            st = draw_panel(keys, rect, denom)
            if st:
                print("   кружки", keys[0], ": мин. зазор %.1f мм" % min(s[2] for s in st),
                      "| выноски %.0f-%.0f мм" % (min(s[3] for s in st),
                                                  max(s[3] for s in st)))
        print("плитка", tile["id"], "масштаб", denoms)

    draw_band()
    draw_credits()
    # исходные данные больше не нужны — освобождаем ОЗУ перед растеризацией PDF
    global OSM
    OSM = None
    gc.collect()
    fig.savefig(OUT_DIR / "ski_trails_poster_2900x3900.pdf", dpi=55)
    fig.savefig(OUT_DIR / "preview.png", dpi=22)
    Image.open(OUT_DIR / "preview.png").convert("RGB").save(
        OUT_DIR / "preview.jpg", quality=88, optimize=True, progressive=True)
    print("сохранено:", OUT_DIR / "ski_trails_poster_2900x3900.pdf")


def draw_credits():
    """Атрибуция источников данных в нижнем поле листа."""
    x0, x1 = dx(110.0), W_MM - dx(110.0)
    rule(x0, dy(96), x1, dy(96), lw=0.7, color=COL_RULE)
    if BASEMAP == "sat3d":
        src = ("© Esri, Maxar, Earthstar Geographics (World Imagery) · рельеф: "
               "SRTM/GMTED (NASA/USGS) · © OpenStreetMap contributors (ODbL)")
    elif BASEMAP == "satellite":
        src = ("© Esri, Maxar, Earthstar Geographics (World Imagery) · "
               "© OpenStreetMap contributors (ODbL)")
    elif BASEMAP == "light":
        src = ("© OpenStreetMap contributors (ODbL) · рельеф: SRTM/GMTED (NASA/USGS) · "
               "лес: Sentinel-2 cloudless (EOX)")
    elif BASEMAP == "scheme":
        src = ("© OpenStreetMap contributors (ODbL) · рельеф: SRTM/GMTED (NASA/USGS) · "
               "лес: Sentinel-2 cloudless (EOX)")
    else:
        src = ("© OpenStreetMap contributors (ODbL) · рельеф: Terrain Tiles, "
               "Mapzen/Tilezen via AWS Open Data, SRTM/GMTED (NASA/USGS) · "
               "лес: Sentinel-2 cloudless (EOX)")
    T(page, x0, dy(102), src, cap=10.5, color=INK_SOFT)
    T(page, x1, dy(102),
      "Трассы и эмблема: СШ «Крутая Горка» · значки: Material Symbols · 2026",
      cap=10.5, color=INK_SOFT, ha="right")


# ---------------------------------------------------------------- нижняя полоса
def segments_bottom(y0, y1):
    """Y нижней линейки таблицы «Подъёмы и спуски» (общий уровень нижних строк)."""
    counts = [sum(1 for s in SEGMENTS if s["type"] == t) for t in ("climb", "descent")]
    avail = (y1 - dy(68)) - y0
    row_h = min(dy(42.0), (avail - dy(250.0)) / sum(counts))
    y = y1 - dy(54)
    for cnt in counts:
        y = (y - dy(104)) - dy(16) - cnt * row_h - dy(8)
    return y


def draw_band():
    b = BAND
    rule(b["x0"], dy(1594), b["x1"], dy(1594), lw=1.4, color=INK)
    T(page, b["x0"], dy(1540), "ПРОФИЛИ ВЫСОТ", cap=22, weight="bold", color=INK)
    T(page, b["x0"] + dx(290), dy(1540),
      "заливка: подъём — оранжевый, спуск — синий; "
      "цифры — номера подъёмов и спусков",
      cap=15, color=INK_SOFT)
    draw_profiles(x0=b["x0"] + dx(34), x1=b["x1"], y0=dy(1238), y1=dy(1462))
    rule(b["x0"], dy(1172), b["x1"], dy(1172), lw=0.7, color=COL_RULE)

    top, bot = dy(1144.0), dy(172.0)
    # нижняя линейка таблицы «Подъёмы и спуски» — общий уровень нижних
    # строк таблицы параметров и условных обозначений
    ref = segments_bottom(bot, top)
    draw_legend(x0=dx(110), x1=dx(650), y0=bot, y1=top, bottom=ref)
    draw_distance_table(x0=dx(710), x1=dx(1400), y0=bot, y1=top, bottom=ref)
    draw_segments_table(x0=dx(1460), x1=dx(2210), y0=bot, y1=top)
    draw_safety(x0=dx(2270), x1=dx(2890), y0=bot, y1=top)


def draw_profiles(x0, x1, y0, y1):
    keys = [d["key"] for d in DIST_VIEW]
    gap = dx(24)
    avail = (x1 - x0) - gap * (len(keys) - 1)
    total = sum(TRACKS[k]["length_m"] for k in keys)
    widths = [avail * TRACKS[k]["length_m"] / total for k in keys]
    eles = [np.array(TRACKS[k]["profile"]["ele"]) for k in keys]
    e_lo = min(float(e.min()) for e in eles)
    e_hi = max(float(e.max()) for e in eles)
    # небольшие поля по низу/верху: ось "растянута" (масштаб вертикали выше),
    # и отметка 80 м стоит ближе к основанию
    y_lo, y_hi = e_lo - 6, e_hi + 4
    y_ticks = np.arange(np.ceil(e_lo / 10) * 10, e_hi + 1, 10)
    # цифры на всех профилях — на одном общем уровне: одна высота на весь лист
    # (ниже жёлтой линии каждого профиля: берём минимум по всем меткам и опускаем на 2 м)
    labels_by_key = {}
    for k in keys:
        tr = TRACKS[k]
        prof_k = np.array(tr["profile"]["s"]) / 1000.0
        ele_k = np.array(tr["profile"]["ele"])
        dp = prof_k[1] - prof_k[0]
        crops = []
        for s in tr.get("passes") or tr["segments"]:
            a, b = s["i0"], s["i1"]
            shift = PROFILE_FIX.get((tr["label"], s["type"], s["num"]), 0.0)
            mid = (a + b) // 2   # цифра — по центру горизонтали полосы склона
            idx = min(b, max(a, mid + int(round(shift / dp))))
            col = CLIMB if s["phd"] > 0 else DESCENT
            # самая низкая точка профиля под цифрой: цифра ставится ниже неё
            lo = float(ele_k[max(a, idx - LAB_WIN):min(b, idx + LAB_WIN) + 1].min())
            crops.append((prof_k[idx], lo, str(s["num"]), col))
        labels_by_key[k] = crops
    y_lab = min((e_l for crops in labels_by_key.values()
                 for _x, e_l, _n, _c in crops), default=e_lo) - LAB_DROP
    y_lab = max(y_lab, y_lo + 0.6)
    left = x0
    for k, w in zip(keys, widths):
        tr = TRACKS[k]
        ax = fig.add_axes([left / W_MM, y0 / H_MM, w / W_MM, (y1 - y0) / H_MM])
        left += w + gap
        prof = np.array(tr["profile"]["s"]) / 1000.0
        ele = np.array(tr["profile"]["ele"])
        base = y_lo
        ax.fill_between(prof, base, ele, color="#DDE3E6", zorder=1)
        narrow = w < 330 * SX
        fsize = 12.0 if narrow else 13.5
        nom_km = tr["length_m"] / 1000.0
        mm_per_km = w / nom_km
        # все цифры — на одном уровне, чуть ниже жёлтой линии профиля:
        # сначала раскладка, затем единая высота по самой низкой линии под цифрой
        for s in tr.get("passes") or tr["segments"]:
            m = np.zeros(len(prof), dtype=bool)
            a, b = s["i0"], s["i1"]
            m[a:b + 1] = True
            col = CLIMB if s["phd"] > 0 else DESCENT
            ax.fill_between(prof[m], base, ele[m], color=col, alpha=0.55, zorder=2)
        labels = labels_by_key[k]
        if labels:
            for xm, _e_l, num, col in labels:
                ax.text(xm, y_lab, num, fontsize=fsize * CAP, ha="center",
                        va="center_baseline", color=col, fontweight="bold", zorder=4.5,
                        bbox=dict(boxstyle="round,pad=0.16", facecolor="white",
                                  edgecolor="none", alpha=0.9))
            xs = sorted(x for x, _e, _n, _c in labels)
            gaps = [(b2 - a2) * mm_per_km for a2, b2 in zip(xs, xs[1:])]
            print("   профиль %s: цифр %d, мин. шаг %.1f мм" %
                  (tr["label"], len(labels), min(gaps) if gaps else 0.0))
        ax.plot(prof, ele, color=INK, lw=3.4 * PT, zorder=3, solid_capstyle="round")
        ax.plot(prof, ele, color=TRACK, lw=2.1 * PT, zorder=3.1, solid_capstyle="round")
        ax.set_xlim(0, nom_km)
        ax.set_ylim(y_lo, y_hi)
        step_km = 1.0 if nom_km >= 1.5 else 0.5
        ax.set_xticks(np.arange(0, nom_km + 1e-6, step_km))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}".replace(".", ",")))
        ax.set_yticks(y_ticks)
        ax.tick_params(axis="both", labelsize=11 * CAP, length=5, width=0.7 * PT, pad=11)
        if k != keys[0]:
            ax.tick_params(axis="y", labelleft=False)
        for yv in y_ticks:
            ax.axhline(yv, color=COL_RULE, linewidth=0.4 * PT, zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_linewidth(0.6 * PT)
            ax.spines[side].set_color(INK_SOFT)
        # подпись профиля — всегда одной строкой
        cap_txt = f'{tr["label"]} · {km_half(tr["length_m"])} · TC {tr["tc"]:.0f} м'
        fcap = 12.5
        ax.set_title(cap_txt, fontsize=fcap * CAP, pad=9, color=INK, fontweight="bold",
                     loc="left", linespacing=1.4)


def legend_item(x, y, kind, label, w=92 * U):
    if kind == "track":
        page.plot([x, x + w], [y, y], color=INK, lw=13.5 * PT, solid_capstyle="butt", zorder=5)
        page.plot([x, x + w], [y, y], color=TRACK, lw=10 * PT, solid_capstyle="butt", zorder=6)
    elif kind == "band":
        page.plot([x, x + w], [y, y], color=INK, lw=10 * PT, solid_capstyle="butt", zorder=5)
        page.plot([x, x + w], [y, y], color=TRACK, lw=7.2 * PT, solid_capstyle="butt", zorder=6)
        page.plot([x + 4 * U, x + w - 4 * U], [y, y],
                  color=CLIMB if label.startswith("Подъём") else DESCENT,
                  lw=3.2 * PT, solid_capstyle="butt", zorder=7)
    elif kind == "flat_band":
        page.plot([x, x + w], [y, y], color=INK, lw=10 * PT, solid_capstyle="butt", zorder=5)
        page.plot([x, x + w], [y, y], color=TRACK, lw=7.2 * PT, solid_capstyle="butt", zorder=6)
        page.plot([x + 4 * U, x + w - 4 * U], [y, y], color=FLAT, lw=3.2 * PT,
                  solid_capstyle="butt", zorder=7)
    elif kind == "badge":
        for off, col in ((-16 * U, CLIMB), (16 * U, DESCENT)):
            page.add_patch(Circle((x + w / 2 + off, y), 13 * U, facecolor="white",
                                  edgecolor=col, linewidth=1.4 * PT, zorder=6))
            page.text(x + w / 2 + off, y, "1", fontsize=14 * CAP, ha="center",
                      va="center_baseline", color=INK, zorder=7)
    elif kind == "danger":
        cx = x + w / 2
        page.add_patch(Circle((cx, y), 17 * U, facecolor="none", edgecolor=HERE_RED,
                              linewidth=2.4 * PT, zorder=6))
        page.add_patch(Circle((cx, y), 13 * U, facecolor="white", edgecolor=DESCENT,
                              linewidth=1.4 * PT, zorder=6.2))
        page.text(cx, y, "2", fontsize=14 * CAP, ha="center", va="center_baseline",
                  color=INK, zorder=7)
    elif kind == "patch":
        page.add_patch(Rectangle((x, y - 13 * U), w, 26 * U, facecolor=label[1],
                                 edgecolor="none", alpha=label[2], zorder=5))
        label = label[0]
    elif kind == "contour":
        for off in (0, 9 * U):
            page.plot([x, x + w], [y + off, y + off], color="#6E8090", lw=0.9 * PT,
                      zorder=6)
    elif kind == "road":
        page.plot([x, x + w], [y, y], color="#6E6A63", lw=2.6 * PT, zorder=5)
        page.plot([x, x + w], [y, y], color="white", lw=1.7 * PT, zorder=6)
    elif kind == "path":
        page.plot([x, x + w], [y, y], color="#8C6D4F", lw=1.3 * PT, linestyle=(0, (3, 2)), zorder=6)
    elif kind == "km":
        page.plot([x + w / 2], [y], marker="o", markersize=19 * PT, markerfacecolor="white",
                  markeredgecolor=INK, markeredgewidth=1.7 * PT, zorder=6)
        page.text(x + w / 2, y, "1", fontsize=12 * CAP, ha="center", va="center_baseline",
                  zorder=7)
    elif kind == "start":
        page.plot([x + w / 2], [y], marker="^", markersize=24 * PT, markerfacecolor=INK,
                  markeredgecolor="white", markeredgewidth=1.5 * PT, zorder=6)
    elif kind == "finish":
        page.scatter([x + w / 2], [y], marker="s", s=(22 * PT) ** 2, facecolor="white",
                     edgecolor=INK, linewidth=1.6 * PT, zorder=6)
        page.scatter([x + w / 2 - 3.6 * U], [y], marker="s", s=(11 * PT) ** 2, facecolor=INK,
                     edgecolor=INK, zorder=7)
    elif kind == "arrow":
        page.plot([x + w / 2], [y], marker=(3, 0, -90), markersize=19 * PT,
                  markerfacecolor=INK, markeredgecolor="white", zorder=6)
    elif kind == "here":
        page.add_patch(Circle((x + w / 2, y), 13 * U, facecolor="white", edgecolor=HERE_RED,
                              linewidth=2.6 * PT, zorder=6))
        page.add_patch(Circle((x + w / 2, y), 5.2 * U, facecolor=HERE_RED, edgecolor="none",
                              zorder=7))
    elif kind == "number":
        page.text(x + w / 2, y, "6", fontsize=17 * CAP, ha="center", va="center_baseline",
                  color=INK,
                  zorder=7, bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none"))
    T(page, x + w + 34 * U, y, label, cap=16.5, color=INK, va="center")


QR_URL = "https://alekcangp.github.io/kgsport/"


def draw_qr(x, y, size):
    """QR-код на интерактивную карту трасс — вектором, без растровой картинки."""
    qr = qrcode.QRCode(border=0, error_correction=qrcode.constants.ERROR_CORRECT_M,
                       box_size=1)
    qr.add_data(QR_URL)
    qr.make(fit=True)
    rows = qr.get_matrix()
    n = len(rows)
    page.add_patch(Rectangle((x, y), size, size, facecolor="white",
                             edgecolor="none", zorder=4))
    cs = size / n
    cells = [(x + j * cs, y + size - (i + 1) * cs) for i, row in enumerate(rows)
             for j, on in enumerate(row) if on]
    page.add_collection(PatchCollection(
        [Rectangle((cx, cy), cs, cs) for cx, cy in cells],
        facecolors=INK, edgecolors="none", zorder=5))


# ---------------------------------------------------------------- значки правил
# Пиктограммы правил — готовые общепринятые значки набора Material Symbols
# (Google, Apache 2.0), контуры лежат в cache/icons.json и пересобираются
# build/fetch_icons.py. Своих рисунков нет.
ICONS = json.loads((CACHE / "icons.json").read_text(encoding="utf-8"))


def icon(name, cx, cy, s, color=INK, z=4):
    """Готовый значок в квадрате s x s (мм на бумаге) с центром (cx, cy)."""
    g = ICONS[name]
    xy = np.column_stack([g["x"], g["y"]]) * s + (cx - 0.5 * s, cy - 0.5 * s)
    page.add_patch(PathPatch(MplPath(xy, np.array(g["codes"], dtype=np.uint8)),
                             facecolor=color, edgecolor="none", zorder=z))


def draw_safety(x0, x1, y0, y1):
    T(page, x0, y1 - dy(28), "БЕЗОПАСНОСТЬ НА ТРАССЕ", cap=22, weight="bold", color=INK)
    rule(x0, y1 - dy(54), x1, y1 - dy(54), lw=0.9, color=INK)
    # значок + текст: правило читается по картинке, текст уточняет
    rules = [
        ("route", "Катайтесь только по своей дистанции и в направлении движения"),
        ("campaign", "Обгоняйте по свободной стороне, предупреждайте голосом"),
        ("block", "Не останавливайтесь на спусках, у поворотов и в узких местах"),
        ("fast_forward", "Уступайте трассу более быстрым лыжникам"),
    ]
    ico = 80.0 * U                       # сторона значка, мм на бумаге
    for i, (name, text) in enumerate(rules):
        y = y1 - dy(128) - i * dy(120)
        icon(name, x0 + ico / 2, y, ico)
        T(page, x0 + ico + 14 * U, y, textwrap.fill(text, 40), cap=17, color=INK,
          va="center", linespacing=1.35)
    # под правилами — QR на интерактивную карту трасс
    # код занимает всю высоту, оставшуюся под правилами (от строки атрибуции
    # до значков), подписи идут над ним
    qs = 265.0                           # сторона кода, мм на бумаге
    qy = 145.0                           # низ кода, мм на бумаге
    draw_qr(x0, qy, qs)
    tx = x0 + qs + 22.0                  # подписи справа от кода
    yc = qy + qs / 2.0                   # центруются по высоте кода
    T(page, tx, yc + 52.0, "ИНТЕРАКТИВНАЯ", cap=17, weight="bold", color=INK)
    T(page, tx, yc + 22.0, "КАРТА ТРАСС", cap=17, weight="bold", color=INK)
    T(page, tx, yc - 18.0, "Все треки — на телефоне.", cap=15, color=INK)
    T(page, tx, yc - 44.0, "Навигация по трассам.", cap=15, color=INK)


def draw_legend(x0, x1, y0, y1, bottom=None):
    T(page, x0, y1 - dy(28), "УСЛОВНЫЕ ОБОЗНАЧЕНИЯ", cap=22, weight="bold", color=INK)
    rule(x0, y1 - dy(54), x1, y1 - dy(54), lw=0.9, color=INK)
    items = [
        ("track", "Трасса"),
        ("band", "Подъём"),
        ("band", "Спуск"),
        ("flat_band", "Ровный участок"),
        ("patch", ("Лес",) + FOREST_STYLE.get(BASEMAP, (FOREST_FILL, 0.30))),
        ("patch", ("Открытое пространство", "#DCD9C6", 0.9)),
        ("contour", "Горизонтали через 2 м"),
        ("km", "Километровая отметка"),
        ("start", "Старт"),
        ("finish", "Финиш"),
        ("arrow", "Направление движения"),
        ("badge", "Номер подъёма / спуска"),
        ("danger", "Опасный спуск"),
        ("here", "Вы здесь"),
    ]
    top = y1 - dy(96)
    base = bottom if bottom is not None else y0 + dy(24)
    step = (top - base) / (len(items) - 1)
    for i, (kind, label) in enumerate(items):
        legend_item(x0 + dx(8), top - i * step, kind, label)


def km_half_num(m):
    """Длина в км, округлённая до 0,5 км (приближённое значение для таблицы)."""
    return f'{round(m / 500.0) * 0.5:.1f}'.replace(".", ",")


def km_half(m):
    """Длина трассы с округлением до 0,5 км — для подзаголовков карт."""
    txt = km_half_num(m)
    if txt.endswith(",0"):
        txt = txt[:-2]
    return txt + " км"


def km_exact(m):
    """Фактическая длина трека с точностью до 10 м."""
    return f'{m / 1000:.2f}'.replace(".", ",") + " км"


def course_str(seg):
    by_label = {}
    for c in seg["courses"]:
        by_label.setdefault(c["label"], set()).add(c["dir"])
    order = [d["label"] for d in DIST_VIEW]
    out = []
    for lab in sorted(by_label, key=lambda l: order.index(l) if l in order else 99):
        out.append(lab)
    return ", ".join(out)


def tc_text(tr):
    """TC в таблице; для 3Б показываем 39 (усечение 39,6 по замечанию заказчика)."""
    if tr["label"] == "3Б":
        return "39"
    return f'{tr["tc"]:.0f}'


def draw_distance_table(x0, x1, y0, y1, bottom=None):
    T(page, x0, y1 - dy(28), "ПАРАМЕТРЫ ТРАСС", cap=22, weight="bold", color=INK)
    cols = ["Трасса", "Длина,\n~км", "HD,\nм", "TC,\nм", "MC,\nм", "imax,\n%"]
    widths = [0.10, 0.24, 0.14, 0.18, 0.15, 0.19]
    xs = [x0]
    for w_ in widths[:-1]:
        xs.append(xs[-1] + w_ * (x1 - x0))
    edges = [xs[j] + widths[j] * (x1 - x0) for j in range(len(cols) - 1)] + [x1]
    rule(x0, y1 - dy(54), x1, y1 - dy(54), lw=1.0, color=INK)
    hy = y1 - dy(112)
    rows_top = hy - dy(40)
    # шапка — по центру своей полосы между верхней линейкой и строками,
    # одинаково для всех колонок (и однострочных, и двухстрочных)
    h_mid = ((y1 - dy(54)) + rows_top) / 2.0
    for j, (cx, c) in enumerate(zip(xs, cols)):
        T(page, (xs[j] + edges[j]) / 2.0, h_mid, c, cap=14, weight="bold", color=INK,
          ha="center", va="center", linespacing=1.45)
    notes = [
        "Длина — протяжённость трассы по треку",
        "HD (перепад высот) — разница высот между высшей и низшей точками трассы",
        "TC (сумма перепадов высот) — общая сумма всех подъёмов на трассе",
        "MC (максимальный подъём) — самый большой подъём на трассе",
        "PHD (частичный перепад высот) — перепад высот участка",
        "iср — средний уклон участка",
        "imax — максимальный уклон на трассе",
    ]
    # высота строк подбирается так, чтобы все расшифровки поместились под таблицей;
    # при заданном bottom последняя строка расшифровок встаёт вровень с ним
    notes_need = dy(30) + dy(22) * (len(notes) - 1) + dy(12)
    if bottom is not None:
        yend = bottom + dy(30) + dy(22) * (len(notes) - 1)
        row_h = (rows_top - yend) / len(DIST_VIEW)
    else:
        row_h = min(dy(120), (rows_top - y0 - notes_need) / len(DIST_VIEW))
    for i, d in enumerate(DIST_VIEW):
        tr = TRACKS[d["key"]]
        yc = rows_top - row_h * (i + 0.5)
        if i % 2 == 0:
            page.add_patch(Rectangle((x0 - dx(8), rows_top - row_h * (i + 1)),
                                     (x1 - x0) + dx(16), row_h,
                                     facecolor="#EEF1F2", edgecolor="none", zorder=0))
        vals = [tr["label"], km_half_num(tr["length_m"]),
                f'{tr["hd"]:.0f}', tc_text(tr),
                f'{tr["mc"]:.0f}' if tr["mc"] > 0 else "—",
                f'{tr["imax"]:.0f}' if tr["imax"] > 0 else "—"]
        for j, (cx, v) in enumerate(zip(xs, vals)):
            T(page, (xs[j] + edges[j]) / 2.0, yc, v, cap=18, color=INK,
              weight="bold" if j == 0 else "normal", ha="center", va="center")
    yend = rows_top - len(DIST_VIEW) * row_h
    rule(x0, yend, x1, yend, lw=1.0, color=INK)
    for i, n in enumerate(notes):
        T(page, x0, yend - dy(30) - i * dy(22), n, cap=13, color=INK_SOFT, va="center")


def draw_segments_table(x0, x1, y0, y1):
    T(page, x0, y1 - dy(28), "ПОДЪЁМЫ И СПУСКИ", cap=22, weight="bold", color=INK)

    cols = ["№\n\u00a0", "Начало,\nкм", "Длина,\nм", "PHD,\nм", "iср,\n%", "imax,\n%", "Трассы\n\u00a0"]
    widths = [0.06, 0.145, 0.125, 0.115, 0.10, 0.11, 0.345]
    xs = [x0]
    for w_ in widths[:-1]:
        xs.append(xs[-1] + w_ * (x1 - x0))
    edges = [xs[j] + widths[j] * (x1 - x0) for j in range(len(cols) - 1)] + [x1]
    # строки бело-серой заливки шире колонок на 8 мм — линии выравниваем по ним
    tx0, tx1 = x0 - dx(8), x1 + dx(8)
    rule(tx0, y1 - dy(54), tx1, y1 - dy(54), lw=0.9, color=INK)

    # оба блока строятся одинаково: заголовок по центру между линейками,
    # одна высота строки на оба блока
    n_tot = sum(1 for s in SEGMENTS)
    avail = (y1 - dy(68)) - y0
    row_h = min(dy(42.0), (avail - dy(250.0)) / n_tot)
    cursor = y1 - dy(54)
    for typ in ("climb", "descent"):
        top = cursor
        # заголовок блока — по центру полосы из двух линеек (по центру прописных)
        # заголовок блока — по оптическому центру прописных между линейками
        # (bbox со спуском пуст, поэтому центруем по контуру букв)
        hcap = 17
        htxt = "ПОДЪЁМЫ" if typ == "climb" else "СПУСКИ"
        tp = TextPath((0, 0), htxt, size=hcap * CAP,
                      prop=FontProperties(family="Arial", weight="bold"))
        hb = tp.get_extents()
        y_mid = top - dy(42.0) / 2.0 - (0.35278 * (hb.y0 + hb.y1) / 2.0)
        T(page, x0, y_mid, htxt, cap=hcap, weight="bold",
          color=CLIMB if typ == "climb" else DESCENT, va="baseline")
        rule(tx0, top - dy(42), tx1, top - dy(42), lw=0.9, color=INK)
        hy = top - dy(104)
        for j, (cx, c) in enumerate(zip(xs, cols)):
            # шапки — по центру колонки
            T(page, (xs[j] + edges[j]) / 2.0, hy, c, cap=13, weight="bold",
              color=INK, va="bottom", ha="center", linespacing=1.45)

        rows = [s for s in SEGMENTS if s["type"] == typ]
        for i, s in enumerate(rows):
            yc = hy - dy(16) - row_h * (i + 0.5)
            if i % 2 == 1:
                page.add_patch(Rectangle((x0 - dx(8), yc - row_h / 2), (x1 - x0) + dx(16),
                                         row_h, facecolor="#F1F3F4", edgecolor="none",
                                         zorder=0))
            page.add_patch(Rectangle((x0 - dx(6), yc - dy(8.5)), dx(9), dy(17),
                                     facecolor=CLIMB if typ == "climb" else DESCENT,
                                     edgecolor="none", zorder=3))
            vals = [str(s["num"]), f'{s["start_m"] / 1000:.2f}'.replace(".", ","),
                    f'{s["len_m"]:.0f}', f'{s["phd"]:+.0f}', f'{s["grad_mean"]:+.0f}',
                    f'{s["grad_max"]:+.0f}', course_str(s)]
            for j, (cx, v) in enumerate(zip(xs, vals)):
                T(page, (xs[j] + edges[j]) / 2.0, yc, v,
                  cap=14, color=INK, weight="bold" if j == 0 else "normal",
                  ha="center", va="center")
        y_last = hy - dy(16) - len(rows) * row_h
        rule(tx0, y_last - dy(8), tx1, y_last - dy(8), lw=0.9, color=INK)
        # следующий блок начинается от этой же линейки — заголовок снова по центру
        cursor = y_last - dy(8)


if __name__ == "__main__":
    main()
