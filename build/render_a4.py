#!/usr/bin/env python3
"""Отдельные листы A4: одна трасса на лист, карта как на плитке постера.

Подъёмы и спуски показаны частыми стрелками вдоль участка:
спуск — синие стрелки по направлению движения,
подъём — красные стрелки против направления движения.
"""
import os

# листы A4 рассчитаны на графику постера 2450 x 3800 мм: пиним эталон,
# чтобы смена размера баннера их не меняла
os.environ.setdefault("POSTER_W_MM", "2450")
os.environ.setdefault("POSTER_H_MM", "3800")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Polygon, Rectangle

import render as R
from common import OUT

W, H = 210.0, 297.0          # A4, мм
M = 14.0                     # поле листа
RED = R.HERE_RED             # подъём
BLUE = R.DESCENT             # спуск
ORDER = ["1A", "1B", "3A", "3B", "5A", "5B"]
STEP_MM = 13.0               # шаг стрелок на печати
SIZE_MM = 5.2                # длина стрелки на печати

# размеры на постере рассчитаны на лист 2450 мм; для A4 уменьшаем всю графику
K = 0.2525
R.U, R.CAP, R.PT = R.U * K, R.CAP * K, R.PT * K


def cap(h_mm):
    """Значение cap= для R.T, дающее прописные высотой ~h_mm миллиметров."""
    return h_mm / (R.CAP * 0.3528 * 0.70)


def arrow(ax, px, py, ux, uy, size, color):
    """Стрелка вдоль трассы: центр в точке, остриё по направлению (ux, uy)."""
    nx, ny = -uy, ux
    h = size * 0.5
    w = size * 0.30
    ax.add_patch(Polygon([(px + ux * h, py + uy * h),
                          (px - ux * h + nx * w, py - uy * h + ny * w),
                          (px - ux * h - nx * w, py - uy * h - ny * w)],
                         closed=True, facecolor=color, edgecolor="white",
                         linewidth=1.0 * R.PT, joinstyle="miter", zorder=13.2))


def hatch(ax, track, mm_per_m):
    """Частые стрелки вдоль каждого подъёма и спуска."""
    pts = np.array(track["pts"], dtype=float)
    step = STEP_MM / mm_per_m
    size = SIZE_MM / mm_per_m
    for sgm in track["segments"]:
        i0, i1 = sgm["i0"], sgm["i1"]
        if i1 - i0 < 2:
            continue
        xs, ys = pts[i0:i1 + 1, 0], pts[i0:i1 + 1, 1]
        seg = np.hypot(np.diff(xs), np.diff(ys))
        keep = seg > 1e-6
        if not keep.all():                     # выкидываем точки-дубли
            xs = np.concatenate([[xs[0]], xs[1:][keep]])
            ys = np.concatenate([[ys[0]], ys[1:][keep]])
            seg = np.hypot(np.diff(xs), np.diff(ys))
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        total = cum[-1]
        back = sgm["phd"] > 0                  # подъём: стрелки против движения
        color = RED if back else BLUE
        k = 1
        while k * step < total - 0.55 * step:
            d = k * step
            j = min(max(int(np.searchsorted(cum, d) - 1), 0), len(seg) - 1)
            t = (d - cum[j]) / seg[j]
            px = xs[j] + (xs[j + 1] - xs[j]) * t
            py = ys[j] + (ys[j + 1] - ys[j]) * t
            ux, uy = xs[j + 1] - xs[j], ys[j + 1] - ys[j]
            ln = np.hypot(ux, uy)
            ux, uy = ux / ln, uy / ln
            if back:
                ux, uy = -ux, -uy
            arrow(ax, px, py, ux, uy, size, color)
            k += 1


def draw_bar(page, mm_per_m, denom, y=21.0):
    """Масштабная линейка под картой, длина — около 60 мм на печати."""
    bar_m = min((40, 100, 200, 300, 400, 500), key=lambda t: abs(t * mm_per_m - 60.0))
    length = bar_m * mm_per_m
    hbar = 1.4
    x = M + 2.0
    for i in range(4):
        page.add_patch(Rectangle((x + length * i / 4, y), length / 4, hbar,
                                 facecolor=R.INK if i % 2 == 0 else "white",
                                 edgecolor=R.INK, linewidth=0.5, zorder=5))
    for i in range(5):
        R.T(page, x + length * i / 4, y + hbar + 0.9, str(int(i * bar_m / 4)),
            cap=cap(2.4), color=R.INK, ha="center", va="bottom", zorder=5)
    R.T(page, x + length + 5.5, y + hbar + 0.9, "м", cap=cap(2.4), color=R.INK,
        va="bottom", zorder=5)


def page_fig(key):
    """Один лист A4 с картой трассы; возвращает (fig, масштаб)."""
    tr = R.TRACKS[key]
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))
    page = fig.add_axes([0, 0, 1, 1])
    page.set_xlim(0, W)
    page.set_ylim(0, H)
    page.set_axis_off()
    page.add_patch(Rectangle((0, 0), W, H, facecolor=R.PAPER, edgecolor="none",
                             zorder=-50))
    R.page, R.fig = page, fig

    rect = dict(x0=M, x1=W - M, y0=33.0, y1=248.0)
    denom = R.fit_scale([key], rect)
    mm_per_m = 1000.0 / denom
    R.T(page, M, 273, f'Трасса {tr["label"]} · {R.km_half(tr["length_m"])}',
        cap=cap(7.2), weight="bold", color=R.INK)
    R.T(page, M, 264, R.TRACK_DESC.get(tr["label"], ""), cap=cap(3.2), color=R.INK_SOFT)
    R.T(page, W - M, 273, f"1:{denom}", cap=cap(5.6), weight="bold", color=R.INK,
        ha="right")
    page.plot([M, W - M], [257, 257], color=R.COL_RULE, linewidth=0.9,
              solid_capstyle="butt", zorder=2)

    # карта
    ax = fig.add_axes([rect["x0"] / W, rect["y0"] / H,
                       (rect["x1"] - rect["x0"]) / W,
                       (rect["y1"] - rect["y0"]) / H])
    w_m = (rect["x1"] - rect["x0"]) / mm_per_m
    h_m = (rect["y1"] - rect["y0"]) / mm_per_m
    bx0, bx1, by0, by1 = R.track_bbox([key])
    cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
    x0, x1 = cx - w_m / 2, cx + w_m / 2
    y0, y1 = cy - h_m / 2, cy + h_m / 2
    ax.set_xlim(x1, x0)                     # разворот на 180°, как на постере
    ax.set_ylim(y1, y0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    if R.BASEMAP == "satellite":
        ax.imshow(R.sat_rgb(x0, x1, y0, y1), extent=[x0, x1, y0, y1], origin="lower",
                  interpolation="bilinear", resample=True, zorder=0, aspect="auto")
    elif R.BASEMAP == "sat3d":
        ax.imshow(R.sat3d_rgb(x0, x1, y0, y1), extent=[x0, x1, y0, y1], origin="lower",
                  interpolation="bilinear", resample=True, zorder=0, aspect="auto")
    elif R.BASEMAP == "scheme":
        ax.set_facecolor("#F7F5EF")
    elif R.BASEMAP == "light":
        ax.set_facecolor("#FCFCF8")
        ax.imshow(R.light_rgb(x0, x1, y0, y1), extent=[x0, x1, y0, y1], origin="lower",
                  interpolation="bilinear", resample=True, zorder=0, aspect="auto")
    else:
        ax.imshow(R.relief_rgb(x0, x1, y0, y1), extent=[x0, x1, y0, y1], origin="lower",
                  interpolation="nearest", resample=False, zorder=0, aspect="auto")
    if R.FOREST_MASK is not None:
        ax.imshow(R.forest_rgba(x0, x1, y0, y1), extent=[x0, x1, y0, y1], origin="lower",
                  interpolation="bilinear", resample=True, zorder=1.55, aspect="auto")
    R.draw_osm(ax, x0, x1, y0, y1, R.OSM)
    R.draw_contours(ax, x0, x1, y0, y1)
    R.draw_track(ax, tr, mm_per_m, [], here=(key == R.HERE_MAP_KEY))
    if key == R.HERE_MAP_KEY:
        R.draw_here(ax, mm_per_m)
    hatch(ax, tr, mm_per_m)

    # северная стрелка у правой верхней кромки карты (север внизу листа)
    mu = 1.0 / mm_per_m                     # 1 мм на бумаге в метрах карты
    xl, xr = ax.get_xlim()
    right = 1.0 if xr > xl else -1.0
    nx = xr - right * 13.0 * mu
    ny = ax.get_ylim()[1] + 10.0 * mu
    half, hgt = 5.0 * mu, 11.0 * mu
    ax.add_patch(Rectangle((nx - half - 2.5 * mu, ny - 3.0 * mu),
                           2 * half + 5.0 * mu, hgt + 8.0 * mu,
                           facecolor="white", edgecolor="none", alpha=0.75,
                           zorder=17, clip_on=False))
    ax.add_patch(Polygon([[nx, ny + hgt], [nx - half, ny], [nx, ny]], closed=True,
                         facecolor=R.INK, edgecolor="none", zorder=18, clip_on=False))
    ax.add_patch(Polygon([[nx, ny + hgt], [nx + half, ny], [nx, ny]], closed=True,
                         facecolor="white", edgecolor=R.INK, linewidth=0.5,
                         zorder=18, clip_on=False))
    ax.text(nx, ny - 1.8 * mu, "С", fontsize=cap(4.8) * R.CAP, fontweight="bold",
            ha="center", va="bottom", color=R.INK, zorder=19)

    draw_bar(page, mm_per_m, denom)

    # условные обозначения стрелок
    ly = 10.5
    s = 4.6
    page.add_patch(Polygon([(M + s, ly), (M + s * 0.12, ly + s * 0.44),
                            (M + s * 0.12, ly - s * 0.44)], closed=True,
                           facecolor=BLUE, edgecolor="none", zorder=5))
    R.T(page, M + 6.6, ly, "Спуск — по направлению движения", cap=cap(3.1),
        color=R.INK, va="center")
    lx = M + 88.0
    page.add_patch(Polygon([(lx, ly), (lx + s * 0.88, ly + s * 0.44),
                            (lx + s * 0.88, ly - s * 0.44)], closed=True,
                           facecolor=RED, edgecolor="none", zorder=5))
    R.T(page, lx + 6.6, ly, "Подъём — против движения", cap=cap(3.1),
        color=R.INK, va="center")
    return fig, denom


def main():
    out = OUT / "a4"
    out.mkdir(parents=True, exist_ok=True)
    for key in ORDER:
        fig, denom = page_fig(key)
        path = out / f"trail_{key}_A4.pdf"
        with PdfPages(path) as pdf:
            pdf.savefig(fig)
        plt.close(fig)
        print(f"  {path.name}: Трасса {R.TRACKS[key]['label']}, 1:{denom}")


if __name__ == "__main__":
    main()
