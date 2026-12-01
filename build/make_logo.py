"""Готовит cache/logo.png: ровная круглая кромка логотипа для шапки.

Источник og-image.png — 1024x1024 без прозрачности, фон того же светло-голубого
цвета, что и кант эмблемы, а её внешняя граница неровная (разброс радиуса ~8 px).
Скрипт центрирует эмблему, обрезает её аккуратным кругом и печёт ровный светлый
кант, чтобы на печати кромка была идеально круглой.
"""
import numpy as np
from PIL import Image

from common import CACHE, ROOT

SRC = ROOT / "og-image.png"
DST = CACHE / "logo.png"
S = 1024                       # сторона выходного изображения
BORDER_PX = 11.0               # ширина ровного светлого канта (в пикселях источника)
BG = np.array([169.0, 222.0, 253.0])      # фон/кант эмблемы в источнике


def main():
    a = np.array(Image.open(SRC).convert("RGB")).astype(float)
    h, w, _ = a.shape
    isbg = np.abs(a - BG).sum(axis=2) < 45

    ys, xs = np.where(~isbg)
    cx, cy = xs.mean(), ys.mean()

    # внешний радиус неровной границы эмблемы по 720 углам
    rad = []
    for k in range(720):
        th = 2 * np.pi * k / 720
        dx, dy = np.cos(th), np.sin(th)
        rr = min(w, h) / 2 - 1.0
        while rr > 200:
            x, y = int(round(cx + dx * rr)), int(round(cy + dy * rr))
            if 0 <= x < w and 0 <= y < h and not isbg[y, x]:
                rad.append(rr)
                break
            rr -= 1
    r_max = max(rad)

    r_cover = r_max - 2.0                  # аккуратный круг поверх неровной кромки
    r_clip = r_cover + BORDER_PX           # внешний радиус светлого канта
    print(f"центроид=({cx:.1f}, {cy:.1f})  r внеш. границы max={r_max:.0f}  "
          f"R_cover={r_cover:.0f}  R_clip={r_clip:.0f}")

    yy, xx = np.mgrid[0:S, 0:S]
    d_clip = np.hypot(xx - S / 2, yy - S / 2)
    d_cover = d_clip                       # та же метрика вокруг центра канвы

    out = np.zeros((S, S, 4), float)
    out[..., 0], out[..., 1], out[..., 2] = BG
    out[..., 3] = np.clip(r_clip + 0.5 - d_clip, 0, 1) * 255.0   # антиалиас внешнего края

    # источник, совмещённый по центроиду
    src_x = np.clip((xx - (S / 2 - cx)).round().astype(int), 0, w - 1)
    src_y = np.clip((yy - (S / 2 - cy)).round().astype(int), 0, h - 1)
    med = a[src_y, src_x]
    m = np.clip(r_cover + 0.5 - d_cover, 0, 1)[..., None]
    out[..., :3] = med * m + out[..., :3] * (1 - m)

    Image.fromarray(out.round().clip(0, 255).astype(np.uint8), "RGBA").save(DST)
    print("сохранено:", DST)


if __name__ == "__main__":
    main()