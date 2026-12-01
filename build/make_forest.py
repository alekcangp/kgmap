"""Маска лесных массивов по безоблачной мозаике Sentinel-2 (EOX).

OSM описывает лес только фрагментами (12 контуров, 18 га), поэтому векторные
подложки берут лес из снимка: вегетационный индекс + тёмная крона, затем
морфология и мягкая кромка. Результат — cache/forest.png в привязке s2_meta.
"""
import json

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from common import CACHE, ROOT

S2 = CACHE / "s2.jpg"
META = CACHE / "s2_meta.json"
OUT = CACHE / "forest.png"
OUT_META = CACHE / "forest_meta.json"

PX_M = 1.35          # метров на пиксель в мозаике s2 z16
MIN_AREA_HA = 0.10   # мельче не рисуем
VEG_ND = 0.12        # крона заметно зеленее и темнее открытых склонов/полян
BRIGHT = 40.0        # порог яркости по гистограмме летней мозаики


def main():
    img = np.asarray(Image.open(S2).convert("RGB")).astype(np.float32)
    meta = json.loads(META.read_text(encoding="utf-8"))
    h, w = img.shape[:2]

    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    br = 0.299 * r + 0.587 * g + 0.114 * b
    nd = (g - r) / np.maximum(g + r, 1e-3)
    # крона: тёмная и зелёная; поля, склоны, крыши и вода в маску не попадают
    mask = (br < BRIGHT) & (nd > VEG_ND)

    # убираем шум кадров и склеиваем кроны в массивы
    mask = ndi.median_filter(mask, size=3)
    mask = ndi.binary_opening(mask, iterations=2)
    mask = ndi.binary_closing(mask, iterations=3)
    mask = ndi.binary_fill_holes(mask)
    lab, n = ndi.label(mask)
    if n:
        sizes = np.bincount(lab.ravel())
        keep = sizes >= MIN_AREA_HA * 1e4 / (PX_M * PX_M)
        keep[0] = False
        mask = keep[lab]
    soft = ndi.gaussian_filter(mask.astype(np.float32), 2.2)
    soft = np.clip((soft - 0.18) / 0.64, 0.0, 1.0)

    Image.fromarray((soft * 255).astype(np.uint8)).save(OUT)
    OUT_META.write_text(json.dumps(dict(meta, source="s2", px_m=PX_M)), encoding="utf-8")
    print("лес: %.1f%% кадра, пятен %d" % (100 * mask.mean(), n))

    # калибровка: маска поверх снимка
    for name, (r0, r1, c0, c1) in {
        "north": (0, h // 3, 0, w),
        "west": (h // 3, 2 * h // 3, 0, w // 2),
        "south": (2 * h // 3, h, 0, w),
    }.items():
        crop = img[r0:r1, c0:c1].copy()
        m = mask[r0:r1, c0:c1]
        crop[m] = crop[m] * 0.45 + np.array([70, 160, 90]) * 0.55
        Image.fromarray(np.clip(crop, 0, 255).astype(np.uint8)).resize(
            (640, max(1, int(640 * crop.shape[0] / crop.shape[1])))).save(
            ROOT / ".tmp" / f"forest_{name}.jpg", quality=86)


if __name__ == "__main__":
    main()
