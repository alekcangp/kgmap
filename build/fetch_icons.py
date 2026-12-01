"""Значки правил безопасности — из готового набора Material Symbols (Apache 2.0).

Скачивает общепринятые пиктограммы из открытой библиотеки и складывает их
векторные контуры в cache/icons.json (x, y в 0…1, y вверх; codes — команды
matplotlib Path). render.py рисует их как есть — своих рисунков нет.
Нужен только при пересборке значков: pip install svgpath2mpl
"""
import json
import re
import urllib.request
from pathlib import Path

import numpy as np
from matplotlib.path import Path as MplPath
from svgpath2mpl import parse_path

# имя в наборе -> зачем: своя трасса и направление, предупреждение голосом,
# запрет остановки, уступить более быстрым
ICONS = ("route", "campaign", "block", "fast_forward")
URL = "https://unpkg.com/@material-symbols/svg-400@latest/outlined/{}.svg"
OUT = Path(__file__).resolve().parent / "cache" / "icons.json"
GRID = 960.0          # сетка Material Symbols: viewBox 0 -960 960 960


def fetch(name):
    svg = urllib.request.urlopen(URL.format(name), timeout=60).read().decode()
    paths = [parse_path(d) for d in re.findall(r'<path[^>]*\sd="([^"]+)"', svg)]
    if not paths:
        raise SystemExit(f"в {name} нет контуров")
    p = paths[0] if len(paths) == 1 else MplPath.make_compound_path(*paths)
    v = np.asarray(p.vertices, dtype=float).copy()
    v[:, 1] += GRID                      # viewBox: y от -960 до 0
    # вписываем значок в квадрат 0…1 по его собственным границам — значки
    # набора имеют разный запас, а в списке должны быть одного размера
    lo, hi = v.min(axis=0), v.max(axis=0)
    v = (v - lo) / max(hi - lo)
    pad = (1.0 - (hi - lo) / max(hi - lo)) / 2.0      # центрируем по меньшей оси
    v += pad
    return {"x": np.round(v[:, 0], 4).tolist(),
            "y": np.round(v[:, 1], 4).tolist(),
            "codes": np.asarray(p.codes, dtype=int).tolist()}


def main():
    data = {name: fetch(name) for name in ICONS}
    OUT.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    for name, g in data.items():
        print(f"{name:14s} точек {len(g['x']):4d}")


if __name__ == "__main__":
    main()
