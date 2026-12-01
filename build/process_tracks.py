"""GPX -> профиль, нумерация подъёмов и спусков, набор высоты.

Правило участка: непрерывный отрезок со |уклоном| > 3 град (5.24 %) длиной >= 10 м.
Склоны нумеруются раздельно по типу: подъёмы 1–8 (шесть на основном круге 5А,
«бугор» и встречный подъём 1А) и спуски 1–7. Один и тот же склон, пройденный
дважды (круги «туда-обратно»), остаётся одним номером; коридор, пронумерованный
в обратном направлении, — отдельный склон со своим номером.

Набор высоты (TC) — сумма всех положительных приращений сглаженного профиля.
"""
import json
from itertools import combinations
from math import radians, tan

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter
from scipy.spatial import cKDTree
from xml.etree import ElementTree as ET

from scipy.interpolate import RegularGridInterpolator

from common import (CACHE, DISTANCES, LAT0, LON0, M_PER_DEG_LAT, M_PER_DEG_LON, ROOT,
                    load_dem, merc)

STEP = 4.0
SMOOTH_WIN = 21
TC_WIN = 5
GRAD_WIN = 21
THR_PCT = tan(radians(3.0)) * 100.0
MIN_LEN = 10.0
MIN_PHD = 3.0
MERGE_GAP = 45.0
BLEND_M = 60.0     # длина сглаживания ступеньки высоты на стыке круга и выбега, м
FLAT_MAX = 150.0   # FIS ICR: MC прерывается ровным участком длиннее, м
DROP_MAX = 10.0    # ... или спуском по высоте больше, м
MATCH_DIST = 10.0
PAIR_COV = 0.35     # один и тот же склон, пройденный вверх и вниз
PAIR_LEN = 0.15     # и длина должна совпадать (доля)
COVER_MIN = 0.75
MAIN = "5A"

# --- правки высот отдельных записей (барометрические артефакты трекеров) ---
# дно оврага (склон 6↓/6↑) на этих записях занижено относительно DEM и других
# треков: плавно подтягиваем низ профиля к рельефу (максимум подъёма, м)
LIFT_TO_DEM = {"3A": 6.0, "3B": 6.0, "5A": 6.0, "5B": 6.0}
# запись 5B.gpx (5Б) «шумит» на ровном «Леденце»: ~20 м ложного набора высоты;
# подавляем мелкий барометрический шум (сигма, м)
DENOISE_SIGMA = {"5B": 25.0}
DEM_W = 120.0      # окно сглаживания поправки к рельефу, м
# --- общий вертикальный датум и общая кривая на перекрытых участках ---
ALIGN_TOL = 6.0    # совпадение точек разных записей, м
CONS_R = 15.0      # радиус соседства записей для консенсуса, м
CONS_DE = 8.0      # не смешивать точки с разницей высот больше, м (разные трассы рядом)


def read_gpx(path):
    root = ET.parse(path).getroot()
    pts = [(float(p.get("lat")), float(p.get("lon")),
            float(p.findtext("{http://www.topografix.com/GPX/1/1}ele") or 0.0))
           for p in root.iter("{http://www.topografix.com/GPX/1/1}trkpt")]
    if not pts:
        pts = [(float(p.get("lat")), float(p.get("lon")), float(p.findtext("ele") or 0.0))
               for p in root.iter("trkpt")]
    return np.array(pts, dtype=float)


def resample(raw, step=STEP):
    """Трек -> шаг 4 м; высота возвращается без сглаживания."""
    x, y = merc(raw[:, 0], raw[:, 1])
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    ss = np.arange(0.0, s[-1], step)
    xi, yi = np.interp(ss, s, x), np.interp(ss, s, y)
    ei = np.interp(ss, s, raw[:, 2])
    return ss, xi, yi, ei


def trim_track(ss, x, y, e_raw, trim_m, max_gap=60.0):
    """Обрезать трек по первому замыканию круга: s >= trim_m и точка в <= max_gap м от старта."""
    d = np.hypot(x - x[0], y - y[0])
    cand = np.where((ss >= trim_m) & (d <= max_gap))[0]
    if not len(cand):
        return ss, x, y, e_raw, False
    i = int(cand[0]) + 1
    if i >= len(ss) - 2:
        return ss, x, y, e_raw, False
    return ss[:i] - ss[0], x[:i], y[:i], e_raw[:i], True


def cut_lap(ss, x, y, e_raw, lap_m, tail_m):
    """Один круг вместо двух: обрезать запись по ~lap_m и приклеить выбег.

    Выбег — последние tail_m метров записи (от вершины круга к финишной створе).
    Точка стыка выбирается по геометрии: ближайшая к началу выбега точка конца
    круга; ступенька высоты на стыке сглаживается, чтобы профиль был без излома.
    """
    n = len(ss)
    j = int(np.searchsorted(ss, ss[-1] - tail_m))
    if j >= n - 2:
        return ss, x, y, e_raw, False
    lo = int(np.searchsorted(ss, lap_m - 80.0))
    hi = int(np.searchsorted(ss, lap_m + 80.0)) + 1
    cand = np.hypot(x[lo:hi] - x[j], y[lo:hi] - y[j])
    i = lo + int(np.argmin(cand))
    if i >= j - 4:
        return ss, x, y, e_raw, False
    ss2 = np.concatenate([ss[:i + 1], ss[i] + (ss[j:] - ss[j])])
    x2 = np.concatenate([x[:i + 1], x[j:]])
    y2 = np.concatenate([y[:i + 1], y[j:]])
    e2 = np.concatenate([e_raw[:i + 1], e_raw[j:]])
    dh = e2[i + 1] - e2[i]
    k = min(int(round(BLEND_M / STEP)), i + 1)
    if abs(dh) > 0.05 and k > 2:
        e2[i - k + 1:i + 1] = e2[i - k + 1:i + 1] + np.linspace(0.0, dh, k)
    return ss2 - ss2[0], x2, y2, e2, True


def smooth(e, win=SMOOTH_WIN):
    w = min(win, (len(e) // 2) * 2 - 1)
    return savgol_filter(e, w, 2) if w >= 5 else e


def total_climb(e):
    """Суммарный набор высоты: сумма положительных приращений профиля."""
    d = np.diff(smooth(e, TC_WIN))
    return float(d[d > 0].sum())


_DEM = None


def dem_at(x, y):
    """Высота рельефа DEM в точках местности (метры)."""
    global _DEM
    if _DEM is None:
        d = load_dem()
        lat, ele = d["lat"], d["ele"]
        if lat[0] > lat[-1]:
            lat, ele = lat[::-1], ele[::-1, :]
        _DEM = RegularGridInterpolator((lat, d["lon"]), ele, bounds_error=False,
                                       fill_value=None)
    return _DEM(np.column_stack([y / M_PER_DEG_LAT + LAT0, x / M_PER_DEG_LON + LON0]))


def condition(key, ss, x, y, e):
    """Убрать барометрические артефакты записи: шум и заниженное дно оврага."""
    e = np.asarray(e, dtype=float)
    step = float(np.mean(np.diff(ss))) if len(ss) > 1 else STEP
    sig = DENOISE_SIGMA.get(key)
    if sig:
        e = gaussian_filter1d(e, sig / step, mode="nearest")
    # трек — замкнутый круг: барометр «уводит» финиш относительно старта;
    # снимаем линейный дрейф, чтобы старт и финиш стояли на одном уровне
    drift = e[-1] - e[0]
    if abs(drift) > 0.05:
        e = e - np.linspace(0.0, drift, len(e))
    # после снятия дрейфа дно оврага может уехать от рельефа — плавно
    # подтягиваем низ профиля к DEM (максимум подъёма, м)
    cap = LIFT_TO_DEM.get(key)
    if cap:
        off = gaussian_filter1d(dem_at(x, y) - e, DEM_W / step, mode="nearest")
        e = e + np.clip(off, 0.0, cap)
    return e


def align_offsets(raw, verbose=True):
    """Единый вертикальный датум: жёсткий сдвиг каждой записи по общим точкам.

    Пара записей даёт уравнение o_a - o_b = -(медиана разницы высот на их общих
    точках); решаем МНК с эталоном MAIN (его сдвиг нулевой). Постоянный сдвиг
    не меняет уклоны, нумерацию склонов и набор высоты — только уровень.
    """
    keys = list(raw)
    pos = {k: np.column_stack([raw[k]["x"], raw[k]["y"]]) for k in keys}
    trees = {k: cKDTree(pos[k]) for k in keys}
    idx = {k: i for i, k in enumerate(keys)}
    rows, rhs = [], []
    for a, b in combinations(keys, 2):
        d, i = trees[b].query(pos[a])
        m = d < ALIGN_TOL
        n = int(m.sum())
        if n < 20:
            continue
        dd = float(np.median(raw[a]["e_raw"][m] - raw[b]["e_raw"][i[m]]))
        w = float(np.sqrt(n))
        r = np.zeros(len(keys))
        r[idx[a]], r[idx[b]] = 1.0, -1.0
        rows.append(r * w)
        rhs.append(-dd * w)
    off = {k: 0.0 for k in keys}
    if rows:
        free = [i for i, k in enumerate(keys) if k != MAIN]
        sol = np.linalg.lstsq(np.array(rows)[:, free], np.array(rhs), rcond=None)[0]
        for j, k in enumerate([k for k in keys if k != MAIN]):
            off[k] = float(sol[j])
    for k in keys:
        raw[k]["e_raw"] = raw[k]["e_raw"] + off[k]
    if verbose:
        print("   датум: " + ", ".join(f'{raw[k]["label"]} {off[k]:+.2f} м' for k in keys))


def consensus_merge(raw):
    """Общая кривая на перекрытых участках.

    Высота точки записи — средневзвешенная по всем записям, прошедшим рядом
    (ядро по расстоянию, квадратичное), плюс сама запись с весом 1. Там, где
    других записей нет, остаётся своя высота; на перекрытии кривые совпадают.
    """
    keys = list(raw)
    pos = {k: np.column_stack([raw[k]["x"], raw[k]["y"]]) for k in keys}
    trees = {k: cKDTree(pos[k]) for k in keys}
    for k in keys:
        num = raw[k]["e_raw"].copy()
        den = np.ones_like(num)
        for j in keys:
            if j == k:
                continue
            d, i = trees[j].query(pos[k])
            near = (d < CONS_R) & (np.abs(raw[j]["e_raw"][i] - raw[k]["e_raw"]) < CONS_DE)
            wgt = np.where(near, np.clip(1.0 - (d / CONS_R) ** 2, 0.0, None) ** 2, 0.0)
            num += wgt * raw[j]["e_raw"][i]
            den += wgt
        raw[k]["e_raw"] = num / den


def grade(ss, e):
    g = np.gradient(e, ss) * 100.0
    win = min(GRAD_WIN, (len(g) // 2) * 2 - 1)
    return savgol_filter(g, win, 2) if win >= 5 else g


def detect(ss, e, g):
    flag = np.abs(g) > THR_PCT
    runs, i, n = [], 0, len(flag)
    while i < n:
        if flag[i]:
            j = i
            while j < n and flag[j]:
                j += 1
            runs.append([i, j - 1])
            i = j
        else:
            i += 1
    merged = []
    for r in runs:
        sign = np.sign(e[r[1]] - e[r[0]])
        if merged and np.sign(e[merged[-1][1]] - e[merged[-1][0]]) == sign and \
                ss[r[0]] - ss[merged[-1][1]] <= MERGE_GAP:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return [r for r in merged if ss[r[1]] - ss[r[0]] >= MIN_LEN
            and abs(e[r[1]] - e[r[0]]) >= MIN_PHD]


def max_climb(ss, e, g):
    """MC (FIS ICR): наибольший непрерывный подъём.

    Соседние подъёмы склеиваются, если разрыв между ними — ровный участок
    не длиннее FLAT_MAX или спуск не более DROP_MAX по высоте.
    MC — перепад высот (PHD) склейки.
    """
    best, a0, b0 = 0.0, None, None
    for a, b in detect(ss, e, g):
        if e[b] <= e[a]:
            continue
        if a0 is not None and ss[a] - ss[b0] <= FLAT_MAX and e[a] - e[b0] >= -DROP_MAX:
            b0 = b
        else:
            a0, b0 = a, b
        best = max(best, float(e[b0] - e[a0]))
    return best


def seg_stats(ss, e, g, a, b):
    phd = float(e[b] - e[a])
    length = float(ss[b] - ss[a])
    gg = g[a:b + 1]
    return dict(i0=int(a), i1=int(b), start_m=float(ss[a]), len_m=length, phd=phd,
                grad_mean=float(phd / length * 100.0),
                grad_max=float(np.max(gg) if phd > 0 else np.min(gg)),
                type="climb" if phd > 0 else "descent")


def trim_to(segs, ss, e, g, want_c, want_d):
    segs = [dict(s) for s in segs]
    for want, kind in ((want_c, "climb"), (want_d, "descent")):
        while sum(1 for s in segs if s["type"] == kind) > want:
            same = [i for i, s in enumerate(segs) if s["type"] == kind]
            pairs = [(ss[segs[j]["i0"]] - ss[segs[i]["i1"]], i, j)
                     for i, j in zip(same[:-1], same[1:])]
            pairs = [p for p in pairs if p[0] >= 0]
            if not pairs:
                del segs[min(same, key=lambda i: segs[i]["len_m"])]
                continue
            _, i, j = min(pairs, key=lambda p: p[0])
            segs[i] = seg_stats(ss, e, g, segs[i]["i0"], segs[j]["i1"])
            del segs[j]
    return segs


def own_slope(t, s, all_segs):
    """Склон для прохода по коридору, уже пронумерованному в обратную сторону."""
    for f in all_segs:
        if f.get("src") == t["key"] and f["type"] == s["type"] and f.get("extra") \
                and abs(f["start_m"] - s["start_m"]) < 30:
            return f
    new = dict(s)
    new.update(src=t["key"], extra=True, courses=[],
               sid=max(x["sid"] for x in all_segs) + 1)
    all_segs.append(new)
    return new


def cov(seg_pts, tree):
    return float(np.mean(tree.query(seg_pts)[0] < MATCH_DIST))


def pts_of(t, s):
    return np.column_stack([t["x"][s["i0"]:s["i1"] + 1], t["y"][s["i0"]:s["i1"] + 1]])


def unify_pairs(all_segs, raw):
    """Один и тот же склон, пройденный вверх и вниз, получает одинаковые
    длину, перепад и уклоны — иначе в таблицах расходятся характеристики."""
    climbs = [s for s in all_segs if s["type"] == "climb"]
    descs = [s for s in all_segs if s["type"] == "descent"]
    pts = {s["sid"]: pts_of(raw[s["src"]], s) for s in all_segs}
    trees = {k: cKDTree(v) for k, v in pts.items()}
    used = set()
    for c in climbs:
        cand = []
        for d in descs:
            if d["sid"] in used:
                continue
            if abs(c["len_m"] - d["len_m"]) > PAIR_LEN * max(c["len_m"], d["len_m"]):
                continue
            a = cov(pts[c["sid"]], trees[d["sid"]])
            b = cov(pts[d["sid"]], trees[c["sid"]])
            if a >= PAIR_COV and b >= PAIR_COV:
                cand.append((min(a, b), d))
        if not cand:
            continue
        d = max(cand, key=lambda t: t[0])[1]
        length = 0.5 * (c["len_m"] + d["len_m"])
        phd = 0.5 * (c["phd"] - d["phd"])
        gmax = max(abs(c["grad_max"]), abs(d["grad_max"]))
        for s, sign in ((c, 1.0), (d, -1.0)):
            s["len_m"] = length
            s["phd"] = sign * phd
            s["grad_mean"] = sign * phd / length * 100.0
            s["grad_max"] = sign * gmax
        used.add(d["sid"])
        print(f'   склон {c["num"]}↑ = {d["num"]}↓: {length:.0f} м, '
              f'PHD {phd:.1f} м, iср {phd / length * 100:.1f} %, imax {gmax:.1f} %')


def build_raw(verbose=True):
    """Все записи после обработки: дрейф, рельеф, единый датум и общая кривая."""
    raw = {}
    for d in DISTANCES:
        ss, x, y, e_raw = resample(read_gpx(ROOT / d["file"]))
        if d.get("trim_m"):
            ss, x, y, e_raw, cut = trim_track(ss, x, y, e_raw, d["trim_m"])
            if cut and verbose:
                print(f'   {d["label"]}: трек обрезан по {ss[-1]:.0f} м (один круг)')
        if d.get("lap_m"):
            ss, x, y, e_raw, cut = cut_lap(ss, x, y, e_raw, d["lap_m"], d.get("tail_m", 0.0))
            if cut and verbose:
                print(f'   {d["label"]}: оставлен один круг {ss[-1] - 0:.0f} м '
                      f'(было два, второй не нужен)')
        e_raw = condition(d["key"], ss, x, y, e_raw)
        raw[d["key"]] = dict(key=d["key"], ss=ss, x=x, y=y, e_raw=e_raw,
                             label=d["label"], color=d["color"], file=d["file"])
    # единый вертикальный датум и общая кривая на перекрытых участках
    align_offsets(raw, verbose)
    consensus_merge(raw)
    for t in raw.values():
        t["e"] = smooth(t["e_raw"])
        t["g"] = grade(t["ss"], t["e"])
        t["tree"] = cKDTree(np.column_stack([t["x"], t["y"]]))
    return raw


def main():
    raw = build_raw()

    # 1. основная сетка на дистанции 5
    m = raw[MAIN]
    base = [seg_stats(m["ss"], m["e"], m["g"], a, b) for a, b in detect(m["ss"], m["e"], m["g"])]
    base = trim_to(base, m["ss"], m["e"], m["g"], 6, 6)
    base.sort(key=lambda s: s["start_m"])
    for s in base:
        s.update(src=MAIN, extra=False)
        s["courses"] = []

    # 2. склоны вне дистанции 5 («бугор»)
    extras = []
    for d in DISTANCES:
        if d["key"] == MAIN:
            continue
        t = raw[d["key"]]
        for a, b in detect(t["ss"], t["e"], t["g"]):
            s = seg_stats(t["ss"], t["e"], t["g"], a, b)
            if cov(pts_of(t, s), m["tree"]) >= COVER_MIN:
                continue
            matched = None
            for ex in extras:
                if np.sign(ex["phd"]) == np.sign(s["phd"]) and \
                        cov(pts_of(t, s), cKDTree(pts_of(raw[ex["src"]], ex))) >= 0.5:
                    matched = ex
                    break
            if matched:
                if s["len_m"] > matched["len_m"]:
                    matched.update(i0=s["i0"], i1=s["i1"], start_m=s["start_m"],
                                   len_m=s["len_m"], phd=s["phd"], grad_mean=s["grad_mean"],
                                   grad_max=s["grad_max"], src=d["key"])
            else:
                s.update(src=d["key"], extra=True, courses=[])
                extras.append(s)
    extras.sort(key=lambda s: (s["type"] != "climb", s["start_m"]))
    all_segs = base + extras

    # 3. предварительная нумерация (окончательная — на шаге 5)
    for sid, s in enumerate(all_segs, 1):
        s["sid"] = sid

    # 4. привязка проходов к дистанциям (склон + направление на этой дистанции);
    #    проход по коридору, пронумерованному в обратную сторону, получает свой склон
    for d in DISTANCES:
        t = raw[d["key"]]
        passes, found = [], {}
        for a, b in detect(t["ss"], t["e"], t["g"]):
            s = seg_stats(t["ss"], t["e"], t["g"], a, b)
            pts = pts_of(t, s)
            best, bf = None, 0.0
            for f in all_segs:
                c = cov(pts, cKDTree(pts_of(raw[f["src"]], f)))
                if c > bf:
                    best, bf = f, c
            if best is None or bf < COVER_MIN:
                continue
            dirn = "up" if s["phd"] > 0 else "down"
            if best["type"] != ("climb" if dirn == "up" else "descent"):
                best = own_slope(t, s, all_segs)
            p = dict(seg=best, dir=dirn, i0=s["i0"], i1=s["i1"], len_m=s["len_m"],
                     phd=s["phd"], grad_mean=s["grad_mean"], grad_max=s["grad_max"])
            passes.append(p)
            key = (best["sid"], dirn)
            if key not in found or s["len_m"] > found[key]["len_m"]:
                found[key] = p
        t["passes_all"] = sorted(passes, key=lambda p: p["i0"])
        t["found"] = found

    # 5. нумерация склонов (после того как добавились склоны шага 4)
    for sid, s in enumerate(all_segs, 1):
        s["sid"] = sid
    for typ in ("climb", "descent"):
        for num, s in enumerate([x for x in all_segs if x["type"] == typ], 1):
            s["num"] = num

    # 5a. характеристики одинаковых склонов (подъём ↔ спуск)
    unify_pairs(all_segs, raw)

    # 6. состав по дистанциям
    for d in DISTANCES:
        t = raw[d["key"]]
        if d["key"] == MAIN:
            t["segs"] = [dict(num=s["num"], type=s["type"],
                              dir="up" if s["phd"] > 0 else "down", i0=s["i0"], i1=s["i1"],
                              len_m=s["len_m"], phd=s["phd"], grad_mean=s["grad_mean"],
                              grad_max=s["grad_max"]) for s in base]
            for s in base:
                s["courses"].append((t["label"], "up" if s["phd"] > 0 else "down"))
        else:
            # характеристики берём у самого склона, а не у его прохода,
            # иначе одна и та же гора в разных дистанциях даёт разные числа
            t["segs"] = [dict(num=p["seg"]["num"], type=p["seg"]["type"], dir=p["dir"],
                              i0=p["i0"], i1=p["i1"], len_m=p["seg"]["len_m"],
                              phd=p["seg"]["phd"], grad_mean=p["seg"]["grad_mean"],
                              grad_max=p["seg"]["grad_max"])
                         for p in sorted(t["found"].values(), key=lambda p: p["i0"])]
            for p in t["found"].values():
                p["seg"]["courses"].append((t["label"], p["dir"]))
        t["passes"] = [dict(num=p["seg"]["num"], type=p["seg"]["type"], dir=p["dir"],
                            i0=p["i0"], i1=p["i1"], len_m=p["len_m"], phd=p["phd"])
                       for p in t["passes_all"]]

    # 5. индекс склона по точкам трека
    for d in DISTANCES:
        t = raw[d["key"]]
        ids = np.zeros(len(t["ss"]), dtype=int)
        best = np.full(len(t["ss"]), np.inf)
        for s in t["segs"]:
            dd = cKDTree(pts_of(t, s)).query(np.column_stack([t["x"], t["y"]]))[0]
            take = (dd < MATCH_DIST) & (dd < best)
            ids[take] = s["sid"] if "sid" in s else s["num"]
            best[take] = dd[take]
        t["ids"] = ids

    # 6. вывод
    payload = dict(segments=[], tracks={})
    for typ in ("climb", "descent"):
        for f in [x for x in all_segs if x["type"] == typ]:
            payload["segments"].append(dict(
                num=f["num"], type=typ, len_m=round(f["len_m"], 1), phd=round(f["phd"], 1),
                grad_mean=round(f["grad_mean"], 1), grad_max=round(f["grad_max"], 1),
                start_m=round(f["start_m"], 1),
                courses=[dict(label=l, dir=d) for l, d in f["courses"]],
            ))
    for d in DISTANCES:
        t = raw[d["key"]]
        climbs = [s for s in t["segs"] if s["dir"] == "up"]
        # TC — сумма всех положительных приращений профиля (включая мелкие
        # подъёмы между основными), поэтому может быть больше суммы склонов карты
        tc = total_climb(t["e_raw"])
        nom = 1000.0 * float(d["len_km"])
        gap0 = float(np.hypot(t["x"][-1] - t["x"][0], t["y"][-1] - t["y"][0]))
        payload["tracks"][d["key"]] = dict(
            label=t["label"], color=t["color"], file=t["file"],
            length_m=round(float(t["ss"][-1]), 1),
            length_nom=nom, start_finish_m=round(gap0, 1),
            hd=round(float(t["e"].max() - t["e"].min()), 1),
            ele_min=round(float(t["e"].min()), 1), ele_max=round(float(t["e"].max()), 1),
            tc=round(tc, 1),
            mc=round(max([s["phd"] for s in climbs], default=0.0), 1),
            # imax — максимальный уклон по склонам трассы (а не по отдельной
            # записи GPX): берём наибольший |imax| из таблицы склонов, чтобы
            # одна и та же гора давала одно число на всех дистанциях
            imax=round(max((abs(s["grad_max"]) for s in t["segs"]), default=0.0), 1),
            segments=[dict(num=s["num"], type=s["type"], dir=s["dir"], i0=s["i0"], i1=s["i1"],
                           len_m=round(s["len_m"], 1), phd=round(s["phd"], 1),
                           grad_mean=round(s["grad_mean"], 1), grad_max=round(s["grad_max"], 1))
                      for s in t["segs"]],
            passes=[dict(num=s["num"], type=s["type"], dir=s["dir"], i0=s["i0"], i1=s["i1"],
                         len_m=round(s["len_m"], 1), phd=round(s["phd"], 1))
                    for s in t.get("passes", [])],
            pts=[[round(float(t["x"][i]), 1), round(float(t["y"][i]), 1),
                  round(float(t["e"][i]), 1), int(t["ids"][i])] for i in range(len(t["ss"]))],
            profile=dict(s=[round(float(v), 1) for v in t["ss"]],
                         ele=[round(float(v), 1) for v in t["e"]]),
        )
        nc = len(climbs)
        nd = len(t["segs"]) - nc
        names = [f'{s["num"]}{"↑" if s["dir"] == "up" else "↓"}' for s in t["segs"]]
        print(f'{t["label"]:>3}: {t["ss"][-1] / 1000:.2f} км (номинал {nom / 1000:.1f} км)  {nc}↑/{nd}↓  '
              f'участки {names}  набор {tc:5.1f} м  старт↔финиш {gap0:.0f} м')

    print("\nсклоны:")
    for s in payload["segments"]:
        cs = ", ".join(f'{c["label"]}{"↑" if c["dir"] == "up" else "↓"}' for c in s["courses"])
        print(f'  {"↑" if s["type"] == "climb" else "↓"}{s["num"]:>2} {s["len_m"]:>5.0f} м  '
              f'PHD {s["phd"]:>+6.1f}  iср {s["grad_mean"]:>+5.1f} %  {cs}')

    (CACHE / "tracks.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print("\nсохранено", CACHE / "tracks.json")


if __name__ == "__main__":
    main()
