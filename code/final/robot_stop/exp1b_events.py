"""Exp1b: 실제로 카메라가 밀린 순간(camera_shift.csv) 격자비율이 얼마나 변했나. frames.csv(원본 프레임 기준) 사용. 읽기 전용."""
import csv, json, sys
from pathlib import Path
import numpy as np

LUMA = np.array([0.114, 0.587, 0.299])
ROOT = Path(r"C:\shadow_data")


def load(session, take):
    meta = json.loads((session / "session.json").read_text(encoding="utf-8"))
    tk = next(x for x in meta["takes"] if str(x["take"]) == take)
    px = np.asarray(meta["regions"]["cell_pixels"], float)
    with open(session / tk["frames_csv"], newline="", encoding="utf-8-sig") as f:
        r = csv.reader(f); h = next(r); rows = [x for x in r if x]
    col = {k: i for i, k in enumerate(h)}
    t = np.array([float(x[col["t_perf"]]) for x in rows])
    ref = np.array([[float(x[col[f"lref_{c}"]]) for c in "bgr"] for x in rows]) @ LUMA
    cells = np.stack([np.array([[float(x[col[f"lc{k:02d}_{c}"]]) for c in "bgr"] for x in rows]) @ LUMA for k in range(len(px))], 1)
    grid = cells @ (px / px.sum())
    return t - t[0], grid / ref, cells / ref[:, None]


def win(t, r, a, b):
    m = (t >= a) & (t < b)
    return r[m].mean(0)


for name, take, pairs in [("20261029_1300_hallA_BL", "2", [((245, 250), (269.0, 269.3), "11.5px 밀림 순간"), ((245, 250), (269.9, 270.2), "11px"), ((245, 250), (280, 281), "1.4px(되돌아옴)"), ((245, 250), (320, 321), "0.26px")]),
                          ("20261029_1025_hallA_B", "2", [((0.5, 4.0), (8, 10), "4.7px 밀림 전후"), ((8, 10), (88, 90), "그 뒤 80초 흐름(약 1.2px)")])]:
    t, g, c = load(ROOT / name, take)
    print(f"\n== {name} take {take}")
    for (a0, a1), (b0, b1), lab in pairs:
        g0, g1 = win(t, g, a0, a1), win(t, g, b0, b1)
        c0, c1 = win(t, c, a0, a1), win(t, c, b0, b1)
        print(f"  {lab}: {a0}-{a1}s -> {b0}-{b1}s  격자 {100 * (g1 / g0 - 1):+.3f}%  칸 최대 |변화| {100 * np.max(np.abs(c1 / c0 - 1)):.2f}%")
    # 조용한 1초 창 프레임 노이즈
    m = (t > 1) & (t < 4)
    print(f"  프레임 노이즈(앞 3초, 격자 상대 표준편차) {100 * g[m].std() / g[m].mean():.4f}%")
