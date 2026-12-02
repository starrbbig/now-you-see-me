"""Exp3: M0 기준 z 18.5가 실제로 몇 % 어두워짐인가(조용한 구간 sigma_mean 중앙값 x 18.5). 읽기 전용."""
import sys, json
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, r"<local path>")
from check_pilot import read_frames  # noqa
from features import from_frames, run  # noqa

for name, take in [("20261028_1531_hallA_B", "2"), ("20261029_1300_hallA_BL", "2"), ("20261029_1655_hallA_S2", "2")]:
    s = Path(r"C:\shadow_data") / name
    meta = json.loads((s / "session.json").read_text(encoding="utf-8"))
    tk = next(x for x in meta["takes"] if str(x["take"]) == take)
    px = meta["regions"]["cell_pixels"]
    t, lref, lcells = from_frames(read_frames(s / tk["frames_csv"]), len(px))
    n = min(len(t), 30 * 120)          # 앞 2분만
    f, _ = run(t[:n], lref[:n], lcells[:n], px)
    sg = f["sigma_mean"][~np.isnan(f["sigma_mean"])]
    print(f"{name}: sigma_mean 중앙값 {100 * np.median(sg):.4f}% -> M0 기준 18.5σ = {18.5 * 100 * np.median(sg):.3f}% 어두워짐")
