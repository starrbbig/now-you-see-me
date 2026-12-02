r"""1) '지금 입력 그대로 더 학습'의 한계: 랜덤포레스트 설정(나무 수·잎 크기·깊이)과 학습 세션 수(1~6, 학습 곡선).
합성 없음, 입력 12개. 기준은 '맞춤'(7겹 시험 점수를 합쳐 평상시 12/h가 되는 가장 낮은 기준 = 모든 설정을 같은 오경보 수준에서 비교).
사용: python lc_hp.py hp | lc
"""
import sys
sys.dont_write_bytecode = True
import time
import numpy as np
from common_f4 import NAMES, INPUTS_A, OUT, save
import evalf4 as V

T0 = time.perf_counter()
D = V.Data(need_aug=False)
ALL = [i for n in NAMES for i in D.idx[n]]
mode = sys.argv[1]
res = {}
if mode == "hp":
    CONF = {"나무200 잎20(지금)": {}, "나무50": dict(trees=50), "나무500": dict(trees=500), "잎5": dict(leaf=5),
            "잎100": dict(leaf=100), "깊이6": dict(depth=6), "깊이12": dict(depth=12)}
    for name, params in CONF.items():
        t0 = time.perf_counter()
        ts, js, s2, fs = V.outer_scores(D, INPUTS_A, (), params)
        k = V.pick_thr(D, ALL, ts)
        o, _ = V.evaluate_all(D, name, ts, js, s2, {n: k for n in NAMES}, f"맞춤 {k}")
        res[name] = dict(o=o, k=k, fit_s=fs)
        print(f"   ({name}: 학습 {fs:.0f}s, 전체 {time.perf_counter() - t0:.0f}s)", flush=True)
else:
    rng = np.random.default_rng(7)
    REP = 2
    for size in (1, 2, 3, 4, 5, 6):
        for rep in range(REP if size < 6 else 1):
            t0 = time.perf_counter()
            sets = {n: set(rng.choice([m for m in NAMES if m != n], size=size, replace=False).tolist()) for n in NAMES}
            ts, js, s2, fs = V.outer_scores(D, INPUTS_A, (), {}, train_sets=sets)
            k = V.pick_thr(D, ALL, ts)
            o, _ = V.evaluate_all(D, f"학습 {size}세션 #{rep}", ts, js, s2, {n: k for n in NAMES}, f"맞춤 {k}")
            res[(size, rep)] = dict(o=o, k=k, fit_s=fs)
            print(f"   (학습 {fs:.0f}s, 전체 {time.perf_counter() - t0:.0f}s)", flush=True)
save(res, OUT / f"res_{mode}.pkl")
print(f"끝 {time.perf_counter() - T0:.0f}s")
