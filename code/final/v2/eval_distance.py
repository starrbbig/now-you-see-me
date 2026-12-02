"""거리 비교(11/29 밤~11/30 hallB, 시험 전용): 카메라 3 m·5 m 녹화 1개씩과 4 m 평소 접근 녹화 2개(11/21 P2, 11/29 P1)를 같은 세는 규칙으로 평가한다.

- 세는 규칙은 unseen_p2s.py와 같다: 녹화 [30초, 끝−30초), 첫 노출 전 3초 안 경보 = 탐지(6초 안도 같이),
  오경보 = 첫 노출 6초 전 ~ 10초 뒤를 뺀 경보. 4 m P1의 0:55~1:02는 뺀다(계획에 없던 사람, notes.txt).
- 첫 노출: 3 m·11/21은 free_arrivals.csv(자동 후보, 사진으로 확인)의 프레임 시각, P1은 labels/<폴더>/labels_영재.csv.
- 모델·기준은 잠근 그대로: v1(11/1 고정 M0·M2), v1.1, v2(주), v3.
- 물리량: 모델이 쓰는 최근 노이즈 sigma_mean과 z_mean(첫 노출 0.5초 전), 그림자 깊이(첫 노출 0.6~0.4초 전 격자 평균 / 5~3초 전, 격자÷기준영역).
출력: out/eval_distance_log.txt (이 스크립트를 실행하며 저장)
"""
import csv
import sys
from pathlib import Path

import numpy as np

V2 = Path(__file__).resolve().parent
REPO = V2.parents[1]
sys.path.insert(0, str(REPO / "recorder"))
sys.path.insert(0, str(V2))
sys.dont_write_bytecode = True
import joblib  # noqa: E402
import free_eval as FE  # noqa: E402
import m1  # noqa: E402
from m2 import M2Model  # noqa: E402
from features import alarm_indices  # noqa: E402
import features_int as FI  # noqa: E402
from unseen_eval import load_one, comb  # noqa: E402
from live_int import score as rf_score  # noqa: E402

W = np.array([0.114, 0.587, 0.299])
REC = {  # 이름: (폴더, 첫 노출 출처, 뺄 구간)
    "3 m (11/29)": ("20261129_235143_hallB_3m_live_D3", "free", []),
    "5 m (11/30)": ("20261130_001024_hallB_5m_live_D5", "free", []),
    "4 m (11/29 P1)": ("20261129_213645_hallB_live_P2S", "label", [(55.0, 62.0)]),
    "4 m (11/21)": ("20261121_001508_hallB_live_P2", "free", []),
}
LOG = open(V2 / "out" / "eval_distance_log.txt", "w", encoding="utf-8")


def say(s):
    print(s, flush=True)
    LOG.write(s + "\n")


m2m = M2Model.load()
T = FE.TEST_TARGET
METH = {"v1 M0": ("v1", lambda f: np.asarray(f["z_mean"], float), FE.M0_K),
        "v1 M2": ("v1", lambda f: m2m.score_x(m1.inputs(f)), float(m2m.d["thresholds"][T]))}
for tag, label, fv, h in (("v1", "v1.1", "v1", False), ("v2nb8", "v2", "v2", True), ("v3", "v3", "v2", True)):
    mdl = joblib.load(V2 / "out" / tag / "model_all.joblib")
    rf = mdl["rf"]
    if "n_jobs" in rf.get_params():
        rf.set_params(n_jobs=1)
    sc = (lambda rf: (lambda X: rf_score(rf, X)))(rf)
    if h:
        METH[label] = (fv, (lambda sc, p: lambda f: comb(sc(m1.inputs(f)), f["z_mean"], f["hold"], *p))(sc, mdl["pair_m2h"]), 0.5)
    else:
        METH[label] = (fv, (lambda sc: lambda f: sc(m1.inputs(f)))(sc), float(mdl["thr_m2"]))

for nm, (folder, src, excl) in REC.items():
    d = REPO / "live_tests" / folder
    _, tk = load_one(d)
    t = tk["t"]
    rel = t - t[0]
    at = {r["frame"]: float(r["t_perf"]) for r in csv.DictReader(open(d / "frames.csv", encoding="utf-8-sig"))}
    if src == "free":
        fes = [at[r["frame"]] - t[0] for r in csv.DictReader(open(d / "free_arrivals.csv", encoding="utf-8-sig"))]
    else:
        fes = [float(r["first_exposure_t"]) - t[0] for r in csv.DictReader(open(REPO / "labels" / folder / "labels_영재.csv", encoding="utf-8-sig"))]
    f = {"v1": FI.run(t, tk["lref"], tk["lc"], tk["px"], tk["glob"])[0],
         "v2": FI.run(t, tk["lref"], tk["lc"], tk["px"], tk["glob"], hold=True, revert=True)[0]}
    rat = (tk["lc"] @ W).mean(1) / (tk["lref"] @ W)
    depth = [100 * (1 - rat[(rel >= fe - 0.6) & (rel < fe - 0.4)].mean() / rat[(rel >= fe - 5) & (rel < fe - 3)].mean()) for fe in fes]
    at05 = [np.searchsorted(rel, fe - 0.5) for fe in fes]
    say(f"\n== {nm}: {folder}, 첫 노출 {len(fes)}번, 칸당 픽셀 {min(tk['px'])}~{max(tk['px'])}")
    say(f"  sigma_mean(v2, 첫 노출 0.5초 전) 중앙값 {np.median([f['v2']['sigma_mean'][i] for i in at05]):.5f} | "
        f"z_mean(v2) 중앙값 {np.median([f['v2']['z_mean'][i] for i in at05]):.1f} | 그림자 깊이 중앙값 {np.median(depth):.2f}% (범위 {min(depth):.2f}~{max(depth):.2f})")
    a0, a1 = 30.0, rel[-1] - 30.0
    for name, (fv, fn, k) in METH.items():
        ta = rel[alarm_indices(t, fn(f[fv]), k)]
        keep = (ta >= a0) & (ta < a1)
        for x, y in excl:
            keep &= ~((ta >= x) & (ta < y))
        det, leads, det6 = 0, [], 0
        for fe in fes:
            w = ta[(ta >= fe - FE.WINDOW) & (ta < fe)]
            if len(w):
                det += 1
                leads.append(fe - w.min())
            det6 += int(np.any((ta >= fe - FE.APPROACH) & (ta < fe)))
            keep &= ~((ta >= fe - FE.APPROACH) & (ta < fe + FE.VISIBLE))
        lead = f"{np.median(leads):.2f}초" if leads else "-"
        say(f"  {name:<6} 3초 안 {det}/{len(fes)} (6초 안 {det6})  리드 중앙값 {lead}  평상시 오경보 {int(keep.sum())}")
