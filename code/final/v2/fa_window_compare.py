"""(사후 비교, 12/2, fa_window_compare.py, 저장소 live_tests·labels만 읽음) 평상시 오경보를 '보인 뒤 10초'(지금 규칙) 대 '보인 뒤 20초'로 셀 때. 모든 평상시 녹화·모든 판에 같은 규칙.
사람 구간 = free_video.npz 화면 전체 움직임(whole > label_tool.PEOPLE_FRACTION, 0.3초 넘게). 걷는 사람 = 첫 노출 1초 전~2초 뒤에 시작한 구간.
A(10초): 걷는 사람 [fe-6(P5는 -25), fe+10), 다른 사람 [시작-3, 끝+0.5)  /  B(20초): 걷는 사람 [fe-6(-25), 구간끝+20), 다른 사람 [시작-3, 끝+20)."""
import csv, sys
from pathlib import Path
import numpy as np
V2 = Path(__file__).resolve().parent; REPO = V2.parents[1]
sys.path.insert(0, str(REPO / "recorder")); sys.path.insert(0, str(V2)); sys.dont_write_bytecode = True
import joblib, free_eval as FE, m1
from m2 import M2Model
from features import alarm_indices
from label_tool import PEOPLE_FRACTION
import features_int as FI
from unseen_eval import load_one, comb
from live_int import score as rf_score
LT = LV = REPO / "live_tests"
_LOG = open(V2 / "out" / "fa_window_compare_log.txt", "w", encoding="utf-8")
_print = print


def print(*a, **k):
    _print(*a, **k); _LOG.write(" ".join(str(x) for x in a) + chr(10)); _LOG.flush()

DS = [  # (이름, 폴더 경로, 첫 노출 출처, 뺄 자동 후보 번호, 서 있다 나옴)
    ("hallB 11/21", LT / "20261121_001508_hallB_live_P2", "free", [], False),
    ("hallC 1", LT / "20261127_213959_hallA_live_P3", "free", None, False),
    ("hallC 2", LT / "20261127_215811_hallA_live_P3", "free", None, False),
    ("P2S P1 평소", LT / "20261129_213645_hallB_live_P2S", "label", [], False),
    ("P2S P5 서있다", LT / "20261129_215918_hallB_live_P2S", "label", [], True),
    ("P2S P8 빈장면", LT / "20261129_221307_hallB_live_P2S", "label", [], False),
    ("거리 3 m", LT / "20261129_235143_hallB_3m_live_D3", "free", [], False),
    ("거리 5 m", LT / "20261130_001024_hallB_5m_live_D5", "free", [], False),
    ("hallD 1", LV / "20261202_161040_hallD_live_P4", "label", [], False),
    ("hallD 2", LV / "20261202_162041_hallD_live_P4", "label", [], False),
]
m2m = M2Model.load(); T = FE.TEST_TARGET
METH = {"v1 M0": ("v1", lambda f: np.asarray(f["z_mean"], float), FE.M0_K),
        "v1 M2": ("v1", lambda f: m2m.score_x(m1.inputs(f)), float(m2m.d["thresholds"][T]))}
for tag, label, fv, h in (("v1", "v1.1", "v1", False), ("v2nb8", "v2", "v2", True), ("v2nb8_rbf", "v2 rbf", "v2", True), ("v3", "v3", "v2", True)):
    mdl = joblib.load(V2 / "out" / tag / "model_all.joblib"); rf = mdl["rf"]
    if "n_jobs" in rf.get_params(): rf.set_params(n_jobs=1)
    sc = (lambda rf: (lambda X: np.where(np.isnan(X).any(1), np.nan, rf.decision_function(np.nan_to_num(X)))))(rf) if "rbf" in tag \
        else (lambda rf: (lambda X: rf_score(rf, X)))(rf)
    METH[label] = (fv, (lambda sc, p: lambda f: comb(sc(m1.inputs(f)), f["z_mean"], f["hold"], *p))(sc, mdl["pair_m2h"]), 0.5) if h \
        else (fv, (lambda sc: lambda f: sc(m1.inputs(f)))(sc), float(mdl["thr_m2"]))

def segments(rel, w):
    on = w > PEOPLE_FRACTION; out = []; i = 0
    while i < len(on):
        if on[i]:
            j = i
            while j < len(on) and on[j]: j += 1
            e = rel[min(j, len(rel) - 1)]
            if e - rel[i] > 0.3: out.append([rel[i], e])
            i = j
        else: i += 1
    merged = []                         # 0.5초 안으로 끊긴 구간은 잇는다
    for s, e in out:
        if merged and s - merged[-1][1] < 0.5: merged[-1][1] = e
        else: merged.append([s, e])
    return merged

res = {m: {"A": 0, "B": 0} for m in METH}; rows = []; minA = minB = 0.0
for name, d, src, drop, stand in DS:
    _, tk = load_one(d); t = tk["t"]; rel = t - t[0]
    at = {r["frame"]: float(r["t_perf"]) for r in csv.DictReader(open(d / "frames.csv", encoding="utf-8-sig"))}
    if src == "free":
        fes = [at[r["frame"]] - t[0] for r in csv.DictReader(open(d / "free_arrivals.csv", encoding="utf-8-sig")) if not drop or int(r["no"]) not in drop]
    else:
        lab = REPO / "labels" / d.name / "labels_영재.csv"
        fes = [float(r["first_exposure_t"]) - t[0] for r in csv.DictReader(open(lab, encoding="utf-8-sig"))] if lab.exists() else []
    w = np.load(d / "free_video.npz")["whole_1"]
    segs = segments(rel, w)
    walker = [s for s in segs if any(fe - 1 <= s[0] < fe + 2 for fe in fes)]
    other = [s for s in segs if s not in walker]
    pre = 25.0 if stand else 6.0
    a0, a1 = 30.0, rel[-1] - 30.0
    def wins(rule):
        W = []
        for fe in fes:
            ends = [s[1] for s in walker if fe - 1 <= s[0] < fe + 2]
            W.append((fe - pre, fe + 10.0) if rule == "A" else (fe - pre, max([fe + 10.0] + [e + 20.0 for e in ends])))
        for s, e in other:
            W.append((s - 3.0, e + 0.5) if rule == "A" else (s - 3.0, e + 20.0))
        return W
    WA, WB = wins("A"), wins("B")
    def counted(x, W):
        k = (x >= a0) & (x < a1)
        for s, e in W: k &= ~((x >= s) & (x < e))
        return k
    dt = np.diff(rel, append=rel[-1])
    mA, mB = dt[counted(rel, WA)].sum() / 60, dt[counted(rel, WB)].sum() / 60
    minA += mA; minB += mB
    f = {"v1": FI.run(t, tk["lref"], tk["lc"], tk["px"], tk["glob"])[0],
         "v2": FI.run(t, tk["lref"], tk["lc"], tk["px"], tk["glob"], hold=True, revert=True)[0]}
    line = {}
    for m, (fv, fn, k) in METH.items():
        ta = rel[alarm_indices(t, fn(f[fv]), k)]
        a, b = int(counted(ta, WA).sum()), int(counted(ta, WB).sum())
        res[m]["A"] += a; res[m]["B"] += b; line[m] = (a, b)
    rows.append((name, len(fes), len(other), mA, mB, line))
    print(f"{name:<12} 첫노출 {len(fes):>2} 다른사람 {len(other)} 센시간 {mA:4.1f}/{mB:4.1f}분 | " + "  ".join(f"{m} {a}->{b}" for m, (a, b) in line.items()), flush=True)
print(f"\n합계 센 시간: 10초 규칙 {minA:.1f}분, 20초 규칙 {minB:.1f}분")
for m, v in res.items():
    print(f"  {m:<7} 10초 {v['A']:>3} ({60*v['A']/minA:5.1f}/h)  ->  20초 {v['B']:>3} ({60*v['B']/minB:5.1f}/h)")
