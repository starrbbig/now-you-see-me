"""(12/2) hallD 오경보 촬영 N1 지나가기·N2 멀어지기를 순서표(final/notes/오경보촬영_순서표_1202.md, 촬영 전 커밋 c689b43)의
세는 규칙으로 센다. 시험 전용, 저장소 live_tests·labels만 읽는다.
    python eval_neg.py            v1 M0·M2, v1.1, v2, v2 rbf, v3            -> out/eval_neg_log.txt
    python eval_neg.py --v2dir    v2dir(방향 특징, run_v2dir.py가 만든 out/v2dir/model_all.joblib) -> out/eval_neg_v2dir_log.txt
                                  (입력 수가 달라 따로 돌린다)
사람 구간 = free_video.npz 화면 전체 움직임(whole > label_tool.PEOPLE_FRACTION, 0.3초 넘게, 0.5초 안으로 끊긴 구간 이음).
촬영 메모(notes.txt)와 대조해 걷는 사람·행인을 정했다. N2에서 걷는 사람은 한 번도 화면에 보이지 않았다.
"""
import csv, sys
from pathlib import Path
import numpy as np
V2 = Path(__file__).resolve().parent; REPO = V2.parents[1]
sys.path.insert(0, str(REPO / "recorder")); sys.path.insert(0, str(V2)); sys.dont_write_bytecode = True
V2DIR = "--v2dir" in sys.argv
if V2DIR:
    import importlib.util
    spec = importlib.util.spec_from_file_location("run_v2dir", V2 / "run_v2dir.py")
    rv = importlib.util.module_from_spec(spec); spec.loader.exec_module(rv)   # features_int·m1.INPUTS를 v2dir로 바꿈(이 프로세스만)
import joblib, free_eval as FE, m1
from m2 import M2Model
from features import alarm_indices
import features_int as FI
from unseen_eval import load_one, comb
from live_int import score as rf_score
LV = REPO / "live_tests"
_LOG = open(V2 / "out" / (("eval_neg_v2dirS_log.txt" if "--S" in sys.argv else "eval_neg_v2dir_log.txt") if V2DIR else "eval_neg_log.txt"), "w", encoding="utf-8")
_print = print


def print(*a, **k):
    _print(*a, **k); _LOG.write(" ".join(str(x) for x in a) + chr(10)); _LOG.flush()


METH = {}
if V2DIR:
    mdl = joblib.load(V2 / "out" / ("v2dirS" if "--S" in sys.argv else "v2dir") / "model_all.joblib"); rf = mdl["rf"]; rf.set_params(n_jobs=1)
    assert list(mdl["inputs"]) == list(m1.INPUTS), (mdl["inputs"], m1.INPUTS)
    METH["v2dirS" if "--S" in sys.argv else "v2dir"] = ("v2", (lambda rf, p: lambda f: comb(rf_score(rf, m1.inputs(f)), f["z_mean"], f["hold"], *p))(rf, mdl["pair_m2h"]), 0.5)
    print("v2dir 기준(M2H 쌍):", mdl["pair_m2h"], "입력", len(m1.INPUTS))
else:
    m2m = M2Model.load(); T = FE.TEST_TARGET
    METH["v1 M0"] = ("v1", lambda f: np.asarray(f["z_mean"], float), FE.M0_K)
    METH["v1 M2"] = ("v1", lambda f: m2m.score_x(m1.inputs(f)), float(m2m.d["thresholds"][T]))
    for tag, label, fv, h in (("v1", "v1.1", "v1", False), ("v2nb8", "v2", "v2", True), ("v2nb8_rbf", "v2 rbf", "v2", True), ("v3", "v3", "v2", True)):
        mdl = joblib.load(V2 / "out" / tag / "model_all.joblib"); rf = mdl["rf"]
        if "n_jobs" in rf.get_params(): rf.set_params(n_jobs=1)
        sc = (lambda rf: (lambda X: np.where(np.isnan(X).any(1), np.nan, rf.decision_function(np.nan_to_num(X)))))(rf) if "rbf" in tag \
            else (lambda rf: (lambda X: rf_score(rf, X)))(rf)
        METH[label] = (fv, (lambda sc, p: lambda f: comb(sc(m1.inputs(f)), f["z_mean"], f["hold"], *p))(sc, mdl["pair_m2h"]), 0.5) if h \
            else (fv, (lambda sc: lambda f: sc(m1.inputs(f)))(sc), float(mdl["thr_m2"]))


def alarms(d):
    _, tk = load_one(d); t = tk["t"]; rel = t - t[0]
    need = {fv for fv, _, _ in METH.values()}
    f = {}
    if "v1" in need: f["v1"] = FI.run(t, tk["lref"], tk["lc"], tk["px"], tk["glob"])[0]
    if "v2" in need: f["v2"] = FI.run(t, tk["lref"], tk["lc"], tk["px"], tk["glob"], hold=True, revert=True)[0]
    out = {m: rel[alarm_indices(t, fn(f[fv]), k)] for m, (fv, fn, k) in METH.items()}
    return out, rel, t[0]


def inside(x, W):
    return np.array([any(s <= v < e for s, e in W) for v in x], bool) if len(x) else np.zeros(0, bool)


# ---------------- N1 지나가기 ----------------
d1 = LV / "20261202_170644_hallD_live_N1"
A1, rel1, t01 = alarms(d1)
fes = [float(r["first_exposure_t"]) - t01 for r in csv.DictReader(open(REPO / "labels" / d1.name / "labels_영재.csv", encoding="utf-8-sig"))]   # ①③⑤
WALK_OUT = [(44.8, 47.9), (166.2, 169.9), (299.3, 303.2)]       # ①③⑤ 나와서 왼쪽으로 나감
WALK_IN = [(107.9, 111.3), (235.1, 238.4)]                       # ②④ 왼쪽에서 들어와 숨은 복도로
PASS1 = [(83.0, 86.7), (212.6, 215.6), (278.4, 282.4), (357.8, 362.4)]   # 행인 1:25, 3:30, 4:40, 5:55
end1 = rel1[-1]; a0, a1 = 30.0, end1 - 30.0
EXCL1 = [(fe - 6.0, fe) for fe in fes] + [(s, e + 0.5) for s, e in WALK_OUT + WALK_IN] + [(s - 3.0, e + 0.5) for s, e in PASS1]
WALKERS = sorted([(e, "나감") for s, e in WALK_OUT] + [(e, "들어감") for s, e in WALK_IN])


def bucket(x):
    prev = [(e, k) for e, k in WALKERS if e <= x]
    if not prev: return "걷는 사람 전(빈 화면)"
    e, k = prev[-1]
    return f"{k} 뒤 {'0.5~20초' if x - e < 20.0 else '20초 넘게'}"


grid = np.arange(a0, a1, 0.1)
okg = ~inside(grid, EXCL1)
tb = {}
for x in grid[okg]:
    tb[bucket(x)] = tb.get(bucket(x), 0) + 0.1
print(f"\n== N1 지나가기 ({d1.name}): 첫 노출 ①③⑤ {[round(v, 2) for v in fes]}, 센 시간 {sum(tb.values())/60:.1f}분 "
      + "(" + ", ".join(f"{k} {v/60:.1f}분" for k, v in sorted(tb.items())) + ")")
BK = ["나감 뒤 0.5~20초", "나감 뒤 20초 넘게", "들어감 뒤 0.5~20초", "들어감 뒤 20초 넘게", "걷는 사람 전(빈 화면)"]
print("  판       | 접근 탐지(3초) | 오경보 합 | " + " | ".join(BK))
for m, ta in A1.items():
    det = sum(1 for fe in fes if np.any((ta >= fe - 3) & (ta < fe)))
    keep = ta[(ta >= a0) & (ta < a1) & ~inside(ta, EXCL1)]
    c = {b: 0 for b in BK}
    for x in keep: c[bucket(x)] += 1
    print(f"  {m:<8} | {det}/{len(fes)} | {len(keep)} | " + " | ".join(str(c[b]) for b in BK) + "   시각 " + ", ".join(f"{x:.0f}" for x in keep))

# ---------------- N2 멀어지기 ----------------
d2 = LV / "20261202_171949_hallD_live_N2"
A2, rel2, _ = alarms(d2)
DEP = [40.0, 80.0, 120.0, 160.0, 200.0, 253.0]                   # 6번째는 실제 4:13(4:00 행인)
PASS2 = [(112.7, 116.7), (239.1, 242.8), (316.6, 319.6)]          # 행인 1:55, 4:00, 5:18
end2 = rel2[-1]; b0, b1 = 30.0, end2 - 30.0
PX = [(s - 3.0, e + 0.5) for s, e in PASS2]
STAND = [(d, d + 15.0) for d in DEP]
RECEDE = [(d + 15.0, (DEP[i + 1] if i + 1 < len(DEP) else b1)) for i, d in enumerate(DEP)]
g2 = np.arange(b0, b1, 0.1); g2 = g2[~inside(g2, PX)]
t_st = sum(1 for x in g2 if inside([x], STAND)[0]) * 0.1
t_r20 = sum(1 for x in g2 if any(s <= x < min(e, s + 20.0) for s, e in RECEDE)) * 0.1
t_rl = sum(1 for x in g2 if any(s + 20.0 <= x < e for s, e in RECEDE)) * 0.1
t_pre = sum(1 for x in g2 if x < DEP[0]) * 0.1
print(f"\n== N2 멀어지기 ({d2.name}): 출발 {DEP}, 행인 {PASS2}, 센 시간 서 있음 {t_st/60:.1f}분, 멀어짐 0~20초 {t_r20/60:.1f}분, "
      f"멀어짐 20초 넘게 {t_rl/60:.1f}분, 첫 출발 전 {t_pre/60:.1f}분")
print("  판       | 서 있는 동안 경보 | 오경보(멀어짐) 합 | 돌아선 뒤 0~20초 | 20초 넘게 | 첫 출발 전")
for m, ta in A2.items():
    ta = ta[(ta >= b0) & (ta < b1) & ~inside(ta, PX)]
    st = int(inside(ta, STAND).sum())
    r20 = sum(1 for x in ta if any(s <= x < min(e, s + 20.0) for s, e in RECEDE))
    rl = sum(1 for x in ta if any(s + 20.0 <= x < e for s, e in RECEDE))
    pre = int(np.sum(ta < DEP[0]))
    print(f"  {m:<8} | {st} | {r20 + rl} | {r20} | {rl} | {pre}   시각 " + ", ".join(f"{x:.0f}" for x in ta))
