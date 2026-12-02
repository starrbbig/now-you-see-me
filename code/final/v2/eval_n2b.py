"""eval_n2b.py (12/2): hallB N2b 서 있다 멀어지기 6번을 촬영자 메모(출발·도착·돌아섬, notes.txt)로 나눠 센다. 시험 전용, 저장소 live_tests만 읽음.
  1) 돌아선 뒤 그림자가 빠지는 시간(z_mean이 서 있을 때의 25% 밑), 2) 판별 경보(다가옴·서 있음·돌아선 뒤),
  3) rule_fade.py의 재경보 규칙 1·2(둘 다 N2b 촬영 전에 커밋: 77ee8ee, 317df15)를 v2·v2 rbf에 그대로 적용 = N2b는 처음 보는 데이터.
4:37 가까이 온 그림자(촬영자 메모)는 270~290초를 뺀다. 출력: python eval_n2b.py > out/eval_n2b_log.txt
"""
import sys
from pathlib import Path
import numpy as np
V2 = Path(__file__).resolve().parent; REPO = V2.parents[1]
sys.path.insert(0, str(REPO / "recorder")); sys.path.insert(0, str(V2)); sys.dont_write_bytecode = True
import joblib, free_eval as FE, m1
from m2 import M2Model
from features import alarm_indices
import features_int as FI
from unseen_eval import load_one, comb
from live_int import score as rf_score
d = REPO / "live_tests" / "20261202_213353_hallB_N2b_live_N2b"
MEMO = [(40, 46, 57), (80, 86, 96), (120, 126, 136), (160, 166, 176), (200, 205, 215), (240, 245, 255)]   # 출발, 도착, 돌아섬(초)
_, tk = load_one(d); t = tk["t"]; rel = t - t[0]
f = {"v1": FI.run(t, tk["lref"], tk["lc"], tk["px"], tk["glob"])[0], "v2": FI.run(t, tk["lref"], tk["lc"], tk["px"], tk["glob"], hold=True, revert=True)[0]}
m2m = M2Model.load(); T = FE.TEST_TARGET
METH = {"v1 M0": ("v1", lambda f: np.asarray(f["z_mean"], float), FE.M0_K), "v1 M2": ("v1", lambda f: m2m.score_x(m1.inputs(f)), float(m2m.d["thresholds"][T]))}
for tag, label, fv, h in (("v1", "v1.1", "v1", False), ("v2nb8", "v2", "v2", True), ("v2nb8_rbf", "v2 rbf", "v2", True), ("v3", "v3", "v2", True)):
    mdl = joblib.load(V2 / "out" / tag / "model_all.joblib"); rf = mdl["rf"]
    if "n_jobs" in rf.get_params(): rf.set_params(n_jobs=1)
    sc = (lambda rf: (lambda X: np.where(np.isnan(X).any(1), np.nan, rf.decision_function(np.nan_to_num(X)))))(rf) if "rbf" in tag else (lambda rf: (lambda X: rf_score(rf, X)))(rf)
    METH[label] = (fv, (lambda sc, p: lambda f: comb(sc(m1.inputs(f)), f["z_mean"], f["hold"], *p))(sc, mdl["pair_m2h"]), 0.5) if h else (fv, (lambda sc: lambda f: sc(m1.inputs(f)))(sc), float(mdl["thr_m2"]))
z = np.asarray(f["v2"]["z_mean"], float)
def zat(a, b): m = (rel >= a) & (rel < b); return float(np.nanmean(z[m]))
print(f"녹화 {rel[-1]/60:.1f}분. 빈 화면 z(5~35초) 평균 {zat(5,35):.1f}, 표준편차 {np.nanstd(z[(rel>=5)&(rel<35)]):.1f}")
print("\n차례 | 서 있을 때 z | 돌아선 뒤 1초마다 z (0~8초) | 그림자 빠짐(z가 서 있을 때의 25% 밑) = 돌아선 뒤 몇 초")
CLR = []
for k, (dep, arr, turn) in enumerate(MEMO, 1):
    zs = zat(arr + 1, turn)
    seq = [zat(turn + s, turn + s + 1) for s in range(0, 9)]
    clr = next((turn + s / 10 for s in range(0, 150) if zat(turn + s / 10, turn + s / 10 + 0.5) < 0.25 * zs), np.nan)
    CLR.append(clr)
    print(f" {k}   | {zs:6.1f} | " + " ".join(f"{v:5.1f}" for v in seq) + f" | {clr - turn:.1f}초")
print("\n판      | 다가오는 중(출발~도착) | 서 있는 동안(도착~돌아섬) | 돌아선 뒤 그림자 빠지기 전 | 그림자 빠진 뒤~다음 출발 | 첫 출발 전")
END = rel[-1] - 30
EXCL = [(274.0, 290.0)]    # 4:37 가까이 온 그림자(촬영자 메모), 아래 z 추적으로 폭 확인
for m, (fv, fn, k) in METH.items():
    ta = rel[alarm_indices(t, fn(f[fv]), k)]
    ta = ta[(ta >= 30) & (ta < END) & ~np.array([any(a <= x < b for a, b in EXCL) for x in ta], bool)]
    app = st = rec = aft = 0
    for i, (dep, arr, turn) in enumerate(MEMO):
        nxt = MEMO[i + 1][0] if i + 1 < len(MEMO) else END
        app += int(np.sum((ta >= dep) & (ta < arr))); st += int(np.sum((ta >= arr) & (ta < turn)))
        rec += int(np.sum((ta >= turn) & (ta < CLR[i]))); aft += int(np.sum((ta >= CLR[i]) & (ta < nxt)))
    pre = int(np.sum(ta < MEMO[0][0]))
    print(f"{m:<7} | {app} | {st} | {rec} | {aft} | {pre}   시각 " + ", ".join(f"{x:.0f}" for x in ta))
print("\n4:37 부근 z(1초 평균):", " ".join(f"{s}s:{zat(s, s+1):.0f}" for s in range(268, 296, 2)))

print("\n[돌아선 뒤 경보: 돌아선 시각 기준 몇 초 뒤에 울렸나, 4:37 그림자(보이기 3초 전 270초 ~ 290초) 뺌]")
for m, (fv, fn, k) in METH.items():
    ta = rel[alarm_indices(t, fn(f[fv]), k)]
    ta = ta[(ta >= 30) & (ta < END) & ~((ta >= 270) & (ta < 290))]
    after = []
    for i, (dep, arr, turn) in enumerate(MEMO):
        nxt = MEMO[i + 1][0] if i + 1 < len(MEMO) else END
        after += [round(x - turn, 1) for x in ta if turn <= x < nxt]
    print(f"  {m:<7}: {len(after)}번 {after}")


# ---- 3) 재경보 규칙 ----
print(chr(10) + "[재경보 규칙(rule_fade.py), N2b는 규칙 커밋 뒤 찍음]")
import types
src = (V2 / "rule_fade.py").read_text(encoding="utf-8")
src = src[:src.index("# ---------------- A. 7세션 120회")]            # 함수 정의까지만(실행 부분 빼고)
RF = types.ModuleType("rf"); RF.__file__ = str(V2 / "rule_fade.py"); exec(compile(src, "rule_fade.py[defs]", "exec"), RF.__dict__)
import joblib, m1
import features_int as FI
from unseen_eval import load_one, comb
from live_int import score as rf_score
f = f["v2"]
for tag, nm in (("v2nb8", "v2"), ("v2nb8_rbf", "v2 rbf")):
    mdl = joblib.load(V2 / "out" / tag / "model_all.joblib"); rf = mdl["rf"]
    if "n_jobs" in rf.get_params(): rf.set_params(n_jobs=1)
    X = m1.inputs(f)
    s = np.where(np.isnan(X).any(1), np.nan, rf.decision_function(np.nan_to_num(X))) if "rbf" in tag else rf_score(rf, X)
    sc = comb(s, f["z_mean"], f["hold"], *mdl["pair_m2h"]); aux = RF.aux_of(f["z_mean"])
    for rn, fn in RF.RULES:
        ta = rel[fn(t, sc, 0.5, aux)]
        ta = ta[(ta >= 30) & (ta < END) & ~((ta >= 270) & (ta < 290))]
        app = sum(int(np.sum((ta >= a) & (ta < b))) for a, b, _ in MEMO)
        st = sum(int(np.sum((ta >= b) & (ta < c))) for _, b, c in MEMO)
        aft = [round(x - c, 1) for i, (_, _, c) in enumerate(MEMO) for x in ta if c <= x < (MEMO[i + 1][0] if i + 1 < len(MEMO) else END)]
        held = sum(1 for _, b, c in MEMO if np.any((ta >= c - 4) & (ta < c)))   # 돌아서기 직전 4초에도 경보가 이어졌나(서 있는 사람을 계속 잡았나)
        print(f"{nm:<6} {rn:<30} 다가옴 {app}, 서 있는 동안 {st}(돌아서기 직전 4초에도 경보 {held}/6), 돌아선 뒤 {len(aft)}번 {aft}")
