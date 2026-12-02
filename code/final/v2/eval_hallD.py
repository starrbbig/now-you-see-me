"""hallD(네 번째 장소, 12/2 낮, 처음 보는 장소) 평소 접근 20번을 잠근 판으로 평가. 시험 전용. 저장소 live_tests·labels만 읽는다.
세는 규칙은 unseen_p2s.py와 같다(처음·끝 30초 제외, 첫 노출 전 3초 안 = 탐지, 오경보 = 첫 노출 6초 전~10초 뒤 밖).
첫 노출 = labels/<폴더>/labels_영재.csv(free_eval 자동 후보를 사진으로 확인, 녹화 2의 자동 후보 1번 = 계획에 없던 사람은 뺌).
뺄 구간 = 화면 움직임으로 찾은 행인 구간의 3초 전 ~ 사라진 뒤 0.5초(notes.txt). 출력 out/eval_hallD_log.txt
    python eval_hallD.py"""
import csv, sys
from pathlib import Path
import numpy as np
V2 = Path(__file__).resolve().parent; REPO = V2.parents[1]
sys.path.insert(0, str(REPO / "recorder")); sys.path.insert(0, str(V2)); sys.dont_write_bytecode = True
import joblib, free_eval as FE, m1
from m2 import M2Model
from m1nl import NLModel
from features import alarm_indices
import features_int as FI
from unseen_eval import load_one, comb
from live_int import score as rf_score
W = np.array([0.114, 0.587, 0.299])
LIVE = REPO / "live_tests"
LOGNAME = "eval_hallD_log.txt"
_LOG = open(V2 / "out" / LOGNAME, "w", encoding="utf-8")
_print = print
def print(*a, **k):
    _print(*a, **k); _LOG.write(" ".join(str(x) for x in a) + chr(10)); _LOG.flush()

REC = {"녹화 1": ("20261202_161040_hallD_live_P4", [], []),
       "녹화 2": ("20261202_162041_hallD_live_P4", [1], [(33.4, 40.8), (95.5, 102.7), (123.3, 130.8)])}
m1m, m2m, nl = m1.M1Model.load(), M2Model.load(), NLModel.load()
T = FE.TEST_TARGET
METH = {"v1 M0": ("v1", lambda f: np.asarray(f["z_mean"], float), FE.M0_K),
        "v1 M1": ("v1", lambda f: m1m.score_x(m1.inputs(f)), float(m1m.d["thresholds"][T])),
        "v1 M2": ("v1", lambda f: m2m.score_x(m1.inputs(f)), float(m2m.d["thresholds"][T])),
        "v1 rbf": ("v1", lambda f: nl.score_x(m1.inputs(f)), float(nl.d["thresholds"][T]))}
for tag, label, fv, h in (("v1", "v1.1", "v1", False), ("v1_rbf", "v1.1 rbf", "v1", False),
                         ("v2nb8", "v2", "v2", True), ("v2nb8_rbf", "v2 rbf", "v2", True), ("v3", "v3", "v2", True)):
    mdl = joblib.load(V2 / "out" / tag / "model_all.joblib"); rf = mdl["rf"]
    if "n_jobs" in rf.get_params(): rf.set_params(n_jobs=1)
    sc = (lambda rf: (lambda X: np.where(np.isnan(X).any(1), np.nan, rf.decision_function(np.nan_to_num(X)))))(rf) if "rbf" in tag \
        else (lambda rf: (lambda X: rf_score(rf, X)))(rf)
    METH[label] = (fv, (lambda sc, p: lambda f: comb(sc(m1.inputs(f)), f["z_mean"], f["hold"], *p))(sc, mdl["pair_m2h"]), 0.5) if h \
        else (fv, (lambda sc: lambda f: sc(m1.inputs(f)))(sc), float(mdl["thr_m2"]))
tot = {k: {"det": 0, "n": 0, "det6": 0, "fa": 0, "leads": []} for k in METH}
mins_all = 0.0
for nm, (folder, drop, excl) in REC.items():
    d = LIVE / folder
    _, tk = load_one(d); t = tk["t"]; rel = t - t[0]
    fes = [float(r["first_exposure_t"]) - t[0] for r in csv.DictReader(open(REPO / "labels" / folder / "labels_영재.csv", encoding="utf-8-sig"))]   # 사진 확인한 첫 노출(계획에 없던 사람 뺌)
    f = {"v1": FI.run(t, tk["lref"], tk["lc"], tk["px"], tk["glob"])[0],
         "v2": FI.run(t, tk["lref"], tk["lc"], tk["px"], tk["glob"], hold=True, revert=True)[0]}
    rat = (tk["lc"] @ W).mean(1) / (tk["lref"] @ W)
    depth = [100 * (1 - rat[(rel >= fe - 0.6) & (rel < fe - 0.4)].mean() / rat[(rel >= fe - 5) & (rel < fe - 3)].mean()) for fe in fes]
    a0, a1 = 30.0, rel[-1] - 30.0
    mask = (rel >= a0) & (rel < a1)
    for x, y in excl: mask &= ~((rel >= x) & (rel < y))
    for fe in fes: mask &= ~((rel >= fe - FE.APPROACH) & (rel < fe + FE.VISIBLE))
    mins = float(np.diff(rel, append=rel[-1])[mask].sum()) / 60; mins_all += mins
    i05 = [np.searchsorted(rel, fe - 0.5) for fe in fes]
    print(f"\n== {nm} {folder}: 첫 노출 {len(fes)}번, 평상시 센 시간 {mins:.1f}분, 그림자 깊이 중앙값 {np.median(depth):.2f}% (범위 {min(depth):.2f}~{max(depth):.2f}), "
          f"sigma_mean(v2) {np.median([f['v2']['sigma_mean'][i] for i in i05]):.5f}, z_mean(v2) {np.median([f['v2']['z_mean'][i] for i in i05]):.1f}")
    for name, (fv, fn, k) in METH.items():
        ta = rel[alarm_indices(t, fn(f[fv]), k)]
        keep = (ta >= a0) & (ta < a1)
        for x, y in excl: keep &= ~((ta >= x) & (ta < y))
        det, leads, det6 = 0, [], 0
        for fe in fes:
            w = ta[(ta >= fe - FE.WINDOW) & (ta < fe)]
            if len(w): det += 1; leads.append(fe - w.min())
            det6 += int(np.any((ta >= fe - FE.APPROACH) & (ta < fe)))
            keep &= ~((ta >= fe - FE.APPROACH) & (ta < fe + FE.VISIBLE))
        T_ = tot[name]; T_["det"] += det; T_["n"] += len(fes); T_["det6"] += det6; T_["fa"] += int(keep.sum()); T_["leads"] += leads
        print(f"  {name:<9} {det}/{len(fes)} (6초 안 {det6})  리드 {np.median(leads) if leads else float('nan'):.2f}초  평상시 오경보 {int(keep.sum())}")
print(f"\n== 합계 (평상시 {mins_all:.1f}분)")
for name, T_ in tot.items():
    print(f"  {name:<9} 3초 안 {T_['det']}/{T_['n']} (6초 안 {T_['det6']})  리드 중앙값 {np.median(T_['leads']):.2f}초  평상시 오경보 {T_['fa']}")
