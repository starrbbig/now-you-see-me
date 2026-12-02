"""11/29 hallB P2 스트레스 촬영(P1·P3·P4·P5·P6·P8)을 잠근 모델들로 한 번 평가한다(시험 전용).

순서표 final/notes/P2촬영_순서표_1127.md 3절의 세는 규칙, 촬영 전에 줄인 판(P1 notes.txt).
- 데이터: 저장소 live_tests/<폴더>/ (영상 없이 frames.csv 등), 첫 노출: labels/<폴더>/labels_영재.csv
  (사진으로 확인, 점수 보기 전). 뺄 구간·끝은 각 notes.txt의 "[11/29 확정, 결과 보기 전]" 줄과 같다.
- 세는 구간: 녹화 [30초, 끝−30초). 탐지 = 첫 노출 전 3초 안 경보(6초 안도 같이 보고). 오경보에서 빼는 구간 = 첫 노출 6초 전 ~ 10초 뒤
  (P5 '서 있다 나오기'는 25초 전부터, 그 [fe−25, fe−3) 경보는 '서 있는 사람 경보'로 따로 셈).
- 방법: v1(11/1 고정본 M0·M1·M2·rbf), v1.1, v1.1 rbf, v2(주, 잠금), v2 rbf, v3. 특징 추출기·모델·기준은 잠근 그대로 읽는다.
출력: out/unseen_p2s.json

--check1121: 같은 세는 코드를 11/21 P2(이미 연 데이터)에 v1 M0·M1·M2로만 돌려 기록된 숫자(free_summary.csv: 11/11, 리드 1.41/1.27/1.60초,
평상시 오경보 0)가 다시 나오는지 본다(11/29 추가, 코드 검증). 첫 노출은 11/21 free_arrivals.csv. 출력: out/unseen_p2s_check1121.json·_log.txt
"""
import csv
import json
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
from m1nl import NLModel  # noqa: E402
from features import alarm_indices  # noqa: E402
import features_int as FI  # noqa: E402
from unseen_eval import load_one, comb  # noqa: E402
from live_int import score as rf_score  # noqa: E402

SC = {  # 장면: (폴더, 뺄 구간(초), 끝(초, None = 녹화 끝), 오경보 종류, 서 있다 나오기)
    "P1": ("20261129_213645_hallB_live_P2S", [(55.0, 62.0)], None, "평상시", False),
    "P3": ("20261129_214143_hallB_live_P2S", [], 250.0, "교란", False),
    "P4": ("20261129_215218_hallB_live_P2S", [], None, "교란", False),
    "P5": ("20261129_215918_hallB_live_P2S", [], None, "평상시", True),
    "P6": ("20261129_220554_hallB_live_P2S", [(150.5, 157.0)], None, "교란", False),
    "P8": ("20261129_221307_hallB_live_P2S", [(65.0, 80.0)], None, "평상시", False),
}
STAND_PRE = 25.0
CHECK = "--check1121" in sys.argv
if CHECK:
    SC = {"P2_1121": ("20261121_001508_hallB_live_P2", [], None, "평상시", False)}


def first_exposures(folder):
    if CHECK:
        fr = list(csv.DictReader(open(REPO / "live_tests" / folder / "frames.csv", encoding="utf-8-sig")))
        t0, at = float(fr[0]["t_perf"]), {r["frame"]: float(r["t_perf"]) for r in fr}
        return [at[r["frame"]] - t0 for r in csv.DictReader(open(REPO / "live_tests" / folder / "free_arrivals.csv", encoding="utf-8-sig"))]
    f = REPO / "labels" / folder / "labels_영재.csv"
    if not f.exists():
        return []
    t0 = float(next(csv.DictReader(open(REPO / "live_tests" / folder / "frames.csv", encoding="utf-8-sig")))["t_perf"])
    return [float(r["first_exposure_t"]) - t0 for r in csv.DictReader(open(f, encoding="utf-8-sig"))]  # 확정 프레임의 정확한 시각


tks = {}
for k, (folder, *_r) in SC.items():
    _, tk = load_one(REPO / "live_tests" / folder)
    tk["fes"] = first_exposures(folder)
    tk["f"] = {"v1": FI.run(tk["t"], tk["lref"], tk["lc"], tk["px"], tk["glob"])[0]}
    if not CHECK:
        tk["f"]["v2"] = FI.run(tk["t"], tk["lref"], tk["lc"], tk["px"], tk["glob"], hold=True, revert=True)[0]
    tks[k] = tk
    print(f"{k} 특징 끝 (첫 노출 {len(tk['fes'])})", flush=True)

m1m, m2m, nl = m1.M1Model.load(), M2Model.load(), NLModel.load()
T = FE.TEST_TARGET
METH = {"v1 M0": ("v1", lambda f: np.asarray(f["z_mean"], float), FE.M0_K),
        "v1 M1": ("v1", lambda f: m1m.score_x(m1.inputs(f)), float(m1m.d["thresholds"][T])),
        "v1 M2": ("v1", lambda f: m2m.score_x(m1.inputs(f)), float(m2m.d["thresholds"][T])),
        "v1 rbf": ("v1", lambda f: nl.score_x(m1.inputs(f)), float(nl.d["thresholds"][T]))}
for tag, label, fv, h in () if CHECK else (("v1", "v1.1", "v1", False), ("v1_rbf", "v1.1 rbf", "v1", False),
                         ("v2nb8", "v2", "v2", True), ("v2nb8_rbf", "v2 rbf", "v2", True), ("v3", "v3", "v2", True)):
    mdl = joblib.load(V2 / "out" / tag / "model_all.joblib")
    rf = mdl["rf"]
    if "n_jobs" in rf.get_params():
        rf.set_params(n_jobs=1)
    sc = (lambda rf: (lambda X: np.where(np.isnan(X).any(1), np.nan, rf.decision_function(np.nan_to_num(X)))))(rf) if "rbf" in tag \
        else (lambda rf: (lambda X: rf_score(rf, X)))(rf)
    if h:
        METH[label] = (fv, (lambda sc, p: lambda f: comb(sc(m1.inputs(f)), f["z_mean"], f["hold"], *p))(sc, mdl["pair_m2h"]), 0.5)
    else:
        METH[label] = (fv, (lambda sc: lambda f: sc(m1.inputs(f)))(sc), float(mdl["thr_m2"]))

if CHECK:
    del METH["v1 rbf"]
res = {}
for name, (fv, fn, k) in METH.items():
    r = {"k": k, "scene": {}}
    tot = {"det": 0, "n": 0, "fa_평상시": 0, "fa_교란": 0, "min_평상시": 0.0, "min_교란": 0.0, "stand": 0, "early": 0, "det6": 0, "leads": []}
    for sk, (folder, excl, end, kind, stand) in SC.items():
        tk = tks[sk]
        fes = tk["fes"]
        t, rel = tk["t"], tk["t"] - tk["t"][0]
        ta = rel[alarm_indices(t, fn(tk["f"][fv]), k)]
        dur = rel[-1] if end is None else end
        a0, a1 = 30.0, dur - 30.0
        keep = (ta >= a0) & (ta < a1)
        mask = (rel >= a0) & (rel < a1)
        for x, y in excl:
            keep &= ~((ta >= x) & (ta < y))
            mask &= ~((rel >= x) & (rel < y))
        det, leads, st, early, det6 = 0, [], 0, 0, 0
        pre = STAND_PRE if stand else FE.APPROACH
        for fe in fes:
            w = ta[(ta >= fe - FE.WINDOW) & (ta < fe)]
            if len(w):
                det += 1
                leads.append(fe - w.min())
            early += int(np.any((ta >= fe - FE.APPROACH) & (ta < fe - FE.WINDOW)))
            det6 += int(np.any((ta >= fe - FE.APPROACH) & (ta < fe)))
            if stand:
                st += int(np.sum((ta >= fe - STAND_PRE) & (ta < fe - FE.WINDOW)))
            keep &= ~((ta >= fe - pre) & (ta < fe + FE.VISIBLE))
            mask &= ~((rel >= fe - pre) & (rel < fe + FE.VISIBLE))
        fa = int(keep.sum())
        mins = float(np.diff(rel, append=rel[-1])[mask].sum()) / 60
        r["scene"][sk] = {"det": det, "n": len(fes), "lead": float(np.median(leads)) if leads else None, "fa": fa, "min": mins,
                          "kind": kind, "stand": st, "early": early, "det6": det6}
        tot["det"] += det
        tot["n"] += len(fes)
        tot["fa_" + kind] += fa
        tot["min_" + kind] += mins
        tot["stand"] += st
        tot["early"] += early
        tot["det6"] += det6
        tot["leads"] += leads
    tot["lead"] = float(np.median(tot["leads"])) if tot["leads"] else None
    del tot["leads"]
    r["tot"] = tot
    res[name] = r

if CHECK:
    rec = {r["method"]: r for r in csv.DictReader(open(REPO / "live_tests" / SC["P2_1121"][0] / "free_summary.csv", encoding="utf-8-sig"))}
    ok = True
    for name, r in res.items():
        m = name.split()[-1]
        g = r["scene"]["P2_1121"]
        want = (int(rec[m]["detected_3s"]), round(float(rec[m]["lead_median"]), 2), int(rec[m]["fa_평상시"]))
        got = (g["det"], round(g["lead"], 2), g["fa"])
        same = got == want
        ok &= same
        print(f"{name}: 다시 센 값 탐지 {got[0]}/{g['n']}, 리드 {got[1]:.2f}초, 평상시 오경보 {got[2]} | 기록 {want[0]}/11, {want[1]:.2f}초, {want[2]} -> {'같음' if same else '다름'}")
    print("재현:", "통과" if ok else "실패")
    print("참고: 11/21 free_alarms.csv에서 M0 31.07초 경보는 '사람 보임'(녹화 처음 30초에 나와 평가에서 뺀 사람이 아직 보임)으로 분류돼 있다.")
    res["_reproduced"] = bool(ok)
    json.dump(res, open(V2 / "out" / "unseen_p2s_check1121.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    sys.exit(0)
print("\n방법        | P1 평소 | P3 지나간 직후 | P4 기준영역 | P5 서 있다 | P6 붐빔 | 합계 탐지 | 리드 | 오경보 평상시(분) / 교란(분) | P5 서 있는 동안 경보")
for name, r in res.items():
    s, tt = r["scene"], r["tot"]
    cells = " | ".join(f"{s[x]['det']}/{s[x]['n']}" for x in ("P1", "P3", "P4", "P5", "P6"))
    lead = f"{tt['lead']:.2f}s" if tt["lead"] is not None else "-"
    print(f"{name:<11} | {cells} | {tt['det']}/{tt['n']} | {lead} | {tt['fa_평상시']} ({tt['min_평상시']:.1f}) / {tt['fa_교란']} ({tt['min_교란']:.1f}) | {tt['stand']}")
print("\n장면별 오경보:", {n: {k: v["fa"] for k, v in r["scene"].items()} for n, r in res.items()})
print("6초 안 탐지:", {n: f"{r['tot']['det6']}/{r['tot']['n']} " + " ".join(f"{k}:{v['det6']}" for k, v in r["scene"].items() if v["n"]) for n, r in res.items()})
print("장면별 리드:", {n: {k: (round(v["lead"], 2) if v["lead"] is not None else None) for k, v in r["scene"].items()} for n, r in res.items()})
# 기준영역이 얼마나 어두워졌나(P4): B가 서 있는 0:35~2:25 대 처음 0:05~0:28
tk = tks["P4"]
rel = tk["t"] - tk["t"][0]
ref = tk["lref"] @ np.array([0.114, 0.587, 0.299])
a, b = ref[(rel >= 5) & (rel < 28)].mean(), ref[(rel >= 35) & (rel < 145)].mean()
print(f"\nP4 기준영역 밝기: B 서기 전 {a:.4f}, 서 있는 동안 {b:.4f} -> {100 * (1 - b / a):.1f}% 어두워짐")
res["_p4_ref_darkening_pct"] = 100 * (1 - b / a)
(V2 / "out").mkdir(exist_ok=True)
json.dump(res, open(V2 / "out" / "unseen_p2s.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
