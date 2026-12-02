r"""M2(랜덤포레스트) 학습·평가 (CLAUDE.md 6-4, 2026-11-01 중간발표 전으로 당김). 입력·학습 라벨·평가 구간·경보 규칙은 m1.py와 같다.

랜덤포레스트는 학습한 데이터에 점수를 후하게 주므로, 경보 기준은 학습 세션의 점수가 아니라
학습 세션 안에서 다시 세션 하나씩 빼기로 만든 겹 밖 점수로 고른다(겹 안 겹). 테스트 세션으로는 기준을 고르지 않는다(6-5).
설정(나무 TREES그루, 잎 최소 LEAF, 균형 가중)은 고르지 않고 흔한 값을 썼다(11/1 새벽: 씨앗·잎 50으로 바꿔도 결과 거의 같음).

    python m2.py                   7세션, 세션 하나씩 빼기(겹 안 겹 기준). 결과는 --out(기본 C:\shadow_data\m2_results), 약 15분
    python m2.py --save-model      전체 7세션으로 학습한 모델을 recorder/m2_model.joblib(약 2 MB)에. 기준은 7겹 겹 밖 점수에서 고름
    python m2.py --test <E 세션> <EL 세션>   빈 장면 시험: 저장한 M1·M2와 그 기준, 7세션으로 고른 M0 k를 그대로 두고 몇 번 울리는지 센다
학습·시연 모두 scikit-learn이 필요하다(python -m pip install scikit-learn).
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

import eval_m0 as E
import m1
from m1 import DATA_ROOT, MAIN_TARGET, SESSIONS, TARGETS, as_data, fmt_lead, inputs, load, pick, pool, trial_depth, write_csv

MODEL_PATH = Path(__file__).with_name("m2_model.joblib")
TREES, LEAF = 200, 20
GRID = np.round(np.arange(-5, 14.01, 0.1), 2)     # 점수 = 로그 오즈(확률을 1e-6~1-1e-6로 자름)


def fit(X, y, seed=0):
    from sklearn.ensemble import RandomForestClassifier
    ok = ~np.isnan(X).any(1)
    rf = RandomForestClassifier(n_estimators=TREES, min_samples_leaf=LEAF, class_weight="balanced_subsample",
                                n_jobs=-1, random_state=seed).fit(X[ok], y[ok])
    return rf.set_params(n_jobs=1)              # 시연에서는 프레임 하나씩이라 1이 빠르다


class M2Model:
    """학습한 M2로 점수(로그 오즈)를 낸다. 실시간 시연에서 features.FeatureExtractor 출력에 바로 쓴다."""

    def __init__(self, rf, meta=None):
        self.rf, self.d = rf, meta or {}

    @classmethod
    def load(cls, path=MODEL_PATH):
        import joblib
        obj = joblib.load(path)
        if obj["inputs"] != m1.INPUTS:
            raise ValueError("모델의 입력 목록이 m1.py INPUTS와 다릅니다. 다시 학습하세요.")
        return cls(obj["rf"], obj)

    def score_x(self, X):
        X = np.atleast_2d(X)
        p = self.rf.predict_proba(np.nan_to_num(X))[:, 1]
        s = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
        return np.where(np.isnan(X).any(1), np.nan, s)

    def score(self, f):
        s = self.score_x(inputs(f))
        return s if np.ndim(f["z_mean"]) else s[0]


def oof_scores(takes, names):
    """names 세션들끼리 세션 하나씩 빼기 겹 밖 점수(녹화 번호 -> 점수)."""
    out = {}
    for v in names:
        idx = [i for i, tk in enumerate(takes) if tk["session"] in names and tk["session"] != v]
        m = M2Model(fit(*m1.stack(takes, idx)))
        for i, tk in enumerate(takes):
            if tk["session"] == v:
                out[i] = m.score_x(tk["X"])
    return out


def nested_loso(takes, targets=TARGETS):
    names = list(dict.fromkeys(tk["session"] for tk in takes))
    rows, oof = [], [None] * len(takes)
    for test in names:
        t0 = time.perf_counter()
        inner = [n for n in names if n != test]
        inner_oof = oof_scores(takes, inner)
        tr = [i for i, tk in enumerate(takes) if tk["session"] != test]
        res = E.evaluate(as_data([takes[i] for i in tr], {"m2": [inner_oof[i] for i in tr]}), ks=GRID, scores={"m2": "m2"})
        m = M2Model(fit(*m1.stack(takes, tr)))
        te = [i for i, tk in enumerate(takes) if tk["session"] == test]
        for i in te:
            oof[i] = m.score_x(takes[i]["X"])
        test_data = as_data([takes[i] for i in te], {"m2": [oof[i] for i in te]})
        for kind in ("평상시", "전체"):
            for target in targets:
                thr = pick(res, target, kind)
                rows.append({"test": test, "key": "m2", "kind": kind, "target": target, "thr": thr}
                            | E.evaluate(test_data, ks=[thr], scores={"m2": "m2"}, keep_leads=True)[0])
        print(f"  {test} 뺌 ({time.perf_counter() - t0:.0f}초)", flush=True)
    return rows, oof


def report(rows, out_dir):
    print("\n[M2 세션 하나씩 빼기, 기준은 겹 안 겹] 7세션을 합친 값")
    print("  맞춘 것        목표    탐지(첫 노출 전 3초)   리드 중앙값   3초보다 이른 경보   오경보 평상시(시간당)   교란(시간당)")
    summary = []
    for kind in ("평상시", "전체"):
        for target in TARGETS:
            p = pool([r for r in rows if r["kind"] == kind and r["target"] == target])
            n, hn = p["fa_대기"] + p["fa_빈 장면"], p["h_대기"] + p["h_빈 장면"]
            summary.append({"kind": kind, "target": target, **p, "fa_normal": n, "fa_normal_per_h": n / hn,
                            "fa_disturb_per_h": p["fa_교란"] / p["h_교란"]})
            print(f"  {kind + ' 오경보':<12} {target:4d}/h   {p['detected_3s']:4d}/{p['trials']} ({100 * p['detected_3s'] / p['trials']:5.1f}%)"
                  f"      {fmt_lead(p['lead_median'])}        {p['early_alarm']:4d}             {n:4d} ({n / hn:5.1f})"
                  f"        {p['fa_교란']:4d} ({p['fa_교란'] / p['h_교란']:6.1f})")
    write_csv(out_dir / "m2_loso_summary.csv", summary)
    write_csv(out_dir / "m2_loso.csv", rows)


def report_sessions(takes, rows, oof, out_dir, kind="평상시", target=MAIN_TARGET):
    thr = float(np.median([r["thr"] for r in rows if r["kind"] == kind and r["target"] == target]))
    print(f"\n[조건별] M2 겹 밖 점수, 모든 세션에 같은 기준 {thr:.2f}(겹마다 {kind} {target}/h로 고른 값의 중앙값)")
    out = []
    for name in dict.fromkeys(tk["session"] for tk in takes):
        idx = [i for i, tk in enumerate(takes) if tk["session"] == name]
        r = E.evaluate(as_data([takes[i] for i in idx], {"m2": [oof[i] for i in idx]}), ks=[thr], scores={"m2": "m2"})[0]
        lead = r["lead_median"] if r["lead_median"] is not None else np.nan
        out.append({"session": name, "condition": takes[idx[0]]["condition"], "trial_depth_pct": trial_depth(takes, name),
                    "trials": r["trials"], "detect": r["detected_3s"],
                    "lead": lead, "fa_normal": r["fa_대기"] + r["fa_빈 장면"], "fa_disturb": r["fa_교란"]})
        print(f"  {name:<25} {out[-1]['condition']:<4} 시행 깊이 {out[-1]['trial_depth_pct']:.2f}%  "
              f"{r['detected_3s']:2d}/{r['trials']:2d}  리드 {fmt_lead(lead)}  "
              f"오경보 평상시 {out[-1]['fa_normal']} 교란 {out[-1]['fa_disturb']}")
    write_csv(out_dir / "m2_conditions.csv", out)


def test_empty(paths, root, out_dir):
    """빈 장면 E·EL 시험(CLAUDE.md 10번 2026-11-01). 7세션으로 만든 모델과 기준을 그대로 두고 처음 보는 빈 장면에서 몇 번 울리는지 센다.
    M1·M2 기준은 모델 파일의 thresholds, M0 k는 7세션에서 같은 목표로 고른다. E·EL로는 아무것도 고르지 않는다."""
    for p in paths:
        cond = json.loads((root / p / "session.json").read_text(encoding="utf-8"))["condition"]
        if cond not in m1.EMPTY:
            raise SystemExit(f"--test는 빈 장면(E·EL) 세션만 받습니다({Path(p).name}: {cond}).")
    m1m, m2m = m1.M1Model.load(), M2Model.load()
    print(f"모델: M1 {m1m.d.get('made', '?')}, M2 {m2m.d.get('made', '?')} (7세션으로 학습)")
    print("\nM0 k를 고를 7세션 읽기")
    res0 = E.evaluate(as_data(load(SESSIONS, root)), ks=m1.GRID["z_mean"], scores={"z_mean": "z_mean"})
    methods = []
    for t in TARGETS:
        key = f"평상시 {t}/h"
        methods += [("M0", t, "z_mean", float(pick(res0, t, "평상시"))),
                    ("M1", t, "m1", float(m1m.d["thresholds"][key])),
                    ("M2", t, "m2", float(m2m.d["thresholds"][key]))]
    print("\n빈 장면 세션 읽기")
    takes = load({str(Path(p)): [] for p in paths}, root)
    data = as_data(takes, {"m1": [m1m.score_x(tk["X"]) for tk in takes], "m2": [m2m.score_x(tk["X"]) for tk in takes]})
    names = list(dict.fromkeys(tk["session"] for tk in takes))
    rows, alarms = [], []
    for method, target, key, thr in methods:
        for name in names + ["합계"]:
            r = E.evaluate([d for d in data if name in ("합계", d[0])], ks=[thr], scores={key: key})[0]
            h = r["h_빈 장면"]
            rows.append({"method": method, "target": target, "thr": thr, "session": name, "hours": h,
                         "fa": r["fa_빈 장면"], "fa_per_h": r["fa_빈 장면"] / h if h else np.nan, "alarm_seen": r["alarm_seen"]})
        if target == MAIN_TARGET:          # 영상에서 원인을 볼 수 있게 울린 시각을 남긴다
            for tk, (name, t, f, cls, _) in zip(takes, data):
                for i in E.alarm_times(t, f[key], thr):
                    alarms.append({"method": method, "session": name, "take": tk["take"],
                                   "sec_from_take_start": round(float(t[i] - t[0]), 1), "class": cls[i]})
    total = [r for r in rows if r["session"] == "합계"]
    print(f"\n[빈 장면 시험] 모델·기준은 7세션으로 고정, 빈 장면 {total[0]['hours'] * 60:.0f}분")
    print("  방법  목표(학습 데이터)   기준       오경보(시간당)   사람 보임에서 울림(안 셈)")
    for r in total:
        print(f"  {r['method']}   평상시 {r['target']:2d}/h       {r['thr']:7.2f}    {r['fa']:4d} ({r['fa_per_h']:5.1f})       {r['alarm_seen']}")
    print(f"  세션별(평상시 {MAIN_TARGET}/h 기준): "
          + ", ".join(f"{r['session']} {r['method']} {r['fa']}회/{r['hours'] * 60:.0f}분"
                      for r in rows if r["target"] == MAIN_TARGET and r["session"] != "합계"))
    write_csv(out_dir / "empty_test.csv", rows)
    write_csv(out_dir / "empty_test_alarms.csv", alarms, ["method", "session", "take", "sec_from_take_start", "class"])
    print(f"  울린 시각: {out_dir / 'empty_test_alarms.csv'} (평상시 {MAIN_TARGET}/h 기준, 녹화 시작 뒤 초)")


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")
    p = argparse.ArgumentParser(description="M2(랜덤포레스트) 학습·평가")
    p.add_argument("--root", default=str(DATA_ROOT))
    p.add_argument("--out", default=str(DATA_ROOT / "m2_results"))
    p.add_argument("--save-model", action="store_true", help="전체로 학습한 모델을 recorder/m2_model.joblib에 저장")
    p.add_argument("--test", nargs="+", metavar="SESSION", help="빈 장면 E·EL 세션 폴더(경로나 --root 안 이름). 학습 없이 시험만")
    a = p.parse_args()
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if a.test:
        test_empty(a.test, Path(a.root), out_dir)
        print(f"\n결과 폴더: {out_dir} ({time.perf_counter() - t0:.0f}초)")
        return
    print("세션 읽기·특징 계산")
    takes = load(SESSIONS, Path(a.root))
    print("\n세션 하나씩 빼기(7겹, 기준은 겹 안 6겹)")
    rows, oof = nested_loso(takes)
    report(rows, out_dir)
    report_sessions(takes, rows, oof, out_dir)
    if a.save_model:
        import joblib
        names = list(dict.fromkeys(tk["session"] for tk in takes))
        all_oof = oof_scores(takes, names)
        res = E.evaluate(as_data(takes, {"m2": [all_oof[i] for i in range(len(takes))]}), ks=GRID, scores={"m2": "m2"})
        rf = fit(*m1.stack(takes, range(len(takes))))
        obj = {"rf": rf, "inputs": m1.INPUTS, "trees": TREES, "leaf": LEAF,
               "thresholds": {f"평상시 {t}/h": float(pick(res, t, "평상시")) for t in TARGETS},
               "trained_on": SESSIONS, "made": datetime.now().isoformat(timespec="seconds"),
               "note": "m2.py --save-model. 기준은 7세션 세션 하나씩 빼기 겹 밖 점수에서 고름. 실시간 시연용."}
        joblib.dump(obj, MODEL_PATH, compress=3)
        print(f"\n모델: {MODEL_PATH} (기준 {obj['thresholds']})")
    print(f"\n결과 폴더: {out_dir} ({time.perf_counter() - t0:.0f}초)")


if __name__ == "__main__":
    main()
