r"""잠근 v2를 처음 보는 데이터로 한 번만 평가한다(CLAUDE.md 10번 "v2를 잠갔다", 11/27). 학습·기준 고르기는 하지 않는다.
    python unseen_eval.py --v1      1단계: v1 고정본만 돌려 이미 기록된 숫자(11/1·11/21·11/24)와 같은지 확인(새로 여는 데이터 없음)
    python unseen_eval.py --open    2단계: v1·v1 rbf·v2·v2 rbf·v3를 한 번 평가(결과 out\unseen_eval.json, out\unseen_eval_log.txt)

데이터와 세는 규칙(모두 결과 보기 전에 정해 둔 것)
  E·EL  C:\shadow_data\20261101_2315_hallA_E, 20261102_0015_hallA_EL. 처음·끝 30초 제외(m1.EMPTY_TRIM, 11/1). 경보 수 = 오경보.
  P2    live_tests\20261121_001508_hallB_live_P2. free_eval 규칙 그대로(자동 첫 노출, 처음·끝 30초의 첫 노출 제외, 3초 안 = 탐지, 11/21).
  R1~R5 live_tests\20261124_*_R1~R5. 처음·끝 30초 제외, 녹화 전체 = 교란, 계획에 없던 사람 구간 제외(build_raw_r.SESSIONS와 같은 목록).
        R2b 1부는 0:30~2:40만 센다(그 뒤는 2부에서 다시 찍음, 11/24). R5a 3:58 구간은 '모름'으로 따로 센다(11/24).
  R6    live_tests\20261124_*_R6a·b·c·d(다시 찍은 판). 첫 노출 = labels\<세션>\labels_영재.csv(11/24 영상 확인). 3초 안 = 탐지.
        접근 밖 경보 = 센 구간 안에서 첫 노출 6초 전 ~ 10초 뒤 밖, 뺄 구간 밖의 경보.
방법: v1 = 11/1 고정본(M0 18.5, M1·M2 = recorder 모델의 '평상시 12/h'), v1 rbf = 11/21 고정본, v2·v2 rbf·v3 = out\<판>\model_all.joblib(K0, thr_m2, pair_m2h).
  v3는 R을 학습했으므로 R에서는 평가하지 않는다(E·EL·P2만, 채택 판단에는 쓰지 않음).
"""
import sys
sys.dont_write_bytecode = True
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[1].parent
REPO = ROOT / "recorder"
LIVE = ROOT / "live_tests"
DATA = Path(r"C:\shadow_data")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
import joblib                              # noqa: E402
import free_eval as FE                     # noqa: E402
import m1                                  # noqa: E402
from m2 import M2Model                     # noqa: E402
from m1nl import NLModel                   # noqa: E402
from analyze_b import check_pilot_rows     # noqa: E402
from check_pilot import read_frames        # noqa: E402
from features import alarm_indices, from_frames   # noqa: E402
from label_tool import extend_entry        # noqa: E402
import features_int as FI                  # noqa: E402
import build_raw_r as BR                   # noqa: E402
from live_int import comb, evaluate as eval_live, score as rf_score   # noqa: E402

for s in (sys.stdout, sys.stderr):
    s.reconfigure(errors="replace")

E_SESS = ["20261101_2315_hallA_E", "20261102_0015_hallA_EL"]
P2 = "20261121_001508_hallB_live_P2"
R_NAMES = [n for n in BR.SESSIONS]
COUNT_WIN = {"20261124_200721_hallA_live_R2b": (30.0, 160.0)}   # R2b 1부: 0:30~2:40
UNKNOWN = {"20261124_203427_hallA_live_R5a": (235.0, 250.0)}    # R5a 3:58 '모름'
# 셀 때 뺄 구간: 11/24 결과에서 영상으로 확인한 '보인 시간'(3초 전 ~ 0.5초 뒤). build_raw_r.SESSIONS(학습용)는 그보다 앞선
# 화면 움직임 메모로 더 넓게 잡았으므로, 세는 쪽은 11/24 기록과 같게 R2a만 바꾼다(v1 재현 확인에서 찾음, v2 결과 보기 전).
COUNT_EXCL = {"20261124_195433_hallA_live_R2a": [
    (51.1 - 3, 53.2 + 0.5, "0:50 숨은 복도에서 뛰어나온 행인(0:51 첫 노출)"),
    (138.0 - 3, 142.0 + 0.5, "2:18~2:22 격자를 밟고 지나간 사람"),
    (268.0 - 3, 274.0 + 0.5, "4:28~4:34 들어온 사람")]}
CFG = {"v1": {}, "v2": {"hold": True, "revert": True}}
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def load_one(d):
    meta = json.loads((d / "session.json").read_text(encoding="utf-8"))
    px = meta["regions"]["cell_pixels"]
    assert len(meta["takes"]) == 1, d.name
    tk = meta["takes"][0]
    cols = read_frames(d / tk["frames_csv"])
    t, lref, lc = from_frames(cols, len(px))
    return meta, dict(name=d.name, take=str(tk["take"]), t=t, lref=lref, lc=lc, px=px,
                      glob=(np.asarray(cols["brightness"], float) / 255.0) ** 2.2)


def load_all(with_r=True):
    ds = {"E": [], "P2": [], "R": []}
    for n in E_SESS:
        ds["E"].append(load_one(DATA / n)[1])
    meta, tk = load_one(LIVE / P2)
    rect = extend_entry(meta["regions"]["entry_rect"], FE.ENTRY_BOTTOM)
    z = np.load(LIVE / P2 / "free_video.npz")
    assert list(z["rect"]) == list(rect)
    entry, whole = z[f"entry_{tk['take']}"], z[f"whole_{tk['take']}"]
    arr, _ = FE.find_arrivals(tk["t"], entry, whole)
    tk["arrivals"] = arr
    tk["cls"] = FE.frame_classes(tk["t"], check_pilot_rows(LIVE / P2 / "events.csv"), tk["take"], arr, whole)
    ds["P2"].append(tk)
    if with_r:
        for n in R_NAMES:
            _, tk = load_one(LIVE / n)
            lab = ROOT / "labels" / n / "labels_영재.csv"
            tk["fes"] = [float(r["first_exposure_t"]) for r in csv.DictReader(open(lab, encoding="utf-8-sig"))] if lab.exists() else []
            tk["excl"] = COUNT_EXCL.get(n, BR.SESSIONS[n][1])
            ds["R"].append(tk)
    return ds


def feats(ds):
    for group in ds.values():
        for tk in group:
            tk["f"] = {}
            for v, cfg in CFG.items():
                tk["f"][v], _ = FI.run(tk["t"], tk["lref"], tk["lc"], tk["px"], tk["glob"], **cfg)


def methods(open_all):
    m1m, m2m, nl = m1.M1Model.load(), M2Model.load(), NLModel.load()
    T = FE.TEST_TARGET
    out = {  # 이름: (특징 판, 점수 함수, 기준, R에서 평가?)
        "v1 M0": ("v1", lambda f: np.asarray(f["z_mean"], float), FE.M0_K, True),
        "v1 M1": ("v1", lambda f: m1m.score_x(m1.inputs(f)), float(m1m.d["thresholds"][T]), True),
        "v1 M2": ("v1", lambda f: m2m.score_x(m1.inputs(f)), float(m2m.d["thresholds"][T]), True),
        "v1 rbf": ("v1", lambda f: nl.score_x(m1.inputs(f)), float(nl.d["thresholds"][T]), True),
    }
    if not open_all:
        return out
    tags = (("v2nb8", "v2", True), ("v2nb8_rbf", "v2 rbf", True), ("v3", "v3", False))
    if "--extra" in sys.argv:   # 추가 분석(11/27, v2 결과를 본 뒤 정함): 버그를 고친 v1(7세션 재학습, 기준 0.6·rbf 3.1)
        out = {}
        tags = (("v1", "v1.1", True), ("v1_rbf", "v1.1 rbf", True))   # v1.1 = 평가 버그를 고친 v1(11/27 이름 정리)
    for tag, label, use_r in tags:
        mdl = joblib.load(HERE / "out" / tag / "model_all.joblib")
        rf, k0, k2, pair = mdl["rf"], float(mdl["K0"]), float(mdl["thr_m2"]), mdl["pair_m2h"]
        if hasattr(rf, "set_params") and "n_jobs" in rf.get_params():
            rf.set_params(n_jobs=1)
        sc = (lambda rf: (lambda X: np.where(np.isnan(X).any(1), np.nan, rf.decision_function(np.nan_to_num(X)))))(rf) \
            if "rbf" in tag else (lambda rf: (lambda X: rf_score(rf, X)))(rf)
        fv = "v1" if tag.startswith("v1") else "v2"
        if fv == "v2":
            out[f"{label} M2H"] = ("v2", (lambda sc, pair: lambda f: comb(sc(m1.inputs(f)), f["z_mean"], f["hold"], *pair))(sc, pair), 0.5, use_r)
        out[f"{label} M2"] = (fv, (lambda sc: lambda f: sc(m1.inputs(f)))(sc), k2, use_r)
        if tag in ("v2nb8", "v1"):
            out[f"{label} M0"] = (fv, lambda f: np.asarray(f["z_mean"], float), k0, True)
    return out


def alarms(tk, fv, fn, k):
    s = fn(tk["f"][fv])
    return tk["t"][alarm_indices(tk["t"], s, k)], s


def run(ds, meths):
    res = {}
    for name, (fv, fn, k, use_r) in meths.items():
        r = {"k": k}
        # E·EL
        n_e, h_e = 0, 0.0
        for tk in ds["E"]:
            ta, _ = alarms(tk, fv, fn, k)
            rel = ta - tk["t"][0]
            n_e += int(np.sum((rel >= 30) & (rel < tk["t"][-1] - tk["t"][0] - 30)))
            h_e += (tk["t"][-1] - tk["t"][0] - 60) / 3600
        r["E"] = {"fa": n_e, "hours": h_e}
        # P2
        tk = ds["P2"][0]
        _, s = alarms(tk, fv, fn, k)
        r["P2"] = eval_live([tk], [s], k)
        # R
        if use_r and ds["R"]:
            rr, dist, dist_min, unk, r6 = {}, 0, 0.0, 0, {}
            for tk in ds["R"]:
                ta, _ = alarms(tk, fv, fn, k)
                t0 = tk["t"][0]
                rel = ta - t0
                a, b = COUNT_WIN.get(tk["name"], (30.0, tk["t"][-1] - t0 - 30.0))
                keep = (rel >= a) & (rel < b)
                for x, y, _ in tk["excl"]:
                    keep &= ~((rel >= x) & (rel < y))
                if tk["name"] in UNKNOWN:
                    ua, ub = UNKNOWN[tk["name"]]
                    unk += int(np.sum((rel >= ua) & (rel < ub)))
                    keep &= ~((rel >= ua) & (rel < ub))
                short = tk["name"].split("_")[-1]
                if tk["fes"]:
                    hits, leads = 0, []
                    for fe in tk["fes"]:
                        w = ta[(ta >= fe - FE.WINDOW) & (ta < fe)]
                        if len(w):
                            hits += 1
                            leads.append(fe - w.min())
                        keep &= ~((ta >= fe - FE.APPROACH) & (ta < fe + FE.VISIBLE))
                    r6[short] = {"det": hits, "n": len(tk["fes"]), "lead": float(np.median(leads)) if leads else None,
                                 "outside": int(keep.sum())}
                else:
                    rr[short + ("-1부" if tk["name"] in COUNT_WIN else "")] = int(keep.sum())
                    dist += int(keep.sum())
                    tt = tk["t"] - t0
                    msk = (tt >= a) & (tt < b)
                    for x, y, _ in tk["excl"]:
                        msk &= ~((tt >= x) & (tt < y))
                    if tk["name"] in UNKNOWN:
                        msk &= ~((tt >= UNKNOWN[tk["name"]][0]) & (tt < UNKNOWN[tk["name"]][1]))
                    dist_min += float(np.diff(tk["t"], append=tk["t"][-1])[msk].sum()) / 60
            r["R15"] = {"fa": dist, "minutes": dist_min, "per": rr, "unknown_R5": unk}
            r["R6"] = r6
        res[name] = r
    return res


def report(res):
    say("\n방법          기준     | E·EL 오경보(분) | P2 3초 탐지 리드 평상시FA 복귀경보 | R1~R5 교란 오경보(분) [녹화별] 모름 | R6 탐지 a/b/c/d (접근 밖 경보)")
    for name, r in res.items():
        p = r["P2"]
        line = (f"{name:<12} {r['k']:7.2f} | {r['E']['fa']:3d} ({60 * r['E']['hours']:.1f}) | "
                f"{p['det3']}/{p['n']} {p['lead']:.2f}s {p['fa_norm']} {p.get('al_보임·복귀', 0)} | ")
        if "R15" in r:
            q = r["R15"]
            line += f"{q['fa']:3d} ({q['minutes']:.1f}) {q['per']} {q['unknown_R5']} | "
            line += " ".join(f"{k}:{v['det']}/{v['n']}({v['outside']})" for k, v in r["R6"].items())
        else:
            line += "(R은 학습에 써서 평가 안 함)"
        say(line)


EXPECT = {  # 이미 기록된 v1 숫자(11/1 E·EL, 11/21 P2·rbf, 11/24 R)
    "v1 M0": {"E": 0, "P2": 11, "R15": 45, "R6": {"R6a": 6, "R6b": 6, "R6c": 1, "R6d": 0}},
    "v1 M1": {"E": 0, "P2": 11, "R15": 5, "R6": {"R6a": 5, "R6b": 6, "R6c": 2, "R6d": 0}},
    "v1 M2": {"E": 0, "P2": 11, "R15": 3, "R6": {"R6a": 6, "R6b": 6, "R6c": 1, "R6d": 0}},
    "v1 rbf": {"E": 0, "P2": 11, "R15": 4, "R6": {"R6a": 5, "R6b": 6, "R6c": 2, "R6d": 0}},
}


def check_v1(res):
    ok = True
    say("\nv1 재현 확인(기록된 숫자와 비교)")
    for name, e in EXPECT.items():
        r = res[name]
        got = {"E": r["E"]["fa"], "P2": r["P2"]["det3"], "R15": r["R15"]["fa"], "R6": {k: v["det"] for k, v in r["R6"].items()}}
        same = got == e
        ok &= same
        say(f"  {name:<7} {'같음' if same else '다름!'}  얻음 {got}  기록 {e}")
    return ok


P3_DIR = DATA / "live"
P3 = {"20261127_213959_hallA_live_P3": [77.7],   # 녹화 1: 약 1:20 잘못 나온 접근(촬영 중 촬영자가 빼기로 함, 77.7초)
      "20261127_215811_hallA_live_P3": []}


def main_p3():
    """11/27 새 모퉁이(hallC) 처음 보는 장소 평가. 규칙은 11/21 P2와 같음(free_eval 자동 첫 노출 + 사진 확인)."""
    tks = []
    for n, drop in P3.items():
        d = P3_DIR / n
        meta, tk = load_one(d)
        rect = extend_entry(meta["regions"]["entry_rect"], FE.ENTRY_BOTTOM)
        z = np.load(d / "free_video.npz")
        assert list(z["rect"]) == list(rect)
        entry, whole = z[f"entry_{tk['take']}"], z[f"whole_{tk['take']}"]
        arr, _ = FE.find_arrivals(tk["t"], entry, whole)
        tk["cls"] = FE.frame_classes(tk["t"], check_pilot_rows(d / "events.csv"), tk["take"], arr, whole)
        tk["arr_all"] = list(arr)
        keep = []
        for fe in arr:
            rel = tk["t"][fe] - tk["t"][0]
            if any(abs(rel - x) < 1.0 for x in drop):
                tk["cls"][(tk["t"] >= tk["t"][fe] - FE.APPROACH) & (tk["t"] < tk["t"][fe] + FE.VISIBLE)] = "제외"
            else:
                keep.append(fe)
        tk["arrivals"] = keep
        tk["f"] = {v: FI.run(tk["t"], tk["lref"], tk["lc"], tk["px"], tk["glob"], **cfg)[0] for v, cfg in CFG.items()}
        tks.append(tk)
    say(f"새 모퉁이 녹화 {len(tks)}개, 자동 첫 노출 {[len(t['arr_all']) for t in tks]} -> 뺀 뒤 {[len(t['arrivals']) for t in tks]}")
    meths = methods(True)
    sys.argv.append("--extra")
    meths.update(methods(True))
    res = {}
    # v1 재현 확인: 빼기 전 자동 첫 노출 전부로 free_summary.csv(녹화 직후 분석)와 같아야 한다
    say("\nv1 재현 확인(녹화 직후 free_eval 결과와 비교, 빼기 전)")
    for name, key in (("v1 M0", "M0"), ("v1 M1", "M1"), ("v1 M2", "M2")):
        fv, fn, k, _ = meths[name]
        for tk in tks:
            full = dict(tk, arrivals=tk["arr_all"], cls=FE.frame_classes(tk["t"], check_pilot_rows(P3_DIR / tk["name"] / "events.csv"), tk["take"],
                                                                         tk["arr_all"], np.load(P3_DIR / tk["name"] / "free_video.npz")[f"whole_{tk['take']}"]))
            r = eval_live([full], [fn(tk["f"][fv])], k)
            row = [x for x in csv.DictReader(open(P3_DIR / tk["name"] / "free_summary.csv", encoding="utf-8-sig")) if x["method"] == key][0]
            same = int(row["detected_3s"]) == r["det3"] and int(row["fa_평상시"]) == r["fa_norm"]
            say(f"  {name} {tk['name'][9:15]} 탐지 {r['det3']}/{r['n']} 평상시FA {r['fa_norm']} | 기록 {row['detected_3s']}/{row['arrivals']} {row['fa_평상시']}  {'같음' if same else '다름!'}")
    say("\n방법           기준  | 탐지(3초) 6초 안 리드 중앙값 | 아무도 없을 때 경보(분) | 돌아갈 때 경보(안 셈) | 녹화별 탐지")
    for name, (fv, fn, k, _) in meths.items():
        r = eval_live(tks, [fn(tk["f"][fv]) for tk in tks], k)
        per = [eval_live([tk], [fn(tk["f"][fv])], k) for tk in tks]
        res[name] = {**r, "k": k, "per": [(p["det3"], p["n"]) for p in per]}
        say(f"{name:<13} {k:6.2f} | {r['det3']}/{r['n']}  {r['appr6']}/{r['n']}  {r['lead']:.2f}s | {r['fa_norm']} ({r['h_norm_min']:.1f}) | "
            f"{r.get('al_보임·복귀', 0)} | " + " ".join(f"{a}/{b}" for a, b in res[name]["per"]))
    json.dump(res, open(HERE / "out" / "unseen_eval_hallC.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    (HERE / "out" / "unseen_eval_hallC_log.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
    say("\n저장 out\\unseen_eval_hallC.json")


def main():
    if "--p3" in sys.argv:
        return main_p3()
    open_all = "--open" in sys.argv
    if not open_all and "--v1" not in sys.argv:
        sys.exit("--v1 또는 --open")
    ds = load_all()
    say(f"E·EL {len(ds['E'])}개, P2 첫 노출 {len(ds['P2'][0]['arrivals'])}번, R 녹화 {len(ds['R'])}개(R6 첫 노출 {sum(len(t['fes']) for t in ds['R'])}번)")
    feats(ds)
    meths = methods(open_all)
    res = run(ds, meths)
    report(res)
    if "--extra" in sys.argv:
        tag = "unseen_eval_extra_v1fixed"
        json.dump(res, open(HERE / "out" / f"{tag}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
        (HERE / "out" / f"{tag}_log.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
        say(f"\n저장 out\\{tag}.json (추가 분석: 버그를 고친 v1)")
        return
    ok = check_v1(res)
    tag = "unseen_eval" if open_all else "unseen_eval_v1check"
    json.dump(res, open(HERE / "out" / f"{tag}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    (HERE / "out" / f"{tag}_log.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
    say(f"\n저장 out\\{tag}.json, out\\{tag}_log.txt. v1 재현 {'통과' if ok else '실패(원인 확인 필요)'}")


if __name__ == "__main__":
    main()
