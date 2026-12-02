r"""11/3 실시간 시험 4개(저장소 live_tests/, 영상 없음)를 v1·v2로 다시 돌린다. 시험 전용: 아무것도 학습·선택하지 않는다.
첫 노출 = free_eval.find_arrivals(저장소에 남은 free_video.npz의 진입 영역 신호, 영상 없이), 구간 = free_eval.frame_classes.
평가 = free_eval.evaluate와 같은 규칙(첫 노출 전 3초 안 경보 = 탐지, 접근 = 첫 노출 전 6초, 녹화 처음·끝 30초 제외).
  v1: 저장소 특징 + 저장소 m2_model.joblib(기준 '평상시 12/h' 1.9) + M0 k 18.5 (= 11/3 그대로, free_summary.csv와 같아야 함)
  v2*: features_int(변형 설정) + run_int.py가 7세션 전체로 학습한 모델(out/<변형>/model_all.joblib), 기준은 7겹 겹 밖 점수로 고른 것.
저장소 파일은 읽기만 한다(free_eval.load_video는 npz를 다시 쓰므로 부르지 않고 np.load로 직접 읽는다).
    python live_int.py v2 v2_aug ..."""
import sys
sys.dont_write_bytecode = True
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = Path(__file__).resolve().parents[2] / "recorder"   # 저장소 recorder/ (final/v2/에서 두 단계 위)
LIVE = REPO.parent / "live_tests"
# 11/3 hallA 실시간 시험 4개만 쓴다. live_tests/에는 11/21 P2(hallB) 녹화도 있지만, P2는 v2를 잠근 뒤 한 번만 평가하므로 여기서 열지 않는다.
LIVE_FOLDERS = ["20261102_233655_기본바닥_노이즈X", "20261103_004428_기본바닥__노이즈O",
                "20261103_010029_나무바닥_노이즈X", "20261103_012701_나무바닥_노이즈O"]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
import joblib                 # noqa: E402
import free_eval as FE        # noqa: E402
import m1                     # noqa: E402
from analyze_b import check_pilot_rows   # noqa: E402
from check_pilot import read_frames      # noqa: E402
from features import alarm_indices, from_frames   # noqa: E402
from label_tool import extend_entry      # noqa: E402
import features_int as FI     # noqa: E402

for s in (sys.stdout, sys.stderr):
    s.reconfigure(errors="replace")
VARIANTS = {"v1": {}, "v2": {"refhold": True, "hold": True, "revert": True}, "v2nb8": {"hold": True, "revert": True}}


def comb(s2, z, hold, k2, kh):
    s2 = np.asarray(s2, float)
    a = np.nan_to_num(s2, nan=-np.inf) > k2
    b = (np.nan_to_num(np.asarray(hold, float)) == 1) & (np.nan_to_num(np.asarray(z, float), nan=-np.inf) > kh)
    out = np.where(a | b, 1.0, 0.0)
    out[np.isnan(s2)] = np.nan
    return out


def score(rf, X):
    p = rf.predict_proba(np.nan_to_num(X))[:, 1]
    s = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
    return np.where(np.isnan(X).any(1), np.nan, s)


def load_live():
    out = []
    for d in [LIVE / n for n in LIVE_FOLDERS]:
        meta = json.loads((d / "session.json").read_text(encoding="utf-8"))
        px = meta["regions"]["cell_pixels"]
        rect = extend_entry(meta["regions"]["entry_rect"], FE.ENTRY_BOTTOM)
        z = np.load(d / "free_video.npz")
        assert list(z["rect"]) == list(rect), d.name
        events = check_pilot_rows(d / "events.csv")
        for tk in meta["takes"]:
            name = str(tk["take"])
            cols = read_frames(d / tk["frames_csv"])
            t, lref, lc = from_frames(cols, len(px))
            entry, whole = z[f"entry_{name}"], z[f"whole_{name}"]
            assert len(entry) == len(t)
            arr, _ = FE.find_arrivals(t, entry, whole)
            cls = FE.frame_classes(t, events, name, arr, whole)
            out.append({"folder": d.name, "take": name, "t": t, "lref": lref, "lc": lc, "px": px,
                        "glob": (np.asarray(cols["brightness"], float) / 255.0) ** 2.2, "arrivals": arr, "cls": cls})
    return out


def evaluate(tks, scores, k):
    n = det = early = appr = 0
    leads, fa = [], {"평상시": 0, "교란": 0}
    other = {c: 0 for c in FE.NOT_COUNTED}
    h = 0.0
    for tk, s in zip(tks, scores):
        t, cls = tk["t"], tk["cls"]
        dt = np.diff(t, append=t[-1])
        h += dt[(cls == "평상시") & ~np.isnan(s)].sum() / 3600
        idx = alarm_indices(t, s, k)
        for i in idx:
            if cls[i] in fa:
                fa[cls[i]] += 1
            elif cls[i] in other:
                other[cls[i]] += 1
        ta = t[idx]
        for fe in tk["arrivals"]:
            n += 1
            a = ta[(ta >= t[fe] - FE.APPROACH) & (ta < t[fe])]
            hit = bool(np.any(a >= t[fe] - FE.WINDOW))
            det += hit
            appr += bool(len(a))
            early += bool(np.any(a < t[fe] - FE.WINDOW))
            if len(a):
                leads.append(t[fe] - a[0])
    return {"n": n, "det3": det, "appr6": appr, "early": early, "lead": float(np.median(leads)) if leads else np.nan,
            "fa_norm": fa["평상시"], "h_norm_min": 60 * h, "fa_dist": fa["교란"], **{f"al_{c}": v for c, v in other.items()}}


def main():
    tks = load_live()
    print(f"실시간 시험 {len(tks)}개 녹화, 자동 첫 노출 {sum(len(tk['arrivals']) for tk in tks)}번 "
          f"(폴더별 {[len(tk['arrivals']) for tk in tks]})", flush=True)
    res = {}
    for v in sys.argv[1:]:
        base = v.replace("_aug", "")
        feats = []
        for tk in tks:
            f, fx = FI.run(tk["t"], tk["lref"], tk["lc"], tk["px"], tk["glob"], **VARIANTS[base])
            feats.append((f, fx))
        if v == "v1":
            mdl = joblib.load(REPO / "m2_model.joblib")
            rf, k0, k2, pair = mdl["rf"], FE.M0_K, float(mdl["thresholds"]["평상시 12/h"]), None
        else:
            mdl = joblib.load(HERE / "out" / v / "model_all.joblib")
            rf, k0, k2, pair = mdl["rf"], float(mdl["K0"]), float(mdl["thr_m2"]), mdl["pair_m2h"]
        rf.set_params(n_jobs=1)
        sc = {"M0": [], "M2": [], "M2H": []}
        for (f, fx), tk in zip(feats, tks):
            s2 = score(rf, m1.inputs(f))
            sc["M0"].append(np.asarray(f["z_mean"], float))
            sc["M2"].append(s2)
            sc["M2H"].append(comb(s2, f["z_mean"], f["hold"], *pair) if pair else s2.copy())
        thr = {"M0": k0, "M2": k2, "M2H": 0.5 if pair else k2}
        print(f"\n[{v}] 기준 M0 {k0}, M2 {k2}, M2H 쌍 {pair}; 강제 갱신 {sum(x[1].forced for x in feats)}, "
              f"hold {sum(x[1].holds for x in feats)}, 되돌림 {sum(x[1].n_revert for x in feats)}, REF 붙잡은 프레임 {sum(x[1].n_held for x in feats)}")
        res[v] = {}
        for m in ("M0", "M2", "M2H"):
            r = evaluate(tks, sc[m], thr[m])
            per = [evaluate([tk], [s], thr[m]) for tk, s in zip(tks, sc[m])]
            res[v][m] = {**r, "per_folder": [(tk["folder"], x["det3"], x["n"]) for tk, x in zip(tks, per)]}
            print(f"  {m:<4} 3초 안 탐지 {r['det3']}/{r['n']}, 6초 안 {r['appr6']}/{r['n']}, 일찍(3~6초 전) {r['early']}, 리드 중앙 {r['lead']:.2f}s, "
                  f"평상시 오경보 {r['fa_norm']}회/{r['h_norm_min']:.1f}분, 교란 {r['fa_dist']} | 안 센 경보 "
                  + ", ".join(f"{c} {r['al_' + c]}" for c in FE.NOT_COUNTED)
                  + " | 폴더별 " + ", ".join(f"{a}/{b}" for _, a, b in res[v][m]["per_folder"]), flush=True)
    json.dump(res, open(HERE / "out" / f"live_{'_'.join(sys.argv[1:])}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1,
              default=float)


if __name__ == "__main__":
    main()
