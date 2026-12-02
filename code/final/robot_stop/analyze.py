"""시뮬레이션 2 분석: 옮긴 ROI로 뽑은 칸 밝기 -> features.FeatureExtractor -> 고정 M0·M1·M2 -> 경보 규칙.

    python analyze.py <세션 이름>      결과: res/<세션>.pkl
고정 기준: M0 z_mean > 18.5, M1 로그 오즈 > 4.2, M2 logit(p) > 1.9 (평상시 12/h, m1_model.json·m2_model.joblib·live_detect.py:235)
경보: 3프레임 연속, 3초 재경보 금지(features.alarm_indices). 탐지 = 첫 노출 전 3초 안 경보. 리드 = 출발~첫 노출 사이 첫 경보부터 첫 노출까지.
"""
import pickle, sys, time
import numpy as np

from common import OUT, E, session_info, read_frames
from features import FeatureExtractor, FEATURES, alarm_indices, from_frames, run
import m1 as M1mod
import m2 as M2mod

THR = {"M0": 18.5, "M1": 4.2, "M2": 1.9}
WARM = 5.0          # 창을 새로 시작했을 때 기준선이 다 찰 때까지(초)는 오경보를 세지 않는다
M1M, M2M = M1mod.M1Model.load(), M2mod.M2Model.load()


def feats_from_luma(t, roi, ref, px):
    fx = FeatureExtractor(px)
    lc = np.repeat(roi.astype(float)[:, :, None], 3, 2)
    lr = np.repeat(ref.astype(float)[:, None], 3, 1)
    rows = [fx.update(t[i], lr[i], lc[i]) for i in range(len(t))]
    return {k: np.array([r[k] for r in rows], float) for k in FEATURES}


M2L = None          # 시험 세션을 뺀 6세션 M2(loso_models.py)와 그 겹 기준


def scores(f):
    out = {"M0": f["z_mean"], "M1": M1M.score(f), "M2": M2M.score(f)}
    if M2L is not None:
        out["M2L"] = M2L.score(f)
    return out


def judge(t, sc, fe, st, cls_win, kind):
    """경보 -> 탐지·리드·오경보."""
    out = {}
    for m, s in sc.items():
        idx = alarm_indices(t, s, THR[m])
        ta = t[idx]
        if kind == "trial":
            a = ta[(ta >= st) & (ta < fe)]
            out[m] = {"det": bool(np.any((ta >= fe - 3) & (ta < fe))), "lead": float(fe - a[0]) if len(a) else np.nan,
                      "early": bool(np.any(a < fe - 3)),
                      "fa": int(np.sum((ta >= t[0] + WARM) & (ta < st) & (cls_win[idx] == "대기")))}
        else:
            out[m] = {"fa": int(np.sum(ta >= t[0] + WARM))}
    return out


def main():
    global M2L
    name = sys.argv[1]
    t0 = time.perf_counter()
    lp = OUT / "res" / f"loso_{name}.joblib"
    if lp.exists():
        import joblib
        o = joblib.load(lp)
        M2L = M2mod.M2Model(o["rf"], o)
        THR["M2L"] = o["thr"]
        print("LOSO M2 기준", o["thr"])
    d = pickle.load(open(OUT / "cache" / f"{name}.pkl", "rb"))
    px = d["cell_pixels"]
    s, meta, rows, events, people = session_info(name)
    takes = {str(tk["take"]): tk for tk in meta["takes"]}
    full = {}
    for take in {sg["take"] for sg in d["segs"]}:
        cols = read_frames(s / takes[take]["frames_csv"])
        t, lref, lcells = from_frames(cols, len(px))
        f, _ = run(t, lref, lcells, px)
        cls = E.frame_classes(s, take, t, events, rows, people)
        full[take] = (t, lref, lcells, f, scores(f), cls)
    res = []
    for sg in d["segs"]:
        take, i0, i1 = sg["take"], sg["i0"], sg["i1"]
        tf, lref, lcells, ff, scf, cls = full[take]
        t = tf[i0:i1]
        cw = cls[i0:i1]
        fe, st = sg["fe"], sg["start"]
        r = {k: sg[k] for k in ("kind", "take", "i0", "i1", "fe", "start", "trial_no")}
        r["secs_neg"] = (min(st, t[-1]) - (t[0] + WARM)) if sg["kind"] == "trial" else (t[-1] - t[0] - WARM)
        r["secs_wait"] = float(np.sum(np.diff(t, append=t[-1])[(t >= t[0] + WARM) & (t < st) & (cw == "대기")])) \
            if sg["kind"] == "trial" else r["secs_neg"]
        # (a) 원래 frames.csv, 녹화 전체를 처음부터(평가와 같은 방식)
        if sg["kind"] == "trial":
            out = {}
            for m, sfull in scf.items():
                idx = alarm_indices(tf, sfull, THR[m])
                ta = tf[idx]
                a = ta[(ta >= st) & (ta < fe)]
                out[m] = {"det": bool(np.any((ta >= fe - 3) & (ta < fe))), "lead": float(fe - a[0]) if len(a) else np.nan}
            r["csv_full"] = out
        # (b) frames.csv를 창만 잘라 새로 시작
        fb = feats_from_luma(t, lcells[i0:i1] @ M1mod.LUMA, lref[i0:i1] @ M1mod.LUMA, px)
        r["csv_win"] = judge(t, scores(fb), fe, st, cw, sg["kind"])
        # 영상에서 다시 뽑은 값(ROI 이동별)
        r["var"] = {}
        for nm in sg["roi"]:
            f = feats_from_luma(t, sg["roi"][nm], sg["ref"][nm], px)
            r["var"][nm] = judge(t, scores(f), fe, st, cw, sg["kind"])
            if nm == "F0_0" and sg["kind"] == "trial":
                j = int(np.searchsorted(t, fe - 0.5))
                r["depth_video"] = float(f["drop_mean"][j])
                r["sigma_video"] = float(np.nanmedian(f["sigma_mean"][(t > t[0] + WARM) & (t < st)]))
                r["depth_csv"] = float(fb["drop_mean"][j])
                r["sigma_csv"] = float(np.nanmedian(fb["sigma_mean"][(t > t[0] + WARM) & (t < st)]))
                # 프레임 대응 확인: 격자 평균 비의 프레임 간 차이 상관을 -3~3 프레임 어긋남에서
                w = np.asarray(px, float) / np.sum(px)
                rv = (sg["roi"][nm] @ w) / sg["ref"][nm]
                rc = ((lcells[i0:i1] @ M1mod.LUMA) @ w) / (lref[i0:i1] @ M1mod.LUMA)
                dv, dc = np.diff(rv), np.diff(rc)
                cc = {lag: float(np.corrcoef(dv[max(0, lag):len(dv) + min(0, lag)], dc[max(0, -lag):len(dc) + min(0, -lag)])[0, 1])
                      for lag in range(-3, 4)}
                r["lagcorr"] = cc
                r["bias"] = float(np.median(rv / rc - 1))
                r["resid_sd"] = float(np.std(rv / rc - 1))
        # 조용한 프레임: ROI(+기준영역) 이동만으로 밝기가 얼마나 바뀌나
        if sg["kind"] == "trial" and len(sg["quiet_idx"]):
            st_out = {}
            r0 = sg["static_roi"][(0, 0)].mean(0)
            f0 = sg["static_ref"][(0, 0)].mean()
            w = np.asarray(px, float) / np.sum(px)
            for o, v in sg["static_roi"].items():
                c = v.mean(0)
                fr = sg["static_ref"][o].mean()
                st_out[o] = {"grid_both": (c @ w / fr) / (r0 @ w / f0) - 1,      # ROI·기준영역 같이 이동
                             "grid_roi": (c @ w / f0) / (r0 @ w / f0) - 1,       # ROI만 이동
                             "cells_both": (c / fr) / (r0 / f0) - 1}             # 칸별
            # 같은 조용한 구간의 프레임 간 흔들림(0 이동): 0.2초 평균 비의 표준편차
            q = sg["static_roi"][(0, 0)] @ w / sg["static_ref"][(0, 0)]
            st_out["noise_sd"] = float(np.std(q / q.mean() - 1))
            r["static"] = st_out
        res.append(r)
        print(f"  {sg['kind']} {sg['trial_no'] or i0} ({time.perf_counter() - t0:.0f}s)", flush=True)
    (OUT / "res").mkdir(exist_ok=True)
    pickle.dump(res, open(OUT / "res" / f"{name}.pkl", "wb"))
    print("끝", time.perf_counter() - t0)


if __name__ == "__main__":
    main()
