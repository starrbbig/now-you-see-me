"""시뮬레이션 2 보충: (1) 더 느린 흘림 0.05·0.1·0.2 px/s, (2) 5 px/s(약 9 cm/s)로 오다가 첫 노출 Δ초 전에 멈춤.
추출과 분석을 한 번에. python extract2.py <세션>  -> res/<세션>_2.pkl (scratchpad만)"""
import pickle, sys, time
import numpy as np
import joblib

from common import OUT, PRE, segments, session_info, take_frames
from roi_tools import Regions
from extract import Shifter, luma_crop, VideoReader, drift_offsets
import analyze as A
import m2 as M2mod

SLOW = [0.05, 0.1, 0.2]
STOP_V, STOPS = 5.0, [1, 2, 3, 5, 8, 12]


def main():
    name = sys.argv[1]
    s, meta, rows, events, people = session_info(name)
    reg = Regions.from_dict(meta["regions"])
    sh = Shifter(reg)
    px = reg.cell_pixels.tolist()
    o = joblib.load(OUT / "res" / f"loso_{name}.joblib")
    A.M2L = M2mod.M2Model(o["rf"], o)
    A.THR["M2L"] = o["thr"]
    takes = {str(tk["take"]): tk for tk in meta["takes"]}
    tcols = {k: take_frames(s, tk)["t_perf"] for k, tk in takes.items()}
    cls_take = {k: A.E.frame_classes(s, k, tcols[k], events, rows, people) for k in takes}
    readers = {k: VideoReader(s, tk) for k, tk in takes.items()}
    res, t0 = [], time.perf_counter()
    for kind, take, row, i0, i1 in sorted(segments(name), key=lambda x: (x[1], x[3])):
        t = tcols[take][i0:i1]
        N = len(t)
        fe = float(row["first_exposure_t"]) if kind == "trial" else float(t[0] + PRE)
        st = float(row["start_t"]) if kind == "trial" else np.nan
        prof = {"F0_0": np.zeros(N)}
        for v in SLOW:
            prof[f"DY{v}"] = v * (t - fe)
        for d in STOPS:
            prof[f"STOP{d}"] = np.minimum(0.0, STOP_V * (t - (fe - d)))
        roi = {k: np.empty((N, 16)) for k in prof}
        ref = {k: np.empty(N) for k in prof}
        for j in range(N):
            Y = luma_crop(readers[take].read(i0 + j))
            cache = {}
            for k, off in prof.items():
                n = int(np.floor(off[j]))
                w = off[j] - n
                for m in (n, n + 1):
                    if m not in cache:
                        cache[m] = sh.means(Y, 0, m)[:2]
                roi[k][j] = (1 - w) * cache[n][0] + w * cache[n + 1][0]
                ref[k][j] = (1 - w) * cache[n][1] + w * cache[n + 1][1]
        cw = cls_take[take][i0:i1]
        r = {"kind": kind, "trial_no": row["trial_no"] if row else None, "var": {}, "diag": {}}
        r["secs_wait"] = float(np.sum(np.diff(t, append=t[-1])[(t >= t[0] + A.WARM) & (t < st) & (cw == "대기")])) \
            if kind == "trial" else float(t[-1] - t[0] - A.WARM)
        for k in prof:
            f = A.feats_from_luma(t, roi[k], ref[k], px)
            r["var"][k] = A.judge(t, A.scores(f), fe, st, cw, kind)
            if kind == "trial":
                pre = (t >= fe - 3) & (t < fe)
                j5 = int(np.searchsorted(t, fe - 0.5))
                r["diag"][k] = {"sigma_at": float(f["sigma_mean"][j5]), "drop_at": float(f["drop_mean"][j5]),
                                "zmax_pre": float(np.nanmax(f["z_mean"][pre])), "frozen_at": float(f["frozen"][j5])}
        res.append(r)
        print(f"  {kind} {r['trial_no'] or i0} ({time.perf_counter() - t0:.0f}s)", flush=True)
    pickle.dump(res, open(OUT / "res" / f"{name}_2.pkl", "wb"))
    print("끝", time.perf_counter() - t0)


if __name__ == "__main__":
    main()
