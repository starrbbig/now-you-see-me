"""멈춘 순간 기준선을 지우고(새 FeatureExtractor) 다시 시작하면 몇 초 뒤부터 되나. cache의 0 px(F0_0) 값을
첫 노출 Δ초 전부터 잘라 새로 시작 = '멈춤과 동시에 리셋, Δ초 뒤 사람 노출'. 대기 조각도 같은 길이로 잘라 오경보를 셈(처음부터 셈)."""
import pickle
import numpy as np
import joblib
from common import OUT, SESSIONS
import analyze as A
import m2 as M2mod

DS = [2.5, 3, 4, 5, 6, 8]
tot = {d: {m: [0, [], 0] for m in ["M0", "M1", "M2", "M2L"]} for d in DS}
ntr, negs = 0, 0.0
for n in SESSIONS:
    o = joblib.load(OUT / "res" / f"loso_{n}.joblib")
    A.M2L = M2mod.M2Model(o["rf"], o)
    A.THR["M2L"] = o["thr"]
    d = pickle.load(open(OUT / "cache" / f"{n}.pkl", "rb"))
    for sg in d["segs"]:
        t, fe = sg["t"], sg["fe"]
        if sg["kind"] == "trial":
            ntr += 1
        for D in DS:
            sel = t >= fe - D
            tt = t[sel]
            f = A.feats_from_luma(tt, sg["roi"]["F0_0"][sel], sg["ref"]["F0_0"][sel], d["cell_pixels"])
            sc = A.scores(f)
            for m, s in sc.items():
                ta = tt[A.alarm_indices(tt, s, A.THR[m])]
                if sg["kind"] == "trial":
                    st = sg["start"]
                    tot[D][m][0] += int(np.any((ta >= fe - 3) & (ta < fe)))
                    a = ta[(ta >= st) & (ta < fe)]
                    if len(a):
                        tot[D][m][1].append(fe - a[0])
                    tot[D][m][2] += int(np.sum(ta < min(st, fe - 3)))   # 출발 전(사람 없음) 경보
                else:
                    tot[D][m][2] += len(ta)
        if sg["kind"] == "neg":
            negs += 1
print(f"시행 {ntr}, 대기 조각 {int(negs)}개(조각마다 Δ+2초를 새로 시작해 셈)")
for D in DS:
    print(f"  리셋 후 {D:4.1f}s에 노출: " + "  ".join(
        f"{m} {v[0]:2d}/{ntr} {np.median(v[1]) if v[1] else float('nan'):4.2f}s FA{v[2]}" for m, v in tot[D].items()))
