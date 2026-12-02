"""dir_auc.py (12/2, 사후 분석) 학습 데이터 7세션만: 다가오는 그림자([fe-1, fe)) 대 멀어지는 그림자(걷는 사람이 사라진 뒤 [e+0.5, e+5)) 를 특징별로 얼마나 가르나(AUC).
N1·N2·hallD는 읽지 않는다. 후보 특징은 모두 인과적(과거 1초 창)."""
import sys, importlib.util
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
V2 = Path(__file__).resolve().parent; sys.path.insert(0, str(V2.parents[1] / "recorder")); sys.path.insert(0, str(V2)); sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("rv", V2 / "run_v2dir.py"); rv = importlib.util.module_from_spec(spec); spec.loader.exec_module(rv)
import features_int as FI, build_raw, features as F
W = 30   # 1초 = 30프레임

def slope(a):
    """최근 W프레임 OLS 기울기(초당), 인과적."""
    a = np.asarray(a, float); out = np.full(len(a), np.nan); x = (np.arange(W) - (W - 1) / 2) / 30.0; den = (x * x).sum()
    for i in range(W - 1, len(a)):
        seg = a[i - W + 1:i + 1]
        if not np.isnan(seg).any(): out[i] = (seg * x).sum() / den
    return out

rows = {"pos": [], "rec": []}; ev = {"pos": [], "rec": []}
for tk in build_raw.load_raw():
    t = tk["t"]; fx = FI.FeatureExtractorInt(tk["px"], hold=True, revert=True)
    feats, zcs = [], []
    for i in range(len(t)):
        f = fx.update(t[i], tk["lref"][i], tk["lc"][i], tk["glob"][i]); feats.append(f)
        zcs.append(np.full(16, np.nan) if fx.z_cells is None else np.array(fx.z_cells, float))
    zc = np.array(zcs); col = np.arange(16) % 4
    get = lambda k: np.array([f[k] for f in feats], float)
    nd = np.nansum(zc > F.DARK_K, 1).astype(float); nd[np.isnan(zc).all(1)] = np.nan
    front = np.where((zc > F.DARK_K).any(1), np.nanmax(np.where(zc > F.DARK_K, col, -1), 1), 0).astype(float); front[np.isnan(zc).all(1)] = np.nan
    z0 = np.nanmean(np.where(col == 0, zc, np.nan), 1); z3 = np.nanmean(np.where(col == 3, zc, np.nan), 1)
    C = {"z_mean(참고)": get("z_mean"), "rate_mean(0.3초, 기존)": get("rate_mean"),
         "dir_dcol(v2dir)": get("dir_dcol"), "dir_rate_cf(v2dir)": get("dir_rate_cf"), "dir_first(v2dir)": get("dir_first"),
         "면적 추세(어두운 칸 수 1초 기울기)": slope(nd), "앞머리 추세(가장 먼 어두운 열 1초 기울기)": slope(front),
         "모퉁이 열 z 1초 기울기": slope(z0), "반대쪽 열 z 1초 기울기": slope(z3), "모퉁이-반대쪽 1초 기울기 차": slope(z0) - slope(z3),
         "격자 평균 z 1초 기울기": slope(get("z_mean"))}
    ppl = [(float(a), float(b)) for a, b, *_ in tk["people"]]
    fes = [float(r["first_exposure_t"]) for r in tk["trials"]]
    for fe in fes:
        own = [(a, b) for a, b in ppl if a - 1 <= fe < b or fe - 1 <= a < fe + 2]
        if not own: continue
        e = max(b for a, b in own)
        mp = (t >= fe - 1) & (t < fe)
        mr = (t >= e + 0.5) & (t < e + 5)
        for g in fes:
            if g != fe: mr &= ~((t >= g - 6) & (t < g + 10))
        for a, b in ppl:
            if (a, b) not in own: mr &= ~((t >= a - 1) & (t < b + 1))
        for nm, m in (("pos", mp), ("rec", mr)):
            if m.sum() < 5: continue
            v = {k: c[m] for k, c in C.items()}
            rows[nm].append(v); ev[nm].append({k: np.nanmean(x) for k, x in v.items()})
keys = list(rows["pos"][0].keys())
cat = lambda nm, k: np.concatenate([r[k] for r in rows[nm]])
zp, zr = cat("pos", "z_mean(참고)"), cat("rec", "z_mean(참고)")
lo, hi = np.nanpercentile(zr, 25), np.nanpercentile(zr, 95)
print(f"사건: 다가옴 {len(ev['pos'])}, 멀어짐 {len(ev['rec'])}. 프레임: {len(zp)} / {len(zr)}. z_mean 중앙값 다가옴 {np.nanmedian(zp):.1f}, 멀어짐 {np.nanmedian(zr):.1f}")
print(f"진하기를 맞춘 비교: z_mean이 멀어짐의 25~95백분위({lo:.1f}~{hi:.1f}) 안인 프레임만")
print(f"{'특징':<34} {'AUC 프레임':>10} {'AUC 사건':>9} {'AUC 진하기 맞춤':>14}   (0.5 = 못 가름, 1 = 완벽, 0.5보다 작으면 반대 방향)")
for k in keys:
    p, r = cat("pos", k), cat("rec", k)
    ok_p, ok_r = ~np.isnan(p), ~np.isnan(r)
    auc = roc_auc_score(np.r_[np.ones(ok_p.sum()), np.zeros(ok_r.sum())], np.r_[p[ok_p], r[ok_r]])
    ep = np.array([e[k] for e in ev["pos"]]); er = np.array([e[k] for e in ev["rec"]])
    ea = roc_auc_score(np.r_[np.ones((~np.isnan(ep)).sum()), np.zeros((~np.isnan(er)).sum())], np.r_[ep[~np.isnan(ep)], er[~np.isnan(er)]])
    bp = ok_p & (zp >= lo) & (zp <= hi); br = ok_r & (zr >= lo) & (zr <= hi)
    ba = roc_auc_score(np.r_[np.ones(bp.sum()), np.zeros(br.sum())], np.r_[p[bp], r[br]]) if bp.sum() > 20 and br.sum() > 20 else np.nan
    print(f"{k:<34} {auc:>10.3f} {ea:>9.3f} {ba:>14.3f}   (맞춤 프레임 {bp.sum()}/{br.sum()})")

# 출력은 out/dir_auc_log.txt에 저장한다: python dir_auc.py > out/dir_auc_log.txt
