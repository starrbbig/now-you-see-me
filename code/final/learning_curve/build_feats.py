r"""세션 하나의 특징을 features_v2로 만든다(세션마다 따로 프로세스로 돌림).
  orig   원래 녹화 전체(원래 18개 특징이 저장소 features.py와 같은지 확인)
  inject 11/20 inject.py와 같은 가상 접근 시각(같은 씨앗 1·같은 뽑기 순서) 중 g∈G_LIST, 교란 균일, 대조  -> S1·S4
  s2     11/20 busy1.py Exp5(가)와 같은 기준영역 어두워짐(출발 2초 전부터 d% 그대로), d = 0, 0.5, 1, 2%  -> S2
  aug    학습용 합성(이 세션 자료만 씀): R 기준영역 어두워짐, W 지나간 사람 덧입힘(+g초 뒤 가상 접근), D 교란 중 가상 접근
사용: python build_feats.py <세션 번호 0~6>
"""
import sys
sys.dont_write_bytecode = True
import copy
import time
import numpy as np
from common_f4 import (load_takes, labels, donors_for, smooth5, save, CACHE, NAMES, G_LIST, FV, F, E, LUMA)

si = int(sys.argv[1])
STAGES = set(sys.argv[2:]) or {"orig", "inject", "s2", "aug"}
NAME = NAMES[si]
T0 = time.perf_counter()
takes = load_takes()
donors = donors_for(takes)


def el():
    return f"{time.perf_counter() - T0:.0f}s"


def branch_runs(tk, pts, mult_fn):
    """inject.py 방식: 녹화 처음부터 연속으로 돌리다 pts[i]['i0']에서 상태를 복사해 [i0, i1) 구간을 배율을 곱해 돌린다."""
    t, lref, lc = tk["t"], tk["lref"], tk["lc"]
    pts = sorted(pts, key=lambda p: p["i0"])
    fx = FV.FeatureExtractorV2(tk["px"])
    j = 0
    for i in range(len(t)):
        while j < len(pts) and pts[j]["i0"] == i:
            p = pts[j]
            c = copy.deepcopy(fx)
            rows = []
            for k in range(p["i0"], p["i1"]):
                mr, mc = mult_fn(p, k)
                rows.append(c.update(t[k], lref[k] * mr, lc[k] * mc[:, None]))
            p["f"] = FV.rows_to_arrays(rows)
            j += 1
        if j >= len(pts):
            break
        fx.update(t[i], lref[i], lc[i])
    return pts


my = [tk for tk in takes if tk["session"] == NAME]

# ---------------- orig ----------------
orig = []
for tk in (my if "orig" in STAGES else []):
    f, fx = FV.run(tk["t"], tk["lref"], tk["lc"], tk["px"])
    for k in F.FEATURES:
        a, b = np.asarray(tk["f"][k], float), f[k].astype(float)
        if not np.allclose(a, b, rtol=1e-5, atol=1e-6, equal_nan=True):
            print("  !! 특징 다름", tk["take"], k, np.nanmax(np.abs(a - b)))
    orig.append(dict(take=tk["take"], f=f, y=labels(tk, tk["f"])))
if "orig" in STAGES:
    save(orig, CACHE / f"orig_{si}.pkl")
print(NAME, "orig 끝", el(), flush=True)

# ---------------- inject (inject.py 시각 재현) ----------------
rng = np.random.default_rng(1)
G = [0.5, 1, 2, 3, 4, 6, 8, 10, 12, 16, 24]
ALLOWED = {"대기", "빈 장면", "사람 보임", "보임·복귀", "교란"}
N_DON = 2


def window_ok(tk, a, b, allowed):
    t, cls = tk["t"], tk["cls"]
    i0, i1 = np.searchsorted(t, a), np.searchsorted(t, b)
    return i0 >= 0 and i1 <= len(t) and i1 > i0 and all(c in allowed for c in set(cls[i0:i1]))


def ev_type(tk, a):
    t, cls = tk["t"], tk["cls"]
    fes = [float(r["first_exposure_t"]) for r in tk["trials"]]
    c = cls[min(np.searchsorted(t, a), len(t) - 1)]
    return "walker" if any(fe - 3 <= a <= fe + 10 for fe in fes) else ("disturb" if c == "교란" else "other")


inj = []
for tk in takes:
    t, cls = tk["t"], tk["cls"]
    dons = donors[tk["session"]]
    pts = []
    for (a, b, kind) in tk["people"]:
        typ = ev_type(tk, a)
        pick = rng.choice(len(dons), size=N_DON, replace=False)
        for g in G:
            for di in pick:
                d = dons[di]
                T_fe = b + g
                T_s = T_fe - d["walk"]
                if T_s - 0.5 < t[0] + 5 or not window_ok(tk, T_s - 0.5, T_fe, ALLOWED):
                    continue
                pts.append(dict(kind="evt", type=typ, g=g, T_fe=T_fe, T_s=T_s, donor=int(di)))
    dis = t[cls == "교란"]
    if len(dis):
        for T_fe in np.arange(dis[0] + 3, dis[-1], 2.0):
            for di in rng.choice(len(dons), size=N_DON, replace=False):
                d = dons[di]
                T_s = T_fe - d["walk"]
                if T_s - 0.5 < t[0] + 5 or not window_ok(tk, T_s - 0.5, T_fe, {"교란"}):
                    continue
                pts.append(dict(kind="disturb", type="disturb", g=np.nan, T_fe=T_fe, T_s=T_s, donor=int(di)))
    for T_fe in np.arange(t[0] + 40, t[-1], 3.0):
        for di in rng.choice(len(dons), size=N_DON, replace=False):
            d = dons[di]
            T_s = T_fe - d["walk"]
            if not window_ok(tk, T_s - 30, T_fe, {"대기", "빈 장면"}):
                continue
            if any(pa < T_fe and pb > T_s - 30 for pa, pb, _ in tk["people"]):
                continue
            pts.append(dict(kind="control", type="control", g=np.nan, T_fe=T_fe, T_s=T_s, donor=int(di)))
    if tk["session"] != NAME or not pts or "inject" not in STAGES:
        continue
    pts = [p for p in pts if p["kind"] != "evt" or p["g"] in G_LIST]
    for p in pts:
        p["i0"] = int(np.searchsorted(t, p["T_s"] - 0.5))
        p["i1"] = int(np.searchsorted(t, p["T_fe"]))
        p["take"] = tk["take"]

    def mult(p, k, tk=tk, dons=dons):
        d = dons[p["donor"]]
        q = int(np.clip(np.searchsorted(d["tau"], tk["t"][k] - p["T_s"]), 0, len(d["tau"]) - 1))
        return d["mr"][q], d["mc"][q]
    inj += branch_runs(tk, pts, mult)
    print(NAME, tk["take"], "inject", len(pts), el(), flush=True)
if "inject" in STAGES:
    save(inj, CACHE / f"inject_{si}.pkl")

# ---------------- s2 (Exp5 가) ----------------
D_APP = [0.0, 0.005, 0.01, 0.02]
s2 = []
for tk in (my if "s2" in STAGES else []):
    t, lref, lc = tk["t"], tk["lref"], tk["lc"]
    for r in tk["trials"]:
        s_t, fe = float(r["start_t"]), float(r["first_exposure_t"])
        i0, i1 = int(np.searchsorted(t, s_t - 25)), int(np.searchsorted(t, fe + 0.03))
        tw, lr0, lcw = t[i0:i1], lref[i0:i1].astype(float), lc[i0:i1]
        for d in D_APP:
            lr = lr0.copy()
            lr[tw >= s_t - 2] *= (1 - d)
            f, _ = FV.run(tw, lr, lcw, tk["px"])
            s2.append(dict(take=tk["take"], trial=r["trial_no"], d=d, t=tw, s_t=s_t, fe=fe, f=f))
if "s2" in STAGES:
    save(s2, CACHE / f"s2_{si}.pkl")
print(NAME, "s2 끝", len(s2), el(), flush=True)

# ---------------- aug (이 세션 자료만) ----------------
rng = np.random.default_rng(1000 + si)
QUIET = {"대기", "빈 장면"}
OVER_OK = {"대기", "빈 장면", "사람 보임", "보임·복귀"}
W_CAP, D_CAP, W_APP_P = 45, 40, 0.7
dons = donors[NAME]
walkers = []           # 이 세션의 사람 구간 배율(people.csv 구간 a~b, 기준 = a 2.5~0.5초 전 평균)
for tk in my:
    t = tk["t"]
    yc, yr = tk["lc"] @ LUMA, tk["lref"] @ LUMA
    for (a, b, kind) in tk["people"]:
        if not (1.0 <= b - a <= 25.0) or a - 2.5 < t[0] + 1 or b > t[-1]:
            continue
        b0, b1 = np.searchsorted(t, a - 2.5), np.searchsorted(t, a - 0.5)
        i0, i1 = np.searchsorted(t, a - 0.5), np.searchsorted(t, b)
        walkers.append(dict(tau=t[i0:i1] - a, mc=smooth5(yc[i0:i1] / yc[b0:b1].mean(0)),
                            mr=smooth5(yr[i0:i1] / yr[b0:b1].mean()), L=b - a, kind=kind))
print(NAME, "사람 구간 기증", len(walkers), "접근 기증", len(dons), flush=True)


def ramp(tt, a, L, w=0.3):
    return np.clip(np.minimum((tt - a) / w, (a + L + w - tt) / w), 0, 1)


aug = []
w_all, d_all = [], []
for tk in my:
    t, cls = tk["t"], tk["cls"]
    y0 = labels(tk, tk["f"])
    pts = []
    if t[-1] - t[0] < 60:
        aug.append((tk, pts))
        continue
    # R: 기준영역 d% 어두워짐(0.3초 경사), 길이 3~25초, 끝난 뒤 12초까지 본다. 라벨은 원래 그대로.
    starts = [("R_trial", rng.uniform(float(r["start_t"]) - 10, float(r["first_exposure_t"]) - 0.5)) for r in tk["trials"]]
    starts += [("R_rand", x) for x in rng.uniform(t[0] + 10, t[-1] - 5, size=int((t[-1] - t[0]) / 45))]
    for kind, Tr in starts:
        L, d = rng.uniform(3, 25), rng.uniform(0.003, 0.02)
        if Tr - 0.1 < t[0] + 10:
            continue
        i0, i1 = int(np.searchsorted(t, Tr - 0.1)), int(np.searchsorted(t, Tr + L + 0.3 + 12))
        if i1 - i0 < 30:
            continue
        pts.append(dict(kind=kind, i0=i0, i1=i1, Tr=Tr, L=L, d=d, y=y0[i0:i1].copy()))
    # W: 조용한 때 지나간 사람 구간을 덧입힘 -> (70%) g초 뒤 가상 접근(라벨 6-2), (30%) 덧입힘만(뒤 15초 라벨 0)
    for Tw in np.arange(t[0] + 13, t[-1] - 20, 4.0) + rng.uniform(0, 4):
        w = walkers[rng.integers(len(walkers))]
        app = rng.random() < W_APP_P
        g = rng.uniform(0.5, 10)
        dn = int(rng.integers(len(dons)))
        if app:
            T_fe = Tw + w["L"] + g
            T_s = T_fe - dons[dn]["walk"]
            end = T_fe
        else:
            T_fe = T_s = np.nan
            end = Tw + w["L"] + 15
        post = Tw + w["L"] + 0.5
        if not window_ok(tk, Tw - 3, post, OVER_OK) or not window_ok(tk, post, end, QUIET):
            continue
        if any(pa < end and pb > post for pa, pb, _ in tk["people"]):
            continue
        i0, i1 = int(np.searchsorted(t, Tw - 0.5)), int(np.searchsorted(t, end))
        tt = t[i0:i1]
        y = y0[i0:i1].copy()
        y[(tt >= Tw - 0.5) & (tt <= post)] = -1
        if app:
            y[(tt >= T_s) & (tt < T_fe - 1)] = -1
            y[(tt >= T_fe - 1) & (tt < T_fe)] = 1
        w_all.append(dict(kind="W" if app else "Wn", take=tk["take"], i0=i0, i1=i1, T0=Tw, w=w, g=g, T_s=T_s, T_fe=T_fe, donor=dn, y=y))
    # D: 교란 중 가상 접근(라벨 6-2)
    dis = t[cls == "교란"]
    if len(dis):
        for T_fe in np.arange(dis[0] + 3, dis[-1], 3.0) + rng.uniform(0, 3):
            dn = int(rng.integers(len(dons)))
            T_s = T_fe - dons[dn]["walk"]
            if T_s - 0.5 < t[0] + 5 or not window_ok(tk, T_s - 0.5, T_fe, {"교란"}):
                continue
            i0, i1 = int(np.searchsorted(t, T_s - 0.5)), int(np.searchsorted(t, T_fe))
            tt = t[i0:i1]
            y = y0[i0:i1].copy()
            y[(tt >= T_s) & (tt < T_fe - 1)] = -1
            y[(tt >= T_fe - 1) & (tt < T_fe)] = 1
            d_all.append(dict(kind="D", take=tk["take"], i0=i0, i1=i1, T_s=T_s, T_fe=T_fe, donor=dn, y=y))
    for p in pts:
        p["take"] = tk["take"]
    aug.append((tk, pts))
# W·D는 세션마다 상한(무작위로 고름)
w_keep = set(rng.choice(len(w_all), size=min(W_CAP, len(w_all)), replace=False).tolist()) if w_all else set()
d_keep = set(rng.choice(len(d_all), size=min(D_CAP, len(d_all)), replace=False).tolist()) if d_all else set()
w_sel = [p for i, p in enumerate(w_all) if i in w_keep]
d_sel = [p for i, p in enumerate(d_all) if i in d_keep]


res = []
for tk, pts in aug:
    t = tk["t"]
    pts = pts + [p for p in w_sel + d_sel if p["take"] == tk["take"]]
    if not pts:
        continue

    def mult(p, k, tk=tk):
        tt = tk["t"][k]
        mr, mc = 1.0, np.ones(16)
        if p["kind"].startswith("R"):
            mr = 1 - p["d"] * float(ramp(tt, p["Tr"], p["L"]))
        if p["kind"] in ("W", "Wn"):
            w = p["w"]
            if p["T0"] - 0.5 <= tt < p["T0"] + w["L"]:
                q = int(np.clip(np.searchsorted(w["tau"], tt - p["T0"]), 0, len(w["tau"]) - 1))
                mr, mc = mr * w["mr"][q], mc * w["mc"][q]
        if p["kind"] in ("W", "D") and p["T_s"] - 0.5 <= tt < p["T_fe"]:
            d = dons[p["donor"]]
            q = int(np.clip(np.searchsorted(d["tau"], tt - p["T_s"]), 0, len(d["tau"]) - 1))
            mr, mc = mr * d["mr"][q], mc * d["mc"][q]
        return mr, mc
    branch_runs(tk, pts, mult)
    for p in pts:
        res.append(dict(kind=p["kind"], take=tk["take"], f=p["f"], y=p["y"],
                        g=p.get("g", np.nan), d=p.get("d", np.nan)))
    print(NAME, tk["take"], "aug", {k: sum(p["kind"] == k for p in pts) for k in ("R_trial", "R_rand", "W", "Wn", "D")}, el(), flush=True)
save(res, CACHE / f"aug_{si}.pkl")
print(NAME, "aug 끝", el(), flush=True)
