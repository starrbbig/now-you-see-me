r"""통합 파이프라인 평가: 변형 하나(특징 추출기 설정, 증강 여부)로 E0·S1·S2·S3·S4·3상태를 같은 틀(f1_robust/run_variant.py)에서 잰다.
    python run_int.py <v1|v2|v2nb8|...> [--aug]
저장소·C:\shadow_data는 읽기만(바이트코드 끔). 원자료 = cache/raw.pkl(build_raw.py가 C:\shadow_data 7세션 19녹화에서 만듦: frames 값·화면 전체 밝기·구간·시행·사람 구간).
기준 고르기(같은 오경보 수준 = 평상시(대기+빈 장면) 시간당 12회 이하인 가장 낮은 기준, m1.pick):
  M0  E0는 세션 하나씩 빼기(시험 세션 뺀 6세션으로 k). 주입 시험(S1·S2·S4)·S3·3상태·실시간 시험은 7세션 전체로 고른 k 하나(기존 18.5와 같은 방법).
  M2  겹 안 겹 세션 하나씩 빼기(m2.nested_loso와 같은 방법; 쌍 캐시로 안쪽 모델 21개). 변형마다 다시 학습·다시 고름.
  M2H 경보 = M2 > k2 또는 (hold=1 그리고 z_mean > kh). (k2, kh)는 겹마다 안쪽 겹 밖 점수에서 평상시 12/h 이하 쌍 중 3초 탐지 최대(F3 s3_or.pick_pair).
  '맞춤' = 7겹 시험 점수를 합쳐 고른 기준 하나(시험 자료로 고르므로 비교 전용).
--aug: F4 V3와 같은 증강(R 기준영역 0.3~2% 어둡게, W 지나간 사람 덧입힘 + g초 뒤 가상 접근)을 그 변형의 추출기로 다시 만들어 학습 세션 것만 학습에 넣는다.
       F4 build_feats.py와 같은 씨앗·같은 뽑기 순서(D는 뽑기만 하고 계산 안 함). 화면 전체 밝기 배율(refhold용)도 같이 곱한다.
"""
import sys
sys.dont_write_bytecode = True
import copy
import csv
import json
import pickle
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = Path(__file__).resolve().parents[2] / "recorder"   # 저장소 recorder/ (final/v2/에서 두 단계 위)
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
import eval_m0 as E          # noqa: E402
import features as F         # noqa: E402
import m1                    # noqa: E402
import m2                    # noqa: E402
import features_int as FI    # noqa: E402

for s in (sys.stdout, sys.stderr):
    s.reconfigure(errors="replace")

VARIANTS = {"v1": {}, "v2": {"refhold": True, "hold": True, "revert": True}, "v2nb8": {"hold": True, "revert": True},
            "bB": {"revert": True}, "a2": {"hold": True}, "b8": {"refhold": True}}
NAME = sys.argv[1]
CFG = VARIANTS[NAME]
AUG = "--aug" in sys.argv
TAG = NAME + ("_aug" if AUG else "")
OUT = HERE / "out" / TAG
OUT.mkdir(parents=True, exist_ok=True)
CACHE = HERE / "cache"
CACHE.mkdir(exist_ok=True)
T0 = time.perf_counter()
TARGET = 12
LUMA = F.LUMA
A_REF = 100 * 127 / (1280 * 720)          # REF 넓이 / 화면 넓이(F2와 같음): REF가 d% 어두워지면 화면 전체는 d·A_REF
LOG = open(OUT / "log.txt", "w", encoding="utf-8")
K2 = np.round(np.arange(-3.0, 10.01, 0.1), 2)
KH = [6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 30.0, 40.0, 60.0, 80.0, 120.0, np.inf]


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


def el():
    return f"({time.perf_counter() - T0:.0f}s)"


def fit_rf(X, y):
    from sklearn.ensemble import RandomForestClassifier
    ok = ~np.isnan(X).any(1)
    return RandomForestClassifier(n_estimators=m2.TREES, min_samples_leaf=m2.LEAF, class_weight="balanced_subsample",
                                  n_jobs=1, random_state=0).fit(X[ok], y[ok])


def smooth5(a):
    k = np.ones(5) / 5
    if a.ndim == 1:
        return np.convolve(np.pad(a, 2, mode="edge"), k, "valid")
    return np.stack([np.convolve(np.pad(a[:, c], 2, mode="edge"), k, "valid") for c in range(a.shape[1])], 1)


def labels_y(tk, X):
    t = tk["t"]
    y = np.full(len(t), -1)
    y[np.isin(tk["cls"], E.NEGATIVE)] = 0
    for r in tk["trials"]:
        fe = float(r["first_exposure_t"])
        y[(t >= fe - m1.POS) & (t < fe)] = 1
    y[np.isnan(X).any(1)] = -1
    return y


def comb(s2, z, hold, k2, kh):
    s2 = np.asarray(s2, float)
    a = np.nan_to_num(s2, nan=-np.inf) > k2
    b = (np.nan_to_num(np.asarray(hold, float)) == 1) & (np.nan_to_num(np.asarray(z, float), nan=-np.inf) > kh)
    out = np.where(a | b, 1.0, 0.0)
    out[np.isnan(s2)] = np.nan
    return out


def dfor(tks, scores):
    return [(tk["session"], tk["t"], {"s": sc}, tk["cls"], tk["trials"]) for tk, sc in zip(tks, scores)]


def summ(r):
    hn = r["h_대기"] + r["h_빈 장면"]
    n = int(r["fa_대기"] + r["fa_빈 장면"])
    leads = r.get("leads") or []
    return {"det": int(r["detected_3s"]), "trials": int(r["trials"]), "lead": float(np.median(leads)) if leads else np.nan,
            "fa_norm": n, "fa_norm_h": n / hn, "fa_dist": int(r["fa_교란"]), "fa_dist_h": r["fa_교란"] / r["h_교란"],
            "early": int(r["early_alarm"]), "lamp": int(r["alarm_lamp"]), "seen": int(r["alarm_seen"])}


def fmt(s):
    return (f"탐지 {s['det']}/{s['trials']}  리드 {s['lead']:.2f}s  평상시 {s['fa_norm']} ({s['fa_norm_h']:.1f}/h)  "
            f"교란 {s['fa_dist']} ({s['fa_dist_h']:.0f}/h)  이른 {s['early']}  [조명바꿈 {s['lamp']}, 사람보임 {s['seen']}]")


say(f"변형 {TAG} {CFG}")
import build_raw  # noqa: E402
takes = build_raw.load_raw()
for tk in takes:
    for k in ("base_f", "base_sc", "base_thr", "allrows", "patches"):
        tk.pop(k, None)
names = list(dict.fromkeys(tk["session"] for tk in takes))
idx_of = {n: [i for i, tk in enumerate(takes) if tk["session"] == n] for n in names}

# ---------------- 1. 연속 특징 ----------------
fp = CACHE / f"feat_{NAME}.pkl"
if fp.exists():
    fc = pickle.load(open(fp, "rb"))
else:
    fc = []
    for tk in takes:
        f, fx = FI.run(tk["t"], tk["lref"], tk["lc"], tk["px"], tk["glob"], **CFG)
        fc.append({"f": f, "forced": fx.forced, "holds": fx.holds, "n_revert": fx.n_revert, "n_held": fx.n_held})
    pickle.dump(fc, open(fp, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
for tk, c in zip(takes, fc):
    tk["f"] = c["f"]
    tk["X"] = m1.inputs(c["f"])
    tk["y"] = labels_y(tk, tk["X"])
say(f"특징 끝 {el()}: 강제 갱신 {sum(c['forced'] for c in fc)}, hold {sum(c['holds'] for c in fc)}, 되돌림 {sum(c['n_revert'] for c in fc)}, "
    f"REF 붙잡은 프레임 {sum(c['n_held'] for c in fc)}")
# 구간별 hold·held·armed 시간 비율
for key in ("hold", "held", "armed"):
    parts = []
    for c in ("대기", "빈 장면", "교란", "접근", "보임·복귀", "스윕"):
        num = sum(float(np.nansum(tk["f"][key][tk["cls"] == c])) for tk in takes)
        den = sum(int(np.sum(tk["cls"] == c)) for tk in takes)
        parts.append(f"{c} {100 * num / max(den, 1):.1f}%")
    say(f"  {key} 시간 비율: " + ", ".join(parts))

# ---------------- 2. M0 기준 ----------------
sc0 = [np.asarray(tk["f"]["z_mean"], float) for tk in takes]
res0 = E.evaluate(dfor(takes, sc0), ks=m1.GRID["z_mean"], scores={"s": "s"})
K0 = float(m1.pick(res0, TARGET, "평상시"))
K0L = {}
for test in names:
    tr = [i for i in range(len(takes)) if takes[i]["session"] != test]
    r = E.evaluate(dfor([takes[i] for i in tr], [sc0[i] for i in tr]), ks=m1.GRID["z_mean"], scores={"s": "s"})
    K0L[test] = float(m1.pick(r, TARGET, "평상시"))
say(f"M0 k(7세션) = {K0}, LOSO k = {K0L} {el()}")

# ---------------- 3. 증강(선택) ----------------
donors = {}
for tk in takes:
    t = tk["t"]
    yc, yr, yg = tk["lc"] @ LUMA, tk["lref"] @ LUMA, tk["glob"]
    for r in tk["trials"]:
        s, fe = float(r["start_t"]), float(r["first_exposure_t"])
        b0, b1 = np.searchsorted(t, s - 2.5), np.searchsorted(t, s - 0.5)
        i0, i1 = np.searchsorted(t, s - 0.5), np.searchsorted(t, fe)
        donors.setdefault(tk["session"], []).append(dict(
            tau=t[i0:i1] - s, mc=smooth5(yc[i0:i1] / yc[b0:b1].mean(0)), mr=smooth5(yr[i0:i1] / yr[b0:b1].mean()),
            mg=smooth5(yg[i0:i1] / yg[b0:b1].mean()), walk=fe - s))


def window_ok(tk, a, b, allowed):
    t, cls = tk["t"], tk["cls"]
    i0, i1 = np.searchsorted(t, a), np.searchsorted(t, b)
    return i0 >= 0 and i1 <= len(t) and i1 > i0 and all(c in allowed for c in set(cls[i0:i1]))


def branch(tk, pts, mult_fn):
    """녹화 처음부터 연속으로 돌리다 pts[j]['i0']에서 추출기를 복사해 [i0, i1)을 배율을 곱해 돌린다(inject.py 방식)."""
    t, lref, lc, g = tk["t"], tk["lref"], tk["lc"], tk["glob"]
    pts = sorted(pts, key=lambda p: p["i0"])
    fx = FI.FeatureExtractorInt(tk["px"], **CFG)
    j = 0
    for i in range(len(t)):
        while j < len(pts) and pts[j]["i0"] == i:
            p = pts[j]
            c = copy.deepcopy(fx)
            rows = []
            for k in range(p["i0"], p["i1"]):
                mr, mc, mg = mult_fn(p, k)
                rows.append(c.update(t[k], lref[k] * mr, lc[k] * mc[:, None], g[k] * mg))
            p["f"] = {kk: np.array([rr[kk] for rr in rows], float) for kk in FI.FEATURES}
            j += 1
        if j >= len(pts):
            break
        fx.update(t[i], lref[i], lc[i], g[i])
    return pts


def make_aug(si, name):
    """F4 build_feats.py aug 단계와 같은 씨앗·순서. R·W만 계산(D는 뽑기만)."""
    rng = np.random.default_rng(1000 + si)
    QUIET = {"대기", "빈 장면"}
    OVER_OK = {"대기", "빈 장면", "사람 보임", "보임·복귀"}
    W_CAP, D_CAP, W_APP_P = 45, 40, 0.7
    my = [tk for tk in takes if tk["session"] == name]
    dons = donors[name]
    walkers = []
    for tk in my:
        t = tk["t"]
        yc, yr, yg = tk["lc"] @ LUMA, tk["lref"] @ LUMA, tk["glob"]
        for (a, b, kind) in tk["people"]:
            if not (1.0 <= b - a <= 25.0) or a - 2.5 < t[0] + 1 or b > t[-1]:
                continue
            b0, b1 = np.searchsorted(t, a - 2.5), np.searchsorted(t, a - 0.5)
            i0, i1 = np.searchsorted(t, a - 0.5), np.searchsorted(t, b)
            walkers.append(dict(tau=t[i0:i1] - a, mc=smooth5(yc[i0:i1] / yc[b0:b1].mean(0)), mr=smooth5(yr[i0:i1] / yr[b0:b1].mean()),
                                mg=smooth5(yg[i0:i1] / yg[b0:b1].mean()), L=b - a))

    def ramp(tt, a, L, w=0.3):
        return np.clip(np.minimum((tt - a) / w, (a + L + w - tt) / w), 0, 1)

    aug, w_all, d_all = [], [], []
    for tk in my:
        t, cls = tk["t"], tk["cls"]
        y0 = tk["y"]
        pts = []
        if t[-1] - t[0] < 60:
            aug.append((tk, pts))
            continue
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
        dis = t[cls == "교란"]
        if len(dis):
            for T_fe in np.arange(dis[0] + 3, dis[-1], 3.0) + rng.uniform(0, 3):
                dn = int(rng.integers(len(dons)))
                T_s = T_fe - dons[dn]["walk"]
                if T_s - 0.5 < t[0] + 5 or not window_ok(tk, T_s - 0.5, T_fe, {"교란"}):
                    continue
                d_all.append(dict(kind="D", take=tk["take"]))
        for p in pts:
            p["take"] = tk["take"]
        aug.append((tk, pts))
    w_keep = set(rng.choice(len(w_all), size=min(W_CAP, len(w_all)), replace=False).tolist()) if w_all else set()
    if d_all:
        rng.choice(len(d_all), size=min(D_CAP, len(d_all)), replace=False)
    w_sel = [p for i, p in enumerate(w_all) if i in w_keep]
    res = []
    for tk, pts in aug:
        pts = pts + [p for p in w_sel if p["take"] == tk["take"]]
        if not pts:
            continue

        def mult(p, k, tk=tk):
            tt = tk["t"][k]
            mr, mc, mg = 1.0, np.ones(16), 1.0
            if p["kind"].startswith("R"):
                dd = p["d"] * float(ramp(tt, p["Tr"], p["L"]))
                mr, mg = 1 - dd, 1 - dd * A_REF
            if p["kind"] in ("W", "Wn"):
                w = p["w"]
                if p["T0"] - 0.5 <= tt < p["T0"] + w["L"]:
                    q = int(np.clip(np.searchsorted(w["tau"], tt - p["T0"]), 0, len(w["tau"]) - 1))
                    mr, mc, mg = mr * w["mr"][q], mc * w["mc"][q], mg * w["mg"][q]
            if p["kind"] == "W" and p["T_s"] - 0.5 <= tt < p["T_fe"]:
                d = dons[p["donor"]]
                q = int(np.clip(np.searchsorted(d["tau"], tt - p["T_s"]), 0, len(d["tau"]) - 1))
                mr, mc, mg = mr * d["mr"][q], mc * d["mc"][q], mg * d["mg"][q]
            return mr, mc, mg
        branch(tk, pts, mult)
        for p in pts:
            X = m1.inputs(p["f"])
            y = np.asarray(p["y"]).astype(int)
            y[np.isnan(X).any(1)] = -1
            res.append({"kind": p["kind"], "X": X[y >= 0], "y": y[y >= 0]})
    return res


AUGD = {}
if AUG:
    for si, n in enumerate(names):
        ap = CACHE / f"aug_{NAME}_{si}.pkl"
        if ap.exists():
            AUGD[n] = pickle.load(open(ap, "rb"))
        else:
            AUGD[n] = make_aug(si, n)
            pickle.dump(AUGD[n], open(ap, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
        say(f"  증강 {n}: " + ", ".join(f"{k} {sum(a['kind'] == k for a in AUGD[n])}" for k in ("R_trial", "R_rand", "W", "Wn"))
            + f", 행 {sum(len(a['y']) for a in AUGD[n])}(양성 {sum(int(a['y'].sum()) for a in AUGD[n])}) {el()}")


def train_rows(sess):
    Xs, ys = [], []
    for n in names:
        if n in sess:
            for i in idx_of[n]:
                tk = takes[i]
                ok = tk["y"] >= 0
                Xs.append(tk["X"][ok]), ys.append(tk["y"][ok])
    for n in names:
        if n in sess and AUG:
            for a in AUGD[n]:
                Xs.append(a["X"]), ys.append(a["y"])
    return np.concatenate(Xs), np.concatenate(ys)


def score(rf, X):
    X = np.atleast_2d(X)
    if len(X) == 0:
        return np.zeros(0)
    p = rf.predict_proba(np.nan_to_num(X))[:, 1]
    s = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
    return np.where(np.isnan(X).any(1), np.nan, s)


# ---------------- 4. M2 겹 안 겹 LOSO(쌍 캐시) ----------------
pair_sc = {}
for a_i, A in enumerate(names):
    for B in names[a_i + 1:]:
        rf = fit_rf(*train_rows(set(names) - {A, B}))
        for i in idx_of[A] + idx_of[B]:
            pair_sc[(frozenset((A, B)), i)] = score(rf, takes[i]["X"])
        del rf
    say(f"  쌍 모델 {A} 끝 {el()}")
models, THR2, oof, inner = {}, {}, [None] * len(takes), {}
for test in names:
    tr = [i for i in range(len(takes)) if takes[i]["session"] != test]
    inner[test] = {i: pair_sc[(frozenset((test, takes[i]["session"])), i)] for i in tr}
    res = E.evaluate(dfor([takes[i] for i in tr], [inner[test][i] for i in tr]), ks=m2.GRID, scores={"s": "s"})
    THR2[test] = float(m1.pick(res, TARGET, "평상시"))
    rf = fit_rf(*train_rows(set(names) - {test}))
    models[test] = rf
    for i in idx_of[test]:
        oof[i] = score(rf, takes[i]["X"])
    say(f"  M2 겹 {test}: 기준 {THR2[test]} {el()}")
del pair_sc
resP = E.evaluate(dfor(takes, oof), ks=m2.GRID, scores={"s": "s"})
KP = float(m1.pick(resP, TARGET, "평상시"))
# 전체 7세션 모델(실시간 시험용, m2.py --save-model과 같은 방법: 기준 = 7겹 겹 밖 점수에서 평상시 12/h)
import joblib  # noqa: E402
rf_all = fit_rf(*train_rows(set(names)))


# ---------------- 5. M2H 쌍 고르기 ----------------
HAS_HOLD = any(np.nansum(tk["f"]["hold"]) > 0 for tk in takes)


def pick_pair(idx, s2):
    any_hold = HAS_HOLD and any(np.nansum(takes[i]["f"]["hold"]) > 0 for i in idx)
    best, cache = None, {}

    def ev(k2, kh):
        if (k2, kh) not in cache:
            sc = [comb(s2[i], takes[i]["f"]["z_mean"], takes[i]["f"]["hold"], k2, kh) for i in idx]
            r = E.evaluate(dfor([takes[i] for i in idx], sc), ks=[0.5], scores={"s": "s"})[0]
            cache[(k2, kh)] = (r["detected_3s"], (r["fa_대기"] + r["fa_빈 장면"]) / (r["h_대기"] + r["h_빈 장면"]))
        return cache[(k2, kh)]

    for kh in (KH if any_hold else [np.inf]):
        lo, hi = 0, len(K2) - 1
        if ev(K2[hi], kh)[1] > TARGET:
            continue
        while lo < hi:
            mid = (lo + hi) // 2
            if ev(K2[mid], kh)[1] <= TARGET:
                hi = mid
            else:
                lo = mid + 1
        det, fa = ev(K2[lo], kh)
        key = (det, -fa, -K2[lo])
        if best is None or key > best[0]:
            best = (key, float(K2[lo]), kh)
    return best[1], best[2]


PAIR = {}
for test in names:
    tr = [i for i in range(len(takes)) if takes[i]["session"] != test]
    PAIR[test] = pick_pair(tr, inner[test])
PAIRP = pick_pair(list(range(len(takes))), {i: oof[i] for i in range(len(takes))})
say(f"M2 겹 기준 {THR2}, 맞춤 {KP}; M2H 겹 쌍 {PAIR}, 맞춤 쌍 {PAIRP} {el()}")
joblib.dump({"rf": rf_all, "inputs": m1.INPUTS, "cfg": CFG, "aug": AUG, "K0": K0, "thr_m2": KP, "pair_m2h": PAIRP,
             "note": "run_int.py: 7세션 전체 학습. 기준은 7겹 겹 밖 점수에서 평상시 12/h(M2), M2H 쌍도 같은 점수에서."},
            OUT / "model_all.joblib", compress=3)
del rf_all

for i, tk in enumerate(takes):
    k2, kh = PAIR[tk["session"]]
    tk["sc"] = {"M0": sc0[i], "M2": oof[i], "M2H": comb(oof[i], tk["f"]["z_mean"], tk["f"]["hold"], k2, kh)}
    tk["thr"] = {"M0": K0, "M2": THR2[tk["session"]], "M2H": 0.5}
METHODS = ["M0", "M2", "M2H"]

# ---------------- E0 ----------------
summary = {"variant": TAG, "cfg": CFG, "aug": AUG, "K0": K0, "K0L": K0L, "THR2": THR2, "KP": KP,
           "PAIR": {k: [v[0], None if np.isinf(v[1]) else v[1]] for k, v in PAIR.items()},
           "PAIRP": [PAIRP[0], None if np.isinf(PAIRP[1]) else PAIRP[1]],
           "n_forced": sum(c["forced"] for c in fc), "n_holds": sum(c["holds"] for c in fc),
           "n_revert": sum(c["n_revert"] for c in fc), "n_held": sum(c["n_held"] for c in fc)}


def e0_fold(scores, thr_of):
    rows = []
    for test in names:
        ii = idx_of[test]
        rows.append(E.evaluate(dfor([takes[i] for i in ii], [scores[i] for i in ii]), ks=[thr_of[test]], scores={"s": "s"},
                               keep_leads=True)[0])
    return summ(m1.pool(rows))


scH_P = [comb(oof[i], takes[i]["f"]["z_mean"], takes[i]["f"]["hold"], *PAIRP) for i in range(len(takes))]
E0 = {"M0 LOSO": e0_fold(sc0, K0L), "M0 k7": e0_fold(sc0, {n: K0 for n in names}),
      "M2 겹안겹": e0_fold(oof, THR2), "M2 맞춤": e0_fold(oof, {n: KP for n in names}),
      "M2H 겹안겹": e0_fold([tk["sc"]["M2H"] for tk in takes], {n: 0.5 for n in names}),
      "M2H 맞춤": e0_fold(scH_P, {n: 0.5 for n in names})}
summary["E0"] = E0
say("\n[E0 깨끗한 조건] 120회")
for k, v in E0.items():
    say(f"  {k:<10} {fmt(v)}")
np.savez_compressed(OUT / "oof_scores.npz", **{f"m2_{i}": oof[i] for i in range(len(takes))})

# ---------------- S3 정지 스윕 ----------------
step_tab = {}
for tk in takes:
    marks = sorted(float(e["t_perf"]) for e in tk["events"] if e["event"] == "sweep")
    if not marks:
        continue
    t = tk["t"]
    al = {m: t[F.alarm_indices(t, tk["sc"][m], tk["thr"][m])] for m in METHODS}
    for i, tp in enumerate(marks):
        end = marks[i + 1] if i + 1 < len(marks) else tp + 3.0
        step_tab.setdefault(len(marks) - 1 - i, []).append({m: bool(np.any((al[m] >= tp) & (al[m] < end))) for m in METHODS})
say("\n[S3 정지 스윕] 끝-0(모퉁이에 가장 가까움)..끝-5: 경보 있는 녹화 수 /7, 전체")
summary["S3"] = {}
for m in METHODS:
    v = [sum(x[m] for x in step_tab[k]) for k in sorted(step_tab)[:6]]
    tot = sum(sum(x[m] for x in step_tab[k]) for k in step_tab)
    n = sum(len(step_tab[k]) for k in step_tab)
    summary["S3"][m] = {"pos": v, "total": [tot, n]}
    say(f"  {m}: {v}  전체 {tot}/{n}")

# ---------------- 3상태(자연 녹화) ----------------
SIG_K, SIG_WIN, SIG_Q = 2.0, 120.0, 25


def sigma_ref(t, sigma, step=15):
    out = np.full(len(t), np.nan)
    ok = ~np.isnan(sigma)
    cur = np.nan
    for i in range(len(t)):
        if i % step == 0:
            a = int(np.searchsorted(t, t[i] - SIG_WIN))
            seg = sigma[a:i][ok[a:i]]
            cur = float(np.percentile(seg, SIG_Q)) if len(seg) >= 150 else np.nan
        out[i] = cur
    return out


def hold_mask(t, idx, hold=F.REFRACTORY):
    msk = np.zeros(len(t), bool)
    for i in idx:
        msk[i:np.searchsorted(t, t[i] + hold)] = True
    return msk


UNK = ["none", "U2", "Ua", "U2a"]


def unk_conds(sig, sref, armed, held):
    with np.errstate(invalid="ignore"):
        u2 = np.asarray(sig, float) > SIG_K * sref
    ua = (np.nan_to_num(np.asarray(armed, float)) == 1) | (np.nan_to_num(np.asarray(held, float)) == 1)
    return {"none": np.zeros(len(u2), bool), "U2": u2, "Ua": ua, "U2a": u2 | ua}


for tk in takes:
    tk["sref"] = sigma_ref(tk["t"], tk["f"]["sigma_mean"])
say("\n[3상태 자연 녹화] 놓침, 놓침 중 직전 '모름', D0(직전 '안전') /120 | 시간 중 '안전'%: 평상시 / 교란 | 모름%: 평상시 / 교란 / 접근")
summary["three"] = {}
for m in METHODS:
    for cn in UNK:
        miss = miss_unk = d0 = 0
        tsum = {c: [0.0, 0.0, 0.0] for c in ("평상시", "교란", "접근")}
        for tk in takes:
            t, cls = tk["t"], tk["cls"]
            u = unk_conds(tk["f"]["sigma_mean"], tk["sref"], tk["f"]["armed"], tk["f"]["held"])[cn]
            idx = F.alarm_indices(t, tk["sc"][m], tk["thr"][m])
            on = hold_mask(t, idx)
            valid = ~np.isnan(tk["f"]["z_mean"])
            unk, safe = ~on & u, ~on & ~u
            dt = np.diff(t, append=t[-1])
            for c, cl in (("평상시", ["대기", "빈 장면"]), ("교란", ["교란"]), ("접근", ["접근"])):
                sel = valid & np.isin(cls, cl)
                tsum[c][0] += dt[sel & unk].sum()
                tsum[c][1] += dt[sel & safe].sum()
                tsum[c][2] += dt[sel].sum()
            al = t[idx]
            for r in tk["trials"]:
                fe = float(r["first_exposure_t"])
                i_fe = int(np.searchsorted(t, fe)) - 1
                if not np.any((al >= fe - 3) & (al < fe)):
                    miss += 1
                    miss_unk += bool(unk[i_fe])
                d0 += bool(safe[i_fe])
        o = {"miss": miss, "miss_unk": miss_unk, "D0": d0, **{f"safe_{c}": 100 * v[1] / v[2] for c, v in tsum.items()},
             **{f"unk_{c}": 100 * v[0] / v[2] for c, v in tsum.items()}}
        summary["three"][f"{m}_{cn}"] = o
        say(f"  {m:<4} {cn:<5} 놓침 {miss:3d} 직전모름 {miss_unk:3d} D0 {d0:3d} | 안전 {o['safe_평상시']:5.1f} / {o['safe_교란']:5.1f} | "
            f"모름 {o['unk_평상시']:5.1f} / {o['unk_교란']:5.1f} / {o['unk_접근']:5.1f}")
json.dump(summary, open(OUT / "summary_e0.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
say(el())

# ---------------- 주입 지점(f1 run_variant / inject.py와 같은 rng 순서) ----------------
rng = np.random.default_rng(1)
G = [0.5, 1, 2, 3, 4, 6, 8, 10, 12, 16, 24]
G_USE = {0.5, 1, 2, 3, 4, 6, 8}
ALLOWED = {"대기", "빈 장면", "사람 보임", "보임·복귀", "교란"}
N_DON = 2
D_REF = [0.005, 0.01, 0.02]


def ev_type(tk, a):
    t, cls = tk["t"], tk["cls"]
    fes = [float(r["first_exposure_t"]) for r in tk["trials"]]
    c = cls[min(np.searchsorted(t, a), len(t) - 1)]
    return "walker" if any(fe - 3 <= a <= fe + 10 for fe in fes) else ("disturb" if c == "교란" else "other")


all_rows = []
for tk in takes:
    t, cls = tk["t"], tk["cls"]
    dons = donors[tk["session"]]
    pts = []
    for (a, b, kind) in tk["people"]:
        typ = ev_type(tk, a)
        pk = rng.choice(len(dons), size=N_DON, replace=False)
        for g in G:
            for di in pk:
                d = dons[di]
                T_fe = b + g
                T_s = T_fe - d["walk"]
                if T_s - 0.5 < t[0] + 5 or not window_ok(tk, T_s - 0.5, T_fe, ALLOWED):
                    continue
                if g in G_USE:
                    pts.append(dict(kind="evt", type=typ, g=g, T_fe=T_fe, T_s=T_s, donor=int(di), d=np.nan))
    dis = t[cls == "교란"]
    if len(dis):
        for T_fe in np.arange(dis[0] + 3, dis[-1], 2.0):
            for di in rng.choice(len(dons), size=N_DON, replace=False):
                d = dons[di]
                T_s = T_fe - d["walk"]
                if T_s - 0.5 < t[0] + 5 or not window_ok(tk, T_s - 0.5, T_fe, {"교란"}):
                    continue
                pts.append(dict(kind="disturb", type="disturb", g=np.nan, T_fe=T_fe, T_s=T_s, donor=int(di), d=np.nan))
    for T_fe in np.arange(t[0] + 40, t[-1], 3.0):
        for di in rng.choice(len(dons), size=N_DON, replace=False):
            d = dons[di]
            T_s = T_fe - d["walk"]
            if not window_ok(tk, T_s - 30, T_fe, {"대기", "빈 장면"}):
                continue
            if any(pa < T_fe and pb > T_s - 30 for pa, pb, _ in tk["people"]):
                continue
            pts.append(dict(kind="control", type="control", g=np.nan, T_fe=T_fe, T_s=T_s, donor=int(di), d=np.nan))
    for p in pts:
        p["i0"] = int(np.searchsorted(t, p["T_s"] - 0.5))
    for r in tk["trials"]:
        s_t, fe = float(r["start_t"]), float(r["first_exposure_t"])
        for dref in D_REF:
            pts.append(dict(kind="ref", type="ref", g=np.nan, T_fe=fe, T_s=s_t, donor=-1, d=dref,
                            i0=int(np.searchsorted(t, s_t - 2))))
    if not pts:
        continue
    for p in pts:
        p["i1"] = int(np.searchsorted(t, p["T_fe"]))

    def mult(p, k, tk=tk, dons=dons):
        if p["kind"] == "ref":
            return 1 - p["d"], np.ones(16), 1 - p["d"] * A_REF
        d = dons[p["donor"]]
        q = int(np.clip(np.searchsorted(d["tau"], tk["t"][k] - p["T_s"]), 0, len(d["tau"]) - 1))
        return d["mr"][q], d["mc"][q], d["mg"][q]
    pts = branch(tk, pts, mult)
    lens = [len(p["f"]["z_mean"]) for p in pts]
    Xall = np.concatenate([m1.inputs(p["f"]) for p in pts])
    s2_all = score(models[tk["session"]], Xall)
    z_all = np.concatenate([p["f"]["z_mean"] for p in pts])
    h_all = np.concatenate([p["f"]["hold"] for p in pts])
    k2, kh = PAIR[tk["session"]]
    sc_all = {"M0": z_all, "M2": s2_all, "M2H": comb(s2_all, z_all, h_all, k2, kh)}
    sig_all = np.concatenate([p["f"]["sigma_mean"] for p in pts])
    arm_all = np.concatenate([p["f"]["armed"] for p in pts])
    held_all = np.concatenate([p["f"]["held"] for p in pts])
    host_al = {m: F.alarm_indices(t, tk["sc"][m], tk["thr"][m]) for m in METHODS}
    off = np.r_[0, np.cumsum(lens)]
    for pi, p in enumerate(pts):
        i_s, i_fe = p["i0"], p["i1"]
        i_a = min(i_s, int(np.searchsorted(t, p["T_fe"] - 3.5)))
        tt = t[i_a:i_fe]
        sl = slice(off[pi], off[pi + 1])
        uc = unk_conds(np.r_[tk["f"]["sigma_mean"][i_a:i_s], sig_all[sl]], tk["sref"][i_a:i_fe],
                       np.r_[tk["f"]["armed"][i_a:i_s], arm_all[sl]], np.r_[tk["f"]["held"][i_a:i_s], held_all[sl]])
        row = {"session": tk["session"], "take": tk["take"], "kind": p["kind"], "type": p["type"], "g": p["g"], "d": p["d"],
               "T_fe": round(p["T_fe"], 3)}
        for m in METHODS:
            k = tk["thr"][m]
            s_run = np.r_[tk["sc"][m][i_a:i_s], sc_all[m][sl]]
            prev = host_al[m][host_al[m] < i_a]
            last = t[prev[-1]] if len(prev) else -np.inf
            cnt, ii = 0, i_a - 1
            while ii >= 0 and tk["sc"][m][ii] > k:
                cnt += 1
                ii -= 1
            al_t = []
            for tx, sx in zip(tt, s_run):
                cnt = cnt + 1 if sx > k else 0
                if cnt >= F.RUN and tx - last >= F.REFRACTORY:
                    last = tx
                    al_t.append(tx)
            al_t = np.array(al_t)
            ha = t[host_al[m]]
            row[f"{m}_det"] = bool(np.any((al_t >= p["T_fe"] - 3) & (al_t < p["T_fe"]))) if len(al_t) else False
            row[f"{m}_host"] = bool(np.any((ha >= p["T_fe"] - 3) & (ha < p["T_fe"])))
            ap = al_t[al_t >= p["T_s"]] if len(al_t) else al_t
            row[f"{m}_lead"] = float(p["T_fe"] - ap[0]) if len(ap) else np.nan
            on = np.zeros(len(tt), bool)
            for a_ in al_t:
                on |= (tt >= a_) & (tt < a_ + F.REFRACTORY)
            if len(prev):
                lp = t[prev[-1]]
                on |= (tt >= lp) & (tt < lp + F.REFRACTORY)
            for cn in UNK:
                u = uc[cn]
                row[f"{m}_{cn}_safe_fe"] = bool(~on[-1] & ~u[-1]) if len(tt) else False
        all_rows.append(row)
    say(f"  {tk['session']} {tk['take']}: 넣기 {len(pts)}회 {el()}")

with open(OUT / "inject_runs.csv", "w", newline="", encoding="utf-8-sig") as fh:
    w = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
    w.writeheader()
    w.writerows(all_rows)


def rate(rows, m):
    if not rows:
        return None
    det = [r[f"{m}_det"] for r in rows]
    only = [r[f"{m}_det"] for r in rows if not r[f"{m}_host"]]
    leads = [r[f"{m}_lead"] for r in rows if r[f"{m}_lead"] == r[f"{m}_lead"]]
    o = {"n": len(rows), "det": float(np.mean(det)), "host": float(np.mean([r[f"{m}_host"] for r in rows])),
         "det_hostfree": float(np.mean(only)) if only else np.nan, "n_hostfree": len(only),
         "lead": float(np.median(leads)) if leads else np.nan}
    for cn in UNK:   # 놓친 것 중 첫 노출 직전 '안전'(위험한 놓침)
        o[f"miss_safe_{cn}"] = int(sum((not r[f"{m}_det"]) and r[f"{m}_{cn}_safe_fe"] for r in rows))
    o["miss"] = int(sum(not r[f"{m}_det"] for r in rows))
    return o


say("\n[대조] 조용한 곳에 가상 접근")
ctrl = [r for r in all_rows if r["kind"] == "control"]
summary["control"] = {m: rate(ctrl, m) for m in METHODS}
for m in METHODS:
    x = summary["control"][m]
    say(f"  {m}: 탐지 {100 * x['det']:.1f}% (n={x['n']}), 원래 그 창 경보 {100 * x['host']:.1f}%, 리드 {x['lead']:.2f}s")
say("\n[S1 오염 직후 주입] 탐지% / 원래 경보 없던 창만 탐지%(n) | 놓친 수, 놓쳤는데 직전 안전: none/U2/Ua/U2a")
summary["S1"] = {}
for typ in ("walker", "other", "disturb", "ALL"):
    for g in sorted(G_USE):
        rs = [r for r in all_rows if r["kind"] == "evt" and r["g"] == g and typ in ("ALL", r["type"])]
        if not rs:
            continue
        summary["S1"][f"{typ}_{g}"] = {m: rate(rs, m) for m in METHODS}
        say(f"  {typ:<8} g={g:>3}s n={len(rs):4d} | " + " | ".join(
            f"{m} {100 * x['det']:5.1f} / {100 * x['det_hostfree']:5.1f}({x['n_hostfree']})"
            for m, x in summary["S1"][f"{typ}_{g}"].items()))
for typ in ("walker", "other", "disturb"):
    rs = [r for r in all_rows if r["kind"] == "evt" and r["g"] <= 4 and r["type"] == typ]
    summary["S1"][f"{typ}_le4"] = {m: rate(rs, m) for m in METHODS}
    say(f"  {typ} g<=4 n={len(rs)}: " + " | ".join(
        f"{m} 놓침 {x['miss']} 직전안전 " + "/".join(str(x[f'miss_safe_{cn}']) for cn in UNK)
        for m, x in summary["S1"][f"{typ}_le4"].items()))
say("\n[S4 교란 중 2초마다 가상 접근]")
dis = [r for r in all_rows if r["kind"] == "disturb"]
summary["S4"] = {m: rate(dis, m) for m in METHODS}
for m in METHODS:
    x = summary["S4"][m]
    say(f"  {m}: 탐지 {100 * x['det']:.1f}% (n={x['n']}), 원래 경보 없던 창만 {100 * x['det_hostfree']:.1f}% (n={x['n_hostfree']}), "
        f"리드 {x['lead']:.2f}s | 놓침 {x['miss']}, 놓쳤는데 직전 안전 " + "/".join(f"{cn} {x[f'miss_safe_{cn}']}" for cn in UNK))
say("\n[S2 기준영역 d% 어두워짐: 출발 2초 전 ~ 첫 노출] 탐지 /120")
summary["S2"] = {}
for dref in D_REF:
    rs = [r for r in all_rows if r["kind"] == "ref" and r["d"] == dref]
    summary["S2"][str(dref)] = {m: [int(sum(r[f"{m}_det"] for r in rs)), len(rs)] for m in METHODS}
    say(f"  d={100 * dref:.1f}%: " + "  ".join(f"{m} {sum(r[f'{m}_det'] for r in rs)}/{len(rs)}" for m in METHODS))
json.dump(summary, open(OUT / "summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
say(f"\n끝 {el()}")
