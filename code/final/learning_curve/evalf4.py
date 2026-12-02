r"""F4 평가 공통: 캐시 읽기, 학습 행렬, 랜덤포레스트, E0·S1~S4 채점. 모든 경보 규칙·탐지 창은 저장소(eval_m0·features)와 11/20 스크립트와 같다."""
import sys
sys.dont_write_bytecode = True
import numpy as np
from common_f4 import (load_takes, load, xmat, CACHE, NAMES, INPUTS_A, INPUTS_B, G_LIST, E, F, m1)

GRID = np.round(np.arange(-5, 14.01, 0.1), 2)       # m2.GRID
GRID0 = m1.GRID["z_mean"]                            # M0 k 후보
AUG_KINDS = ["R_trial", "R_rand", "W", "Wn", "D"]


class Data:
    def __init__(self, need_aug=True):
        self.takes = load_takes()
        self.idx = {n: [i for i, tk in enumerate(self.takes) if tk["session"] == n] for n in NAMES}
        self.fv, self.y = [None] * len(self.takes), [None] * len(self.takes)
        self.inj, self.s2, self.aug = {}, {}, {}
        for si, n in enumerate(NAMES):
            o = load(CACHE / f"orig_{si}.pkl")
            for i, r in zip(self.idx[n], o):
                assert self.takes[i]["take"] == r["take"]
                self.fv[i], self.y[i] = r["f"], r["y"]
            self.inj[n] = load(CACHE / f"inject_{si}.pkl")
            self.s2[n] = load(CACHE / f"s2_{si}.pkl")
            if need_aug:
                self.aug[n] = load(CACHE / f"aug_{si}.pkl")
        self._X = {}

    # ---------- 행렬 ----------
    def X_take(self, i, inp):
        key = ("take", i, tuple(inp))
        if key not in self._X:
            self._X[key] = xmat(self.fv[i], inp)
        return self._X[key]

    def train_rows(self, sessions, inp, kinds=()):
        Xs, ys = [], []
        for n in NAMES:                 # m1.stack과 같은 순서(세션·녹화 순)
            if n not in sessions:
                continue
            for i in self.idx[n]:
                X, y = self.X_take(i, inp), self.y[i]
                ok = (y >= 0) & ~np.isnan(X).any(1)
                Xs.append(X[ok]), ys.append(y[ok])
        for n in NAMES:
            if n not in sessions or not kinds:
                continue
            for a in self.aug[n]:
                if a["kind"] not in kinds:
                    continue
                key = ("aug", id(a), tuple(inp))
                if key not in self._X:
                    self._X[key] = xmat(a["f"], inp)
                X, y = self._X[key], a["y"]
                ok = (y >= 0) & ~np.isnan(X).any(1)
                Xs.append(X[ok]), ys.append(y[ok].astype(int))
        return np.concatenate(Xs), np.concatenate(ys).astype(int)

    def X_list(self, items, inp, tag):
        out = []
        for a in items:
            key = (tag, id(a), tuple(inp))
            if key not in self._X:
                self._X[key] = xmat(a["f"], inp)
            out.append(self._X[key])
        return out


def fit_rf(X, y, trees=200, leaf=20, depth=None, seed=0):
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=trees, min_samples_leaf=leaf, max_depth=depth,
                                  class_weight="balanced_subsample", n_jobs=1, random_state=seed).fit(X, y)


def score(rf, X):
    """m2.M2Model.score_x와 같음: 로그 오즈, NaN 입력 행은 NaN."""
    if len(X) == 0:
        return np.zeros(0)
    p = rf.predict_proba(np.nan_to_num(X))[:, 1]
    s = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
    return np.where(np.isnan(X).any(1), np.nan, s)


def score_many(rf, Xs):
    if not Xs:
        return []
    lens = [len(x) for x in Xs]
    s = score(rf, np.concatenate(Xs))
    off = np.r_[0, np.cumsum(lens)]
    return [s[off[k]:off[k + 1]] for k in range(len(Xs))]


# ---------- 채점 ----------
def as_data(D, idxs, scores):
    return [(D.takes[i]["session"], D.takes[i]["t"], {"s": scores[i]}, D.takes[i]["cls"], D.takes[i]["trials"]) for i in idxs]


def pick_thr(D, idxs, scores, grid=GRID, target=12):
    res = E.evaluate(as_data(D, idxs, scores), ks=grid, scores={"s": "s"})
    return float(m1.pick(res, target, "평상시"))


def e0(D, idxs, scores, thr_of):
    """thr_of: 세션 -> 기준. 세션별 evaluate를 합친다(m1.pool)."""
    rows = []
    for n in NAMES:
        ii = [i for i in idxs if D.takes[i]["session"] == n]
        if ii:
            rows.append(E.evaluate(as_data(D, ii, scores), ks=[thr_of[n]], scores={"s": "s"}, keep_leads=True)[0])
    p = m1.pool(rows)
    hn = p["h_대기"] + p["h_빈 장면"]
    return dict(det=p["detected_3s"], n=p["trials"], lead=p["lead_median"], fa_n=p["fa_대기"] + p["fa_빈 장면"],
                fa_n_h=(p["fa_대기"] + p["fa_빈 장면"]) / hn, fa_d=p["fa_교란"], fa_d_h=p["fa_교란"] / p["h_교란"])


def inj_eval(D, n, host_sc, inj_sc, thr):
    """inject.py와 같은 탐지 판정. host_sc: 녹화 번호 -> 전체 점수, inj_sc: 넣기 목록과 같은 순서의 점수."""
    tk_of = {D.takes[i]["take"]: i for i in D.idx[n]}
    host_al = {}
    out = []
    for p, s_inj in zip(D.inj[n], inj_sc):
        i = tk_of[p["take"]]
        t, sc = D.takes[i]["t"], host_sc[i]
        if i not in host_al:
            host_al[i] = F.alarm_indices(t, sc, thr)
        i_s, i_fe = p["i0"], p["i1"]
        i_a = min(i_s, int(np.searchsorted(t, p["T_fe"] - 3.5)))
        tt = t[i_a:i_fe]
        s_run = np.r_[sc[i_a:i_s], s_inj]
        prev = host_al[i][host_al[i] < i_a]
        last = t[prev[-1]] if len(prev) else -np.inf
        cnt, ii = 0, i_a - 1
        while ii >= 0 and sc[ii] > thr:
            cnt += 1
            ii -= 1
        al_t = []
        for tx, sx in zip(tt, s_run):
            cnt = cnt + 1 if sx > thr else 0
            if cnt >= F.RUN and tx - last >= F.REFRACTORY:
                last = tx
                al_t.append(tx)
        al_t = np.array(al_t)
        det = bool(np.any((al_t >= p["T_fe"] - 3) & (al_t < p["T_fe"])))
        ap = al_t[al_t >= p["T_s"]] if len(al_t) else al_t
        out.append(dict(kind=p["kind"], type=p["type"], g=p["g"], det=det,
                        lead=float(p["T_fe"] - ap[0]) if len(ap) else np.nan))
    return out


def s2_eval(D, n, s2_sc, thr):
    out = []
    for a, s in zip(D.s2[n], s2_sc):
        al = a["t"][F.alarm_indices(a["t"], s, thr)]
        out.append(dict(d=a["d"], det=bool(np.any((al >= a["fe"] - 3) & (al < a["fe"])))))
    return out


def s3_eval(D, n, host_sc, thr):
    """busy1.py Exp4와 같은 위치 판정: p 표시 사이 구간에 경보가 있었나. 끝에서부터 위치 번호."""
    out = []
    for i in D.idx[n]:
        tk = D.takes[i]
        marks = sorted(float(e["t_perf"]) for e in tk["events"] if e["event"] == "sweep")
        if not marks:
            continue
        t = tk["t"]
        ta = t[F.alarm_indices(t, host_sc[i], thr)]
        for k, tp in enumerate(marks):
            end = marks[k + 1] if k + 1 < len(marks) else tp + 3.0
            out.append(dict(pos=len(marks) - 1 - k, alarm=bool(np.any((ta >= tp) & (ta < end)))))
    return out


def summarize(e0r, inj, s2r, s3r):
    """한 줄 요약용 dict."""
    o = dict(e0r)
    ctrl = [r for r in inj if r["kind"] == "control"]
    o["ctrl"] = np.mean([r["det"] for r in ctrl]) if ctrl else np.nan
    for typ in ("walker", "other", "disturb"):
        for g in G_LIST:
            v = [r["det"] for r in inj if r["kind"] == "evt" and r["type"] == typ and r["g"] == g]
            o[f"{typ}_{g}"] = (np.mean(v) if v else np.nan, len(v))
        v = [r["det"] for r in inj if r["kind"] == "evt" and r["type"] == typ and r["g"] <= 4]
        o[f"{typ}_le4"] = (np.mean(v) if v else np.nan, len(v))
    v = [r["det"] for r in inj if r["kind"] == "disturb"]
    o["s4"] = (int(np.sum(v)), len(v))
    for d in (0.0, 0.005, 0.01, 0.02):
        v = [r["det"] for r in s2r if r["d"] == d]
        o[f"s2_{d}"] = (int(np.sum(v)), len(v))
    for k in range(6):
        v = [r["alarm"] for r in s3r if r["pos"] == k]
        o[f"s3_{k}"] = (int(np.sum(v)), len(v))
    return o


def fmt(o, name):
    w = lambda k: f"{100 * o[k][0]:4.1f}" if o[k][1] else "  - "
    return (f"{name:<26} E0 {o['det']:3d}/{o['n']} 리드 {o['lead']:.2f}s 평상시FA {o['fa_n']:2d}({o['fa_n_h']:4.1f}/h) 교란FA {o['fa_d']:2d}({o['fa_d_h']:5.1f}/h)"
            f" | S1 대조 {100 * o['ctrl']:4.1f} walker " + " ".join(w(f"walker_{g}") for g in G_LIST)
            + f" | other≤4 {w('other_le4')} disturb≤4 {w('disturb_le4')}"
            + f" | S2 " + " ".join(f"{o[f's2_{d}'][0]:3d}" for d in (0.0, 0.005, 0.01, 0.02)) + f"/{o['s2_0.0'][1]}"
            + f" | S3 끝0..2 " + " ".join(f"{o[f's3_{k}'][0]}/{o[f's3_{k}'][1]}" for k in range(3))
            + f" | S4 {o['s4'][0]}/{o['s4'][1]} ({100 * o['s4'][0] / max(o['s4'][1], 1):.1f}%)")


def evaluate_all(D, name, test_sc, inj_sc, s2_sc, thr_of, tag, verbose=True):
    ALL = [i for n in NAMES for i in D.idx[n]]
    e0r = e0(D, ALL, test_sc, thr_of)
    inj, s2r, s3r = [], [], []
    for n in NAMES:
        inj += inj_eval(D, n, test_sc, inj_sc[n], thr_of[n])
        s2r += s2_eval(D, n, s2_sc[n], thr_of[n])
        s3r += s3_eval(D, n, test_sc, thr_of[n])
    o = summarize(e0r, inj, s2r, s3r)
    if verbose:
        print(fmt(o, f"{name}[{tag}]"), flush=True)
    return o, inj


def outer_scores(D, inp, kinds, params, train_sets=None):
    """시험 세션마다 바깥 모델 하나(학습 = train_sets[n] 또는 나머지 6세션 + 그 세션들 합성). 시험 점수·넣기·S2 점수."""
    import time
    test_sc, inj_sc, s2_sc, fit_s = {}, {}, {}, 0.0
    for n in NAMES:
        tr = train_sets[n] if train_sets else set(NAMES) - {n}
        X, y = D.train_rows(tr, inp, kinds)
        t1 = time.perf_counter()
        rf = fit_rf(X, y, **params)
        fit_s += time.perf_counter() - t1
        test_sc.update(zip(D.idx[n], score_many(rf, [D.X_take(i, inp) for i in D.idx[n]])))
        inj_sc[n] = score_many(rf, D.X_list(D.inj[n], inp, "inj"))
        s2_sc[n] = score_many(rf, D.X_list(D.s2[n], inp, "s2"))
        del rf
    return test_sc, inj_sc, s2_sc, fit_s
