r"""rule_fade.py (12/2, 영재 요청, 사후): 경보 규칙에 "그림자가 옅어지는 중이면 다시 울리지 않기"를 더하면 어떻게 되나. 잠근 v2 모델·기준은 그대로 쓴다.

규칙 1(결과 보기 전에 정해 커밋 77ee8ee):
  - 기존: 점수가 3프레임 연속 기준을 넘으면 경보, 3초 재경보 금지(6-4).
  - 더함: 직전 경보가 RE = 6초 안에 있으면 '재경보'. 재경보 순간에 격자 평균 z(z_mean)의 최근 1초(30프레임) 최소제곱 기울기가 0보다 작으면
          (그림자가 옅어지는 중) 울리지 않는다. 그 뒤 프레임에서 조건이 풀리면(기울기 >= 0) 같은 연속 구간 안에서도 울릴 수 있다.
  - 첫 경보(직전 6초 안에 경보 없음)는 그대로다. 기울기가 NaN이면 기존대로 울린다.
  결과(rule_fade_log.txt 첫 판): 7세션 교란 25 -> 23, hallD 13 -> 12, N2 멀어짐 4 -> 4(옅어지기 시작한 첫 1초에는 1초 창이 아직 옅어짐을 못 봄).
규칙 2(규칙 1 결과와 N2 그림자 추적을 본 뒤 정함 = 사후, 실행 전에 이 파일로 커밋):
  - 재경보에서 다음 중 하나면 울리지 않는다:
    (a) z_mean의 최근 0.5초(15프레임) 최소제곱 기울기 < 0
    (b) 지금 z_mean < 0.7 x 이 경보 묶음 첫 경보 때의 z_mean(30% 넘게 옅어짐). 묶음 = 6초 안으로 이어진 경보들.
  - 첫 경보는 그대로. 값이 NaN이면 그 조건은 쓰지 않는다.
  N2에 맞춰 고른 규칙이라 N1·N2·hallD 결과는 근거가 될 수 없고(사후), 효과를 말하려면 새 시험 데이터가 필요하다.
대상: v2(M2H, 잠근 모델 out/v2nb8/model_all.joblib, 쌍 (-0.7, 120)). z_mean은 v2 특징.
확인:
  A. 7세션 120회(학습 데이터): run_int.py와 같은 중첩 교차검증 점수(out/v2nb8/oof_scores.npz, summary.json PAIR)로 기존 규칙이 119/120·평상시 9·교란 25를
     다시 내는지 먼저 확인한 뒤, 새 규칙의 탐지·리드·오경보.
  B. N1·N2(eval_neg.py와 같은 세는 규칙)와 hallD 평소 접근(eval_hallD.py와 같은 규칙) — 이미 결과를 본 데이터라 사후.
    python rule_fade.py > out/rule_fade_log.txt
"""
import csv
import json
import pickle
import sys
from pathlib import Path

import numpy as np

V2 = Path(__file__).resolve().parent
REPO = V2.parents[1]
sys.path.insert(0, str(REPO / "recorder"))
sys.path.insert(0, str(V2))
sys.dont_write_bytecode = True
import joblib  # noqa: E402
import eval_m0 as E  # noqa: E402
import features as F  # noqa: E402
import m1  # noqa: E402
import build_raw  # noqa: E402
import features_int as FI  # noqa: E402
from unseen_eval import load_one, comb  # noqa: E402
from live_int import score as rf_score  # noqa: E402

RE = 6.0
FADE = 0.7


def slope_win(z, win):
    z = np.asarray(z, float)
    out = np.full(len(z), np.nan)
    x = (np.arange(win) - (win - 1) / 2) / 30.0
    den = (x * x).sum()
    for i in range(win - 1, len(z)):
        seg = z[i - win + 1:i + 1]
        if not np.isnan(seg).any():
            out[i] = (seg * x).sum() / den
    return out


def aux_of(z):
    z = np.asarray(z, float)
    return {"z": z, "s1": slope_win(z, 30), "s05": slope_win(z, 15)}


def _alarm(t, score, k, aux, block, run=F.RUN, refractory=F.REFRACTORY):
    out, cnt, last, z_first = [], 0, -np.inf, np.nan
    s = np.asarray(score, float)
    for i in range(len(t)):
        cnt = cnt + 1 if s[i] > k else 0
        if cnt >= run and t[i] - last >= refractory:
            re = t[i] - last < RE
            if re and block(i, aux, z_first):
                continue
            if not re:
                z_first = aux["z"][i]
            out.append(i)
            last = t[i]
    return np.array(out, int)


def plain_alarm(t, score, k, aux=None):
    return F.alarm_indices(t, score, k)


def fade1(t, score, k, aux):
    return _alarm(t, score, k, aux, lambda i, a, zf: a["s1"][i] == a["s1"][i] and a["s1"][i] < 0)


def fade2(t, score, k, aux):
    def block(i, a, zf):
        s05, z = a["s05"][i], a["z"][i]
        slow = s05 == s05 and s05 < 0
        faded = z == z and zf == zf and zf > 0 and z < FADE * zf
        return slow or faded
    return _alarm(t, score, k, aux, block)


RULES = (("기존", plain_alarm), ("규칙 1(1초 기울기)", fade1), ("규칙 2(0.5초 기울기·30% 옅어짐)", fade2))

# ---------------- A. 7세션 120회 ----------------
takes = build_raw.load_raw()
names = list(dict.fromkeys(tk["session"] for tk in takes))
fc = pickle.load(open(V2 / "cache" / "feat_v2nb8.pkl", "rb"))
oof = np.load(V2 / "out" / "v2nb8" / "oof_scores.npz")
PAIR = json.load(open(V2 / "out" / "v2nb8" / "summary.json", encoding="utf-8"))["PAIR"]
AUX = {}
data = []
for i, (tk, c) in enumerate(zip(takes, fc)):
    f = c["f"]
    k2, kh = PAIR[tk["session"]]
    sc = comb(oof[f"m2_{i}"], f["z_mean"], f["hold"], k2, np.inf if kh is None else kh)
    AUX[id(sc)] = aux_of(f["z_mean"])
    data.append((tk["session"], tk["t"], {"s": sc}, tk["cls"], tk["trials"]))


def pooled(alarm_fn):
    E.alarm_times = lambda t, s, k: alarm_fn(t, s, k, AUX.get(id(s)))
    rows = [E.evaluate([d for d in data if d[0] == n], ks=[0.5], scores={"s": "s"}, keep_leads=True)[0] for n in names]
    r = m1.pool(rows)
    leads = r.get("leads") or []
    return (f"탐지 {int(r['detected_3s'])}/{int(r['trials'])}  리드 {np.median(leads):.2f}초  "
            f"평상시 {int(r['fa_대기'] + r['fa_빈 장면'])}  교란 {int(r['fa_교란'])}  사람보임 {int(r['alarm_seen'])}")


print("[A. 7세션 120회, v2 M2H 중첩 교차검증 점수]  (기록: 119/120, 1.51초, 평상시 9, 교란 25)")
for nm, fn in RULES:
    print(f"  {nm:<28}: {pooled(fn)}")
E.alarm_times = F.alarm_indices

# ---------------- B. N1·N2·hallD (사후) ----------------
mdl = joblib.load(V2 / "out" / "v2nb8" / "model_all.joblib")
rf = mdl["rf"]
rf.set_params(n_jobs=1)
LT = REPO / "live_tests"
_cache = {}


def v2_alarms(d, fn):
    if d not in _cache:
        _, tk = load_one(d)
        t = tk["t"]
        f = FI.run(t, tk["lref"], tk["lc"], tk["px"], tk["glob"], hold=True, revert=True)[0]
        sc = comb(rf_score(rf, m1.inputs(f)), f["z_mean"], f["hold"], *mdl["pair_m2h"])
        _cache[d] = (t, sc, aux_of(f["z_mean"]))
    t, sc, aux = _cache[d]
    return (t - t[0])[fn(t, sc, 0.5, aux)], t


def inside(x, W):
    return np.array([any(s <= v < e for s, e in W) for v in x], bool) if len(x) else np.zeros(0, bool)


print("\n[B. 사후: N1·N2·hallD, v2 M2H]")
d1 = LT / "20261202_170644_hallD_live_N1"
WALK_OUT = [(44.8, 47.9), (166.2, 169.9), (299.3, 303.2)]
WALK_IN = [(107.9, 111.3), (235.1, 238.4)]
PASS1 = [(83.0, 86.7), (212.6, 215.6), (278.4, 282.4), (357.8, 362.4)]
for nm, fn in RULES:
    ta, t = v2_alarms(d1, fn)
    rel = t - t[0]
    fes = [float(r["first_exposure_t"]) - t[0] for r in csv.DictReader(open(REPO / "labels" / d1.name / "labels_영재.csv", encoding="utf-8-sig"))]
    EX = [(fe - 6.0, fe) for fe in fes] + [(s, e + 0.5) for s, e in WALK_OUT + WALK_IN] + [(s - 3.0, e + 0.5) for s, e in PASS1]
    keep = ta[(ta >= 30) & (ta < rel[-1] - 30) & ~inside(ta, EX)]
    det = sum(1 for fe in fes if np.any((ta >= fe - 3) & (ta < fe)))
    print(f"  N1 {nm:<28}: 접근 탐지 {det}/3, 오경보 {len(keep)} (시각 {', '.join(f'{x:.0f}' for x in keep)})")
d2 = LT / "20261202_171949_hallD_live_N2"
DEP = [40.0, 80.0, 120.0, 160.0, 200.0, 253.0]
PASS2 = [(112.7, 116.7), (239.1, 242.8), (316.6, 319.6)]
for nm, fn in RULES:
    ta, t = v2_alarms(d2, fn)
    rel = t - t[0]
    PX = [(s - 3.0, e + 0.5) for s, e in PASS2]
    ta = ta[(ta >= 30) & (ta < rel[-1] - 30) & ~inside(ta, PX)]
    st = sum(1 for x in ta if any(d <= x < d + 15 for d in DEP))
    rec = [x for x in ta if any(d + 15 <= x < (DEP[i + 1] if i + 1 < len(DEP) else rel[-1] - 30) for i, d in enumerate(DEP))]
    print(f"  N2 {nm:<28}: 서 있는 동안 경보 {st}, 멀어짐 오경보 {len(rec)} (시각 {', '.join(f'{x:.0f}' for x in rec)}) / 전체 경보 {', '.join(f'{x:.0f}' for x in ta)}")
REC = {"녹화 1": ("20261202_161040_hallD_live_P4", []),
       "녹화 2": ("20261202_162041_hallD_live_P4", [(33.4, 40.8), (95.5, 102.7), (123.3, 130.8)])}
for nm, fn in RULES:
    det = n = fa = 0
    leads = []
    for _, (folder, excl) in REC.items():
        ta, t = v2_alarms(LT / folder, fn)
        rel = t - t[0]
        fes = [float(r["first_exposure_t"]) - t[0] for r in csv.DictReader(open(REPO / "labels" / folder / "labels_영재.csv", encoding="utf-8-sig"))]
        keep = (ta >= 30) & (ta < rel[-1] - 30) & ~inside(ta, excl)
        for fe in fes:
            w = ta[(ta >= fe - 3) & (ta < fe)]
            n += 1
            if len(w):
                det += 1
                leads.append(fe - w.min())
            keep &= ~((ta >= fe - 6) & (ta < fe + 10))
        fa += int(keep.sum())
    print(f"  hallD {nm:<25}: 탐지 {det}/{n}, 리드 {np.median(leads):.2f}초, 평상시 오경보 {fa}")
