r"""rule_seen.py (12/2, 영재 정의, 사후): 경보 규칙 "보이던 사람이 사라진 뒤 7.5초 동안은 그림자가 진해지는 중일 때만 경보".

왜: 보이는 쪽에서 걸어와 숨은 복도로 들어간 사람이 모퉁이 바로 안쪽에 서면 격자에 다가오는 사람만큼 진한 그림자가 남아
    v2가 첫 경보를 울렸다(hallD N1 2번: 사라지고 0.56·0.59초 뒤, z_mean 70~84, 1초에 400~500씩 옅어짐).
    재경보 규칙(rule_fade.py)은 직전 6초 안 경보가 있을 때만 걸려 이 첫 경보를 못 막는다.
대상: 잠근 v2 그대로(out/v2nb8/model_all.joblib, M2H 쌍 (-0.7, 120), 경보 기준 0.5, 특징 FI.run(..., hold=True, revert=True)).
      모델·기준·특징은 바꾸지 않고 경보 규칙만 바꾼다.
정의(결과 보기 전에 이 파일로 커밋):
  - 사람 보임: 화면 전체 움직임 비율 whole(free_video.npz의 whole_<take>).
      on = (whole > label_tool.PEOPLE_FRACTION) & (whole <= label_tool.LIGHT_FRACTION), on이 3프레임 연속이면 그 프레임 시각 = 마지막 보임.
  - 지킴 구간: 지금 시각 - 마지막 보임 <= 7.5초 (= PEOPLE_HOLD 2.0 + PEOPLE_AFTER 0.5 + 5.0).
  - 기울기: z_mean의 최근 15프레임(0.5초) 최소제곱 기울기, x = (프레임 번호 - 7) / 30초. 구간에 NaN이 있으면 NaN.
  - 경보: 기존과 같다(3프레임 연속 기준 초과, 3초 재경보 금지). 다만 경보가 될 프레임이 지킴 구간 안이고 기울기가 NaN이 아니면서
    0 이하이면 그 프레임에서는 울리지 않는다. 이때 재경보 금지 시계는 시작하지 않고, 연속 카운트는 이어진다(다음 프레임에서 풀리면 바로 울림).
  - 모두 지금까지 받은 프레임만 쓴다(인과적, 6-3).
  - 학습 7세션(영상 없음)은 labels/<세션>/people.csv의 kind == "사람" 줄을 쓴다: start_t ~ end_t + 5초를 지킴 구간으로 본다.
  - 규칙 1(rule_fade.py fade1, 재경보 때 1초 기울기 < 0이면 막기)과 함께 쓰는 판도 같이 본다.
  - (12/2 덧붙임, 위 결과를 본 뒤 정함 = 사후, 실행 전 커밋) "항상": 지킴 구간을 모든 프레임으로 넓힌 판.
    사람이 보였는지와 상관없이 0.5초 기울기가 NaN이 아니면서 0 이하이면 울리지 않는다. 나머지(연속 카운트·재경보 금지 시계)는 위와 같다.
    보는 것: 120회 탐지·리드가 줄어드나, N2b·P5에서 서 있는 사람을 계속 잡나, 오경보가 더 줄어드나.
한계: 사후 규칙(N1을 본 뒤 정함). 이미 본 녹화는 효과의 근거가 아니고 부작용(탐지 감소) 확인용이다.
      숨어서 서 있다 멀어지는 사람(N2·N2b)은 화면에 안 보여 규칙이 켜지지 않는다. 화면 아무 곳 움직임에도 켜진다.
      첫 사람이 막 들어간 순간 두 번째 사람이 다가오면 경보가 늦어질 수 있다.
    python rule_seen.py > out/rule_seen_log.txt
"""
import sys
from pathlib import Path

import numpy as np

V2 = Path(__file__).resolve().parent
REPO = V2.parents[1]
sys.path.insert(0, str(REPO / "recorder"))
sys.path.insert(0, str(V2))
sys.dont_write_bytecode = True
import features as F  # noqa: E402
import label_tool as LT  # noqa: E402

GUARD = LT.PEOPLE_HOLD + LT.PEOPLE_AFTER + 5.0     # 7.5초
SEEN_RUN = 3
PEOPLE_TAIL = 5.0                                   # 학습 7세션 people.csv: end_t + 5초까지
RE = 6.0                                            # 규칙 1(rule_fade.py)과 같음


def slope_win(z, win):
    """최근 win프레임 최소제곱 기울기(1초당). x = (프레임 번호 - (win-1)/2) / 30. 구간에 NaN이 있으면 NaN."""
    z = np.asarray(z, float)
    out = np.full(len(z), np.nan)
    x = (np.arange(win) - (win - 1) / 2) / 30.0
    den = (x * x).sum()
    for i in range(win - 1, len(z)):
        seg = z[i - win + 1:i + 1]
        if not np.isnan(seg).any():
            out[i] = (seg * x).sum() / den
    return out


def guard_from_whole(t, whole):
    """화면 움직임으로 지킴 구간(bool 배열). on 3프레임 연속인 프레임 시각을 마지막 보임으로 적고, 7.5초 안이면 True."""
    whole = np.asarray(whole, float)
    on = (whole > LT.PEOPLE_FRACTION) & (whole <= LT.LIGHT_FRACTION)
    g = np.zeros(len(t), bool)
    run, last = 0, -np.inf
    for i in range(len(t)):
        run = run + 1 if on[i] else 0
        if run >= SEEN_RUN:
            last = t[i]
        g[i] = t[i] - last <= GUARD
    return g


def guard_from_people(t, people):
    """학습 7세션: people.csv의 사람 구간 [start_t, end_t + 5초]."""
    g = np.zeros(len(t), bool)
    for s, e, kind in people:
        if kind == "사람":
            g |= (t >= s) & (t <= e + PEOPLE_TAIL)
    return g


def aux_of(z, guard):
    return {"guard": np.asarray(guard, bool), "s05": slope_win(z, 15), "s1": slope_win(z, 30)}


def _alarm(t, score, k, aux, seen, fade, run=F.RUN, refractory=F.REFRACTORY):
    out, cnt, last = [], 0, -np.inf
    s = np.asarray(score, float)
    for i in range(len(t)):
        cnt = cnt + 1 if s[i] > k else 0
        if cnt >= run and t[i] - last >= refractory:
            if seen and aux["guard"][i] and aux["s05"][i] == aux["s05"][i] and aux["s05"][i] <= 0:
                continue
            if fade and t[i] - last < RE and aux["s1"][i] == aux["s1"][i] and aux["s1"][i] < 0:
                continue
            out.append(i)
            last = t[i]
    return np.array(out, int)


RULES = (("기존", lambda t, s, k, a: _alarm(t, s, k, a, False, False)),
         ("사라진 뒤 7.5초", lambda t, s, k, a: _alarm(t, s, k, a, True, False)),
         ("규칙 1", lambda t, s, k, a: _alarm(t, s, k, a, False, True)),
         ("규칙 1 + 사라진 뒤", lambda t, s, k, a: _alarm(t, s, k, a, True, True)),
         ("항상", lambda t, s, k, a: _alarm(t, s, k, a | {"guard": np.ones(len(t), bool)}, True, False)),
         ("규칙 1 + 항상", lambda t, s, k, a: _alarm(t, s, k, a | {"guard": np.ones(len(t), bool)}, True, True)))

# ---------------- 평가(정의 커밋 뒤에 붙임) ----------------
import csv  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import joblib  # noqa: E402
import eval_m0 as E  # noqa: E402
import m1  # noqa: E402
import build_raw  # noqa: E402
import features_int as FI  # noqa: E402
from unseen_eval import load_one, comb  # noqa: E402
from live_int import score as rf_score  # noqa: E402

for _s in (sys.stdout,):
    _s.reconfigure(errors="replace")
LV = REPO / "live_tests"
K = 0.5

# ---------------- A. 7세션 120회(중첩 교차검증 점수) ----------------
takes = build_raw.load_raw()
names = list(dict.fromkeys(tk["session"] for tk in takes))
fc = pickle.load(open(V2 / "cache" / "feat_v2nb8.pkl", "rb"))
oof = np.load(V2 / "out" / "v2nb8" / "oof_scores.npz")
PAIR = json.load(open(V2 / "out" / "v2nb8" / "summary.json", encoding="utf-8"))["PAIR"]
AUX, data = {}, []
for i, (tk, c) in enumerate(zip(takes, fc)):
    f = c["f"]
    k2, kh = PAIR[tk["session"]]
    sc = comb(oof[f"m2_{i}"], f["z_mean"], f["hold"], k2, np.inf if kh is None else kh)
    AUX[id(sc)] = aux_of(f["z_mean"], guard_from_people(tk["t"], tk["people"]))
    data.append((tk["session"], tk["t"], {"s": sc}, tk["cls"], tk["trials"]))
gfrac = np.mean(np.concatenate([a["guard"] for a in AUX.values()]))


def pooled(fn):
    E.alarm_times = lambda t, s, k: fn(t, s, k, AUX[id(s)])
    rows = [E.evaluate([d for d in data if d[0] == n], ks=[K], scores={"s": "s"}, keep_leads=True)[0] for n in names]
    r = m1.pool(rows)
    return (f"탐지 {int(r['detected_3s'])}/{int(r['trials'])}  리드 {np.median(r['leads']):.2f}초  "
            f"평상시 {int(r['fa_대기'] + r['fa_빈 장면'])}  교란 {int(r['fa_교란'])}  사람보임 {int(r['alarm_seen'])}")


print(f"[A. 7세션 120회, v2 M2H 중첩 교차검증 점수] (기록: 119/120, 1.51초, 평상시 9, 교란 25). 지킴 구간 = 전체 프레임의 {100 * gfrac:.1f}%")
for nm, fn in RULES:
    print(f"  {nm:<16}: {pooled(fn)}")
E.alarm_times = F.alarm_indices

# ---------------- B. 실시간 녹화(잠근 v2, 화면 움직임으로 지킴 구간) ----------------
mdl = joblib.load(V2 / "out" / "v2nb8" / "model_all.joblib")
rf = mdl["rf"]
rf.set_params(n_jobs=1)
_cache = {}


def live(folder):
    if folder not in _cache:
        meta, tk = load_one(LV / folder)
        t = tk["t"]
        f = FI.run(t, tk["lref"], tk["lc"], tk["px"], tk["glob"], hold=True, revert=True)[0]
        sc = comb(rf_score(rf, m1.inputs(f)), f["z_mean"], f["hold"], *mdl["pair_m2h"])
        whole = np.load(LV / folder / "free_video.npz")[f"whole_{tk['take']}"]
        assert len(whole) == len(t), (folder, len(whole), len(t))
        _cache[folder] = (t, sc, aux_of(f["z_mean"], guard_from_whole(t, whole)))
    return _cache[folder]


def alarms(folder, fn):
    t, sc, aux = live(folder)
    return (t - t[0])[fn(t, sc, K, aux)], t - t[0]


def inside(x, W):
    return np.array([any(s <= v < e for s, e in W) for v in x], bool) if len(x) else np.zeros(0, bool)


def fes_label(folder):
    t0 = float(next(csv.DictReader(open(LV / folder / "frames.csv", encoding="utf-8-sig")))["t_perf"])
    return [float(r["first_exposure_t"]) - t0 for r in csv.DictReader(open(REPO / "labels" / folder / "labels_영재.csv", encoding="utf-8-sig"))]


def fes_auto(folder, drop=()):
    fr = list(csv.DictReader(open(LV / folder / "frames.csv", encoding="utf-8-sig")))
    t0, at = float(fr[0]["t_perf"]), {r["frame"]: float(r["t_perf"]) for r in fr}
    return [at[r["frame"]] - t0 for r in csv.DictReader(open(LV / folder / "free_arrivals.csv", encoding="utf-8-sig"))
            if not any(abs(float(r["sec"]) - d) < 0.5 for d in drop)]


def count(ta, rel, fes, excl=(), end=None, pre=6.0):
    """unseen_p2s.py와 같은 세는 규칙: [30초, 끝-30초), 3초 안 = 탐지, 오경보 = 첫 노출 pre초 전~10초 뒤 밖, 뺄 구간 밖."""
    a1 = (rel[-1] if end is None else end) - 30.0
    keep = (ta >= 30.0) & (ta < a1) & ~inside(ta, list(excl))
    fes = [fe for fe in fes if 30.0 <= fe < a1]
    det, leads = 0, []
    for fe in fes:
        w = ta[(ta >= fe - 3.0) & (ta < fe)]
        if len(w):
            det += 1
            leads.append(fe - w.min())
        keep &= ~((ta >= fe - pre) & (ta < fe + 10.0))
    return det, len(fes), leads, int(keep.sum()), ta[keep]


print("\n[B. 실시간 녹화, 잠근 v2 M2H] 탐지(3초 안)/접근, 리드 중앙값, 오경보(세는 규칙은 각 평가 스크립트와 같음)")
# N1 지나가기(rule_fade.py와 같음)
d1 = "20261202_170644_hallD_live_N1"
WALK_OUT = [(44.8, 47.9), (166.2, 169.9), (299.3, 303.2)]
WALK_IN = [(107.9, 111.3), (235.1, 238.4)]
PASS1 = [(83.0, 86.7), (212.6, 215.6), (278.4, 282.4), (357.8, 362.4)]
for nm, fn in RULES:
    ta, rel = alarms(d1, fn)
    fes = fes_label(d1)
    EX = [(fe - 6.0, fe) for fe in fes] + [(s, e + 0.5) for s, e in WALK_OUT + WALK_IN] + [(s - 3.0, e + 0.5) for s, e in PASS1]
    keep = ta[(ta >= 30) & (ta < rel[-1] - 30) & ~inside(ta, EX)]
    det = sum(1 for fe in fes if np.any((ta >= fe - 3) & (ta < fe)))
    print(f"  N1 hallD 지나가기   {nm:<16}: 접근 {det}/3, 오경보 {len(keep)} (시각 {', '.join(f'{x:.0f}' for x in keep)})")
# N2 멀어지기(rule_fade.py와 같음)
d2 = "20261202_171949_hallD_live_N2"
DEP = [40.0, 80.0, 120.0, 160.0, 200.0, 253.0]
PASS2 = [(112.7, 116.7), (239.1, 242.8), (316.6, 319.6)]
for nm, fn in RULES:
    ta, rel = alarms(d2, fn)
    ta = ta[(ta >= 30) & (ta < rel[-1] - 30) & ~inside(ta, [(s - 3.0, e + 0.5) for s, e in PASS2])]
    st = sum(1 for x in ta if any(d <= x < d + 15 for d in DEP))
    rec = [x for x in ta if any(d + 15 <= x < (DEP[i + 1] if i + 1 < len(DEP) else rel[-1] - 30) for i, d in enumerate(DEP))]
    print(f"  N2 hallD 멀어지기   {nm:<16}: 서 있는 동안 {st}, 멀어짐 오경보 {len(rec)}")
# N2b 서 있다 멀어지기(eval_n2b.py와 같음)
d3 = "20261202_213353_hallB_N2b_live_N2b"
MEMO = [(40, 46, 57), (80, 86, 96), (120, 126, 136), (160, 166, 176), (200, 205, 215), (240, 245, 255)]
for nm, fn in RULES:
    ta, rel = alarms(d3, fn)
    END = rel[-1] - 30
    ta = ta[(ta >= 30) & (ta < END) & ~((ta >= 270) & (ta < 290))]
    held = sum(1 for _, b, c in MEMO if np.any((ta >= c - 4) & (ta < c)))
    aft = [float(round(x - c, 1)) for i, (_, _, c) in enumerate(MEMO) for x in ta if c <= x < (MEMO[i + 1][0] if i + 1 < len(MEMO) else END)]
    print(f"  N2b hallB 서 있다   {nm:<16}: 돌아서기 직전 4초 경보 {held}/6, 돌아선 뒤 오경보 {len(aft)} {aft}")

SETS = {
    "hallD 평소(12/2)": [("20261202_161040_hallD_live_P4", fes_label, [], None, 6.0),
                       ("20261202_162041_hallD_live_P4", fes_label, [(33.4, 40.8), (95.5, 102.7), (123.3, 130.8)], None, 6.0)],
    "hallB 첫 시험(11/21)": [("20261121_001508_hallB_live_P2", fes_auto, [], None, 6.0)],
    "hallC(11/27)": [("20261127_213959_hallA_live_P3", lambda d: fes_auto(d, (77.7,)), [], None, 6.0),
                     ("20261127_215811_hallA_live_P3", fes_auto, [], None, 6.0)],
    "P2S P1 평소": [("20261129_213645_hallB_live_P2S", fes_label, [(55.0, 62.0)], None, 6.0)],
    "P2S P3 지나간 직후": [("20261129_214143_hallB_live_P2S", fes_label, [], 250.0, 6.0)],
    "P2S P4 기준영역 가림": [("20261129_215218_hallB_live_P2S", fes_label, [], None, 6.0)],
    "P2S P5 서 있다 나옴": [("20261129_215918_hallB_live_P2S", fes_label, [], None, 25.0)],
    "P2S P6 붐빔": [("20261129_220554_hallB_live_P2S", fes_label, [(150.5, 157.0)], None, 6.0)],
    "P2S P8 빈 장면": [("20261129_221307_hallB_live_P2S", lambda d: [], [(65.0, 80.0)], None, 6.0)],
}
print("\n  묶음                 | " + " | ".join(nm for nm, _ in RULES) + "   (탐지/접근, 리드, 오경보)")
TOT = {nm: [0, 0, [], 0] for nm, _ in RULES}
for gname, recs in SETS.items():
    cells = []
    for nm, fn in RULES:
        det = n = fa = 0
        leads = []
        for folder, fget, excl, end, pre in recs:
            ta, rel = alarms(folder, fn)
            a, b, l, c, _ = count(ta, rel, fget(folder), excl, end, pre)
            det, n, fa = det + a, n + b, fa + c
            leads += l
        T = TOT[nm]
        T[0] += det; T[1] += n; T[2] += leads; T[3] += fa
        cells.append(f"{det}/{n} {np.median(leads) if leads else float('nan'):.2f}s 오경보 {fa}")
    print(f"  {gname:<20} | " + " | ".join(cells))
print("  합계                 | " + " | ".join(f"{T[0]}/{T[1]} {np.median(T[2]):.2f}s 오경보 {T[3]}" for T in TOT.values()))
