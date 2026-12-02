r"""시뮬레이션 1: 멈춘 뒤 얼마나 빨리 판단할 수 있나(준비 시간).

검출기(features.FeatureExtractor + 고정 M0/M1/M2)를 첫 노출 T초 전에 '처음 켠' 것처럼 상태를 비우고 시작해 평가한다.
저장소·C:\shadow_data에는 아무것도 쓰지 않는다(바이트코드도 끔). 결과는 이 스크립트 옆 out/ 폴더.
"""
import sys
sys.dont_write_bytecode = True
import csv
import json
import time
from pathlib import Path

import numpy as np

REPO = Path(r"<local path>")
sys.path.insert(0, str(REPO))
import eval_m0 as E          # noqa: E402
import features as F         # noqa: E402
import m1                    # noqa: E402
import m2                    # noqa: E402
from analyze_b import check_pilot_rows   # noqa: E402
from check_pilot import read_frames      # noqa: E402

OUT = Path(__file__).with_name("out")
OUT.mkdir(exist_ok=True)
ROOT = Path(r"C:\shadow_data")
THR = {"M0": 18.5, "M1": 4.2, "M2": 1.9}
TS = [1, 1.5, 2, 3, 4, 5, 6, 8, 10, 15]
DELTAS = [0.0, 1.0, 2.0]          # 출발 뒤 δ초에 켬
TW = [5.0, 10.0]
N_FA = 600
rng = np.random.default_rng(0)

for s in (sys.stdout, sys.stderr):
    s.reconfigure(errors="replace")

m1m, m2m = m1.M1Model.load(), m2.M2Model.load()
print("M1 thresholds", m1m.d["thresholds"], "M2 thresholds", m2m.d["thresholds"])


def scores(f):
    return {"M0": np.asarray(f["z_mean"], float), "M1": m1m.score(f), "M2": m2m.score(f)}


def fresh(t, lref, lc, px, i0, i1):
    feats, _ = F.run(t[i0:i1], lref[i0:i1], lc[i0:i1], px)
    return t[i0:i1], feats, scores(feats)


# ---------- 읽기 ----------
takes = []
t_load = time.perf_counter()
for name, labs in m1.SESSIONS.items():
    s = ROOT / name
    meta = json.loads((s / "session.json").read_text(encoding="utf-8"))
    px = meta["regions"]["cell_pixels"]
    rows = check_pilot_rows(E.labels_for(s, labs))
    events = check_pilot_rows(s / "events.csv")
    people = check_pilot_rows(s / "people.csv") if (s / "people.csv").exists() else []
    for tk in meta["takes"]:
        tkn = str(tk["take"])
        t, lref, lc = F.from_frames(read_frames(s / tk["frames_csv"]), len(px))
        f, _ = F.run(t, lref, lc, px)
        cls = E.frame_classes(s, tkn, t, events, rows, people)
        trials = [r for r in rows if r["take"] == tkn and r["invalid"] != "1" and r["status"] == "ok"]
        takes.append(dict(session=name, take=tkn, t=t, lref=lref, lc=lc, px=px, f=f, cls=cls, trials=trials, sc=scores(f)))
    print(f"  {name} 읽음 ({time.perf_counter() - t_load:.0f}s)", flush=True)

n_trials = sum(len(tk["trials"]) for tk in takes)
print("시행", n_trials)

# ---------- 재현 A: 녹화 전체 연속(원래 평가와 같은 방식), 고정 모델·기준 ----------
data = [(tk["session"], tk["t"], {"M0": tk["sc"]["M0"], "M1": tk["sc"]["M1"], "M2": tk["sc"]["M2"]}, tk["cls"], tk["trials"])
        for tk in takes]
print("\n[재현 A] 녹화 전체 연속, 고정 모델(7세션 전체 학습)·고정 기준 -> 학습 데이터 위 평가라 낙관적")
refA = {}
for m, k in THR.items():
    r = E.evaluate(data, ks=[k], scores={m: m})[0]
    refA[m] = r
    print(f"  {m} k={k}: 탐지 {r['detected_3s']}/{r['trials']}, 접근 중 경보 {r['approach_alarm']}, 리드 중앙값 {r['lead_median']:.2f}, "
          f"3초보다 이른 {r['early_alarm']}, 오경보 대기 {r['fa_대기']} 빈장면 {r['fa_빈 장면']} 교란 {r['fa_교란']} "
          f"(평상시 {60 * (r['h_대기'] + r['h_빈 장면']):.1f}분, 교란 {60 * r['h_교란']:.1f}분)")


# ---------- 시행별 새로 켜기 ----------
def eval_trial(tk, r, t_on):
    t = tk["t"]
    s_t, fe = float(r["start_t"]), float(r["first_exposure_t"])
    clipped = t_on < t[0]
    i0 = int(np.searchsorted(t, t_on))
    i1 = int(np.searchsorted(t, fe))            # 첫 노출 전 프레임까지
    out = {"clipped": clipped, "on_after_start": t_on > s_t, "prev_visible": False}
    # 켠 구간이 앞 시행의 보임·복귀(첫 노출 ~ +10초)와 겹치나
    out["prev_visible"] = bool(np.any(tk["cls"][i0:i1] == "보임·복귀"))
    if i1 - i0 < 1:
        for m in THR:
            out[m] = dict(det=False, lead=np.nan, pre=0)
        out["first_valid"] = {m: np.nan for m in THR}
        return out
    ts, feats, sc = fresh(t, tk["lref"], tk["lc"], tk["px"], i0, i1)
    out["first_valid"] = {}
    for m, k in THR.items():
        v = ~np.isnan(sc[m])
        out["first_valid"][m] = float(ts[v][0] - ts[0]) if v.any() else np.nan
        idx = F.alarm_indices(ts, sc[m], k)
        ta = ts[idx]
        appr = ta[(ta >= s_t) & (ta < fe)]
        out[m] = dict(det=bool(np.any((ta >= fe - E.WINDOW) & (ta < fe))),
                      lead=float(fe - appr[0]) if len(appr) else np.nan,
                      pre=int(np.sum(ta < s_t)))
    return out


def summarize(label, res):
    row = {"setting": label, "n": len(res), "clipped": sum(x["clipped"] for x in res),
           "on_after_start": sum(x["on_after_start"] for x in res), "prev_visible": sum(x["prev_visible"] for x in res)}
    for m in THR:
        leads = [x[m]["lead"] for x in res if x[m]["lead"] == x[m]["lead"]]
        row[f"{m}_det"] = sum(x[m]["det"] for x in res)
        row[f"{m}_appr"] = len(leads)
        row[f"{m}_lead_med"] = float(np.median(leads)) if leads else np.nan
        row[f"{m}_pre_alarm"] = sum(x[m]["pre"] for x in res)
        # 출발 뒤에 켠 시행만
        sub = [x for x in res if x["on_after_start"]]
        row[f"{m}_det_after"] = sum(x[m]["det"] for x in sub)
        fv = [x["first_valid"][m] for x in res if x["first_valid"][m] == x["first_valid"][m]]
        row[f"{m}_first_valid_med"] = float(np.median(fv)) if fv else np.nan
    return row


walks = [float(r["first_exposure_t"]) - float(r["start_t"]) for tk in takes for r in tk["trials"]]
print(f"\n출발~첫 노출 시간: 중앙값 {np.median(walks):.2f}s, 범위 {min(walks):.2f}~{max(walks):.2f}s, "
      f"분위 25/75 {np.percentile(walks, 25):.2f}/{np.percentile(walks, 75):.2f}")

settings = [(f"T={T}", lambda r, T=T: float(r["first_exposure_t"]) - T) for T in TS]
settings.append(("출발20s전", lambda r: float(r["start_t"]) - 20.0))
settings += [(f"출발+{d:g}s", lambda r, d=d: float(r["start_t"]) + d) for d in DELTAS]

summary, per_trial = [], []
for label, fn in settings:
    t0 = time.perf_counter()
    res = []
    for tk in takes:
        for r in tk["trials"]:
            x = eval_trial(tk, r, fn(r))
            res.append(x)
            per_trial.append({"setting": label, "session": tk["session"], "take": tk["take"], "trial": r["trial_no"],
                              "walk_s": float(r["first_exposure_t"]) - float(r["start_t"]), "speed": r["speed"], "path": r["path"],
                              "clipped": x["clipped"], "on_after_start": x["on_after_start"], "prev_visible": x["prev_visible"],
                              **{f"{m}_det": x[m]["det"] for m in THR}, **{f"{m}_lead": x[m]["lead"] for m in THR},
                              **{f"{m}_pre": x[m]["pre"] for m in THR}})
    row = summarize(label, res)
    summary.append(row)
    print(f"  {label:<10} n={row['n']} 잘림{row['clipped']} 출발후켬{row['on_after_start']} 앞시행보임겹침{row['prev_visible']} | "
          + " | ".join(f"{m} 탐지 {row[f'{m}_det']} 접근경보 {row[f'{m}_appr']} 리드 {row[f'{m}_lead_med']:.2f} "
                       f"출발전경보 {row[f'{m}_pre_alarm']} (출발후켬 중 탐지 {row[f'{m}_det_after']}) 첫점수 {row[f'{m}_first_valid_med']:.2f}s"
                       for m in THR)
          + f"  ({time.perf_counter() - t0:.0f}s)", flush=True)


def write(path, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


write(OUT / "sim1_summary.csv", summary)
write(OUT / "sim1_per_trial.csv", per_trial)

# ---------- 켠 직후 헛경보: 대기·빈 장면에서 무작위로 켬 ----------
print("\n[켠 직후 헛경보] 대기·빈 장면(사람 보임·조명 바꿈·교란 제외) 안에서 무작위 시각에 켬")
cand = []        # (take 번호, 켠 프레임 번호, 끝 프레임 번호)
for ti, tk in enumerate(takes):
    t, ok = tk["t"], np.isin(tk["cls"], ["대기", "빈 장면"])
    bad = np.r_[0, np.cumsum(~ok)]        # 구간 안 비적격 프레임 수
    i_end = np.searchsorted(t, t + max(TW), side="left")
    valid = (i_end < len(t)) & ((bad[np.minimum(i_end + 1, len(t))] - bad[np.arange(len(t))]) == 0)
    for i in np.flatnonzero(valid):
        cand.append((ti, i, i_end[i]))
tot_min = len(cand) / 30 / 60
print(f"  켤 수 있는 시각(창 {max(TW):g}s 전체가 대기·빈 장면): 약 {tot_min:.1f}분어치 프레임")
pick = rng.choice(len(cand), size=min(N_FA, len(cand)), replace=False)
fa_rows = []
cont_alarm = {}
for ti, tk in enumerate(takes):
    cont_alarm[ti] = {m: tk["t"][F.alarm_indices(tk["t"], tk["sc"][m], k)] for m, k in THR.items()}
t0 = time.perf_counter()
for j in pick:
    ti, i0, i1 = cand[j]
    tk = takes[ti]
    ts, feats, sc = fresh(tk["t"], tk["lref"], tk["lc"], tk["px"], i0, i1 + 1)
    t_on = ts[0]
    row = {"session": tk["session"], "take": tk["take"], "t_on_from_take_start": round(float(t_on - tk["t"][0]), 2),
           "class_at_on": tk["cls"][i0]}
    for m, k in THR.items():
        ta = ts[F.alarm_indices(ts, sc[m], k)]
        ca = cont_alarm[ti][m]
        for w in TW:
            row[f"{m}_fresh_{w:g}"] = bool(np.any(ta < t_on + w))
            row[f"{m}_cont_{w:g}"] = bool(np.any((ca >= t_on) & (ca < t_on + w)))
        row[f"{m}_fresh_first"] = float(ta[0] - t_on) if len(ta) else np.nan
    fa_rows.append(row)
print(f"  {len(fa_rows)}회 시뮬레이션 ({time.perf_counter() - t0:.0f}s)")
write(OUT / "sim1_fa_random_on.csv", fa_rows)
for m in THR:
    cells = []
    for w in TW:
        a = sum(r[f"{m}_fresh_{w:g}"] for r in fa_rows)
        b = sum(r[f"{m}_cont_{w:g}"] for r in fa_rows)
        cells.append(f"첫 {w:g}s: 새로 켬 {a}/{len(fa_rows)} vs 계속 켜둠 {b}/{len(fa_rows)}")
    ff = [r[f"{m}_fresh_first"] for r in fa_rows if r[f"{m}_fresh_first"] == r[f"{m}_fresh_first"]]
    print(f"  {m}: " + " ; ".join(cells) + (f" ; 새로 켬 경보 시각(켠 뒤 s) {sorted(round(x, 2) for x in ff)}" if ff else ""))
by_sess = {}
for r in fa_rows:
    by_sess.setdefault(r["session"], []).append(r)
for sname, rs in by_sess.items():
    print(f"   {sname}: n={len(rs)} " + " ".join(f"{m} {sum(r[f'{m}_fresh_10'] for r in rs)}" for m in THR))
print(f"\n전체 {time.perf_counter() - t_load:.0f}s")
