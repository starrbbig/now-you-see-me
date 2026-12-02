r"""M0(적응 임계값) 평가 (CLAUDE.md 6-4, 6-5). 녹화를 처음부터 재생하듯 features.py로 특징을 내고 경보를 센다.

M0 = z(기준선보다 어두운 정도 ÷ 최근 노이즈)가 k를 3프레임 연속 넘으면 경보, 그 뒤 3초 재경보 금지(features.Alarm).
점수는 두 가지를 같이 본다: 격자 평균 z, 가장 어두운 칸 z.

녹화 안의 구간(앞에 있을수록 우선)
  접근       출발(s) ~ 첫 노출. 여기서 울린 첫 경보로 리드를 잰다. 6-5의 탐지는 "첫 노출 전 3초 안"이라 따로 센다.
  보임·복귀  첫 노출 ~ VISIBLE초 뒤. 사람이 보이거나 막 돌아가는 중이라 세지 않는다.
  무효       x 시행의 출발 ~ INVALID초 뒤. 세지 않는다.
             x 시행은 라벨 파일에 없으므로 events.csv의 trial_invalid로 찾는다(11/27 사후 수정, final/README.md 8절 7번).
             유효한 라벨이 있는 시행은 x가 있어도 유효다(10/28 B 3번: trial_fix.csv로 유효로 되돌림).
  스윕       정지 스윕(앞뒤 SWEEP_PAD초). 숨은 복도에 사람이 서 있으니 라벨 0이 아니다. 세지 않는다.
  교란       d 시작 ~ 끝(라벨 0)
  빈 장면    시행이 있는 녹화의 첫 스윕 전, 시행이 없는 녹화의 교란 밖(라벨 0)
  대기       그 밖(앞 시행이 끝나고 다음 출발까지, 출발점에 서 있는 시간 포함, 라벨 0)
  조명 바꿈  대기·빈 장면 중 l(스탠드 끔/켬) LAMP_BEFORE초 전 ~ LAMP_AFTER초 뒤. 스탠드 세기를 재려고 일부러 한 단계라 세지 않는다
  사람 보임  대기·빈 장면 중 다른 사람(행인·팀원)이 화면에 보인 시간(세션 폴더 people.csv, label_tool.py --people).
             세지 않는다(6-2). 교란은 사람이 보이는 것까지 일부러 만든 네거티브라 그대로 센다
조명 바꿈·사람 보임에서 울린 경보는 세지 않고 표 끝에 따로 보여 준다.
오경보율(시간당)은 라벨 0 구간 길이로 나눈다. 긴 빈 장면 E·EL을 찍기 전까지의 임시 값이다.

    python eval_m0.py --session C:\shadow_data\20261028_1531_hallA_B C:\shadow_data\20261029_1025_hallA_B --labels 진석_재검 진석
    python eval_m0.py ... --check      1단계 특징 점검(시행별 z, 그래프 m0_features.png)
--labels는 세션마다 앞에서부터 있는 파일을 쓴다(위 예: 10/28 B는 진석_재검, 나머지는 진석).
결과: --out 폴더(생략하면 첫 세션 폴더)의 m0_alarms.csv(k별 요약), --check면 m0_features.csv·png
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

from analyze_b import check_pilot_rows, first_run, pick_labels
from check_pilot import plt, read_frames
from features import BASE, MAX_FREEZE, alarm_indices, from_frames, run

K_CHECK = 5.0               # --check 비교용: analyze_b.py의 5σ
KS = [5, 8, 12, 20, 30, 50]  # 볼 k
SCORES = {"z_mean": "격자 평균", "z_max": "가장 어두운 칸"}
VISIBLE = 10.0              # 첫 노출 뒤 세지 않는 시간(초) [Claude 판단]
INVALID = 20.0              # x 시행을 세지 않는 시간(초) [Claude 판단]
SWEEP_PAD = 5.0             # 정지 스윕 앞뒤 여유(초)
WINDOW = 3.0                # 6-5: 첫 노출 전 이 시간 안의 경보 = 탐지
LAMP_BEFORE = 2.0           # l 전: 스탠드로 걸어가는 사람이 이미 바닥을 바꾼다 [Claude 판단]
LAMP_AFTER = MAX_FREEZE + BASE   # l 뒤: 기준선이 멈출 수 있는 최대 시간 + 기준선을 다시 채우는 시간
NEGATIVE = ["대기", "빈 장면", "교란"]   # 라벨 0
# notes.txt·진행상황.md에만 적힌 구간(키를 안 눌러 events.csv에 없음). (세션, 녹화, 녹화 시작 뒤 초부터, 까지, 종류)
NOTES = [("20261028_1531_hallA_B", "1", 0, np.inf, "제외"),   # 행인이 지나가 끊은 녹화
         ("20261028_1531_hallA_B", "3", 0, np.inf, "교란"),   # d 없이 녹화 전체가 교란
         ("20261029_1527_hallA_S2L", "1", 0, np.inf, "제외"),  # 헛녹화(33초, 영재가 제외라 적음)
         ("20261029_1655_hallA_S2", "1", 0, np.inf, "제외"),   # 재시작 전 녹화(53초, 영재가 제외라 적음)
         ("20261029_1655_hallA_S2", "3", 163, np.inf, "제외")]  # 교란 녹화 163초~끝에 숨은 복도 접근이 섞임


def labels_for(session, names):
    for name in names or []:
        if (session / f"labels_{name}.csv").exists():
            return session / f"labels_{name}.csv"
    return pick_labels(session, None)


def load_session(session):
    """녹화(take)마다 (시각, 특징, extractor, 프레임당 처리 시간 ms)."""
    meta = json.loads((session / "session.json").read_text(encoding="utf-8"))
    px = meta["regions"]["cell_pixels"]
    takes = {}
    for tk in meta["takes"]:
        t, lref, lcells = from_frames(read_frames(session / tk["frames_csv"]), len(px))
        t0 = time.perf_counter()
        feats, fx = run(t, lref, lcells, px)
        takes[str(tk["take"])] = (t, feats, fx, 1000 * (time.perf_counter() - t0) / max(1, len(t)))
    return meta, takes


def frame_classes(session, take, t, events, rows, people=()):
    """프레임마다 구간 종류(문자열 배열). 낮은 우선순위부터 칠하고 높은 것으로 덮는다."""
    cls = np.full(len(t), "대기", dtype=object)
    ev = [e for e in events if e["take"] == take]
    trials = [r for r in rows if r["take"] == take]
    sweeps = [float(e["t_perf"]) for e in ev if e["event"] == "sweep"]
    if not trials:
        cls[:] = "빈 장면"
    elif sweeps:
        cls[t < min(sweeps) - SWEEP_PAD] = "빈 장면"
    starts = [float(e["t_perf"]) for e in ev if e["event"] == "disturb" and e["value"] == "start"]
    ends = [float(e["t_perf"]) for e in ev if e["event"] == "disturb" and e["value"] == "end"]
    for a, b in zip(starts, ends + [np.inf] * (len(starts) - len(ends))):
        cls[(t >= a) & (t < b)] = "교란"
    if sweeps:
        cls[(t >= min(sweeps) - SWEEP_PAD) & (t < max(sweeps) + 3 + SWEEP_PAD)] = "스윕"
    for r in trials:
        s_t = float(r["start_t"])
        if r["invalid"] == "1" or r["status"] != "ok":
            cls[(t >= s_t) & (t < s_t + INVALID)] = "무효"
        else:
            fe_t = float(r["first_exposure_t"])
            cls[(t >= fe_t) & (t < fe_t + VISIBLE)] = "보임·복귀"
            cls[(t >= s_t) & (t < fe_t)] = "접근"
    # x(무효) 시행은 라벨 파일에 아예 없어서 위 줄로는 한 번도 칠해지지 않았다(11/24 검토에서 발견, 11/27 사후 수정).
    # events.csv의 trial_invalid로 찾고, 같은 번호의 출발부터 INVALID초를 무효로 칠한다.
    labeled = {r["trial_no"] for r in trials if r["invalid"] != "1" and r["status"] == "ok"}
    start_of = {e["trial_no"]: float(e["t_perf"]) for e in ev if e["event"] == "trial_start"}
    for e in ev:
        no = e["trial_no"]
        if e["event"] == "trial_invalid" and no not in labeled and no in start_of:
            s_t = start_of[no]
            cls[(t >= s_t) & (t < s_t + INVALID)] = "무효"
    for name, tk, a, b, kind in NOTES:
        if name == session.name and tk == take:
            cls[(t - t[0] >= a) & (t - t[0] < b)] = kind
    # 스탠드를 끄면 바닥 전체가 한꺼번에 어두워져 기준선이 멈춘 동안 경보가 되풀이된다
    # (10/31 영재 4세션 k 12: 빈 장면 오경보 11개 중 7개가 끈 뒤 2~9초). 켜는 것은 밝아지는 쪽이라 울리지 않지만 같이 뺀다
    for e in ev:
        if e["event"] == "lamp":
            lt = float(e["t_perf"])
            cls[(t >= lt - LAMP_BEFORE) & (t < lt + LAMP_AFTER) & np.isin(cls, ["대기", "빈 장면"])] = "조명 바꿈"
    # 걷는 사람 말고 다른 사람(행인·팀원)이 화면에 보인 시간. 교란은 사람이 보이는 것까지 일부러 만든 네거티브라 그대로 센다.
    # "큰 변화"(화면 30% 넘게 바뀜)도 뺀다: 대기 중에 나온 것은 눈으로 보니 카메라 바로 앞을 지나는 사람이었다(10/31)
    seen = np.zeros(len(t), bool)
    for p in people:
        if p["take"] == take:
            seen[(t >= float(p["start_t"])) & (t <= float(p["end_t"]))] = True
    cls[seen & np.isin(cls, ["대기", "빈 장면"])] = "사람 보임"
    return cls


def alarm_times(t, score, k):
    return alarm_indices(t, score, k)   # features.Alarm을 프레임마다 부른 것과 같은 결과(빠른 판)


def evaluate(data, ks=KS, scores=SCORES, keep_leads=False):
    """k·점수별 탐지와 오경보. data = [(세션 이름, t, 특징, 구간, 시행 행들)] (녹화마다).
    scores = 볼 점수 이름(특징 dict의 키). keep_leads면 시행별 리드 목록도 돌려준다(m1.py가 여러 겹을 합칠 때)."""
    out = []
    for key in scores:
        for k in ks:
            hits, in_win, leads, early = 0, 0, [], 0
            fa = dict.fromkeys(NEGATIVE, 0)
            hours = dict.fromkeys(NEGATIVE, 0.0)
            n_trials, seen, lamp = 0, 0, 0
            for _, t, f, cls, trials in data:
                ok = ~np.isnan(f[key])
                dt = np.diff(t, append=t[-1])
                for c in NEGATIVE:
                    hours[c] += dt[ok & (cls == c)].sum() / 3600
                idx = alarm_times(t, f[key], k)
                for c in NEGATIVE:
                    fa[c] += int(np.sum(cls[idx] == c))
                seen += int(np.sum(cls[idx] == "사람 보임"))
                lamp += int(np.sum(cls[idx] == "조명 바꿈"))
                ta = t[idx]
                for r in trials:
                    s_t, fe_t = float(r["start_t"]), float(r["first_exposure_t"])
                    n_trials += 1
                    a = ta[(ta >= s_t) & (ta < fe_t)]
                    if len(a):
                        hits += 1
                        leads.append(fe_t - a[0])
                        early += int(np.any(a < fe_t - WINDOW))
                    in_win += int(np.any((ta >= fe_t - WINDOW) & (ta < fe_t)))
            total_h = sum(hours.values())
            out.append(({"leads": leads} if keep_leads else {}) |
                       {"score": key, "k": k, "trials": n_trials, "approach_alarm": hits, "detected_3s": in_win,
                        "early_alarm": early, "lead_median": float(np.median(leads)) if leads else None,
                        "lead_min": min(leads) if leads else None, "lead_max": max(leads) if leads else None,
                        **{f"fa_{c}": fa[c] for c in NEGATIVE}, **{f"h_{c}": hours[c] for c in NEGATIVE},
                        "alarm_seen": seen, "alarm_lamp": lamp,
                        "fa_per_h": sum(fa.values()) / total_h if total_h else None})
    return out


def check_trial(t, f, row):
    s_t, fe_t = float(row["start_t"]), float(row["first_exposure_t"])
    win = np.where((t >= s_t) & (t < fe_t))[0]
    pre = (t >= s_t - 3) & (t < s_t)
    at = int(np.searchsorted(t, fe_t))
    out = {"walk_s": fe_t - s_t, "zmax_mean": np.nanmax(f["z_mean"][win]), "zmax_cell": np.nanmax(f["z_max"][win]),
           "dropmax_mean_pct": 100 * np.nanmax(f["drop_mean"][win]), "dropmax_cell_pct": 100 * np.nanmax(f["drop_max"][win]),
           "sigma_mean_pct": 100 * f["sigma_mean"][max(0, win[0] - 1)],
           "frozen_at_fe": bool(f["frozen"][min(at, len(t) - 1)] == 1),
           "pre_zmax_mean": np.nanmax(f["z_mean"][pre]) if pre.any() else np.nan,
           "pre_zmax_cell": np.nanmax(f["z_max"][pre]) if pre.any() else np.nan}
    for key, col in (("lead_mean", "z_mean"), ("lead_cell", "z_max")):
        cross = first_run(f[col][win] > K_CHECK, win)
        out[key] = float(fe_t - t[cross]) if cross is not None else None
    seg = (t >= fe_t - 6) & (t <= fe_t + 1)
    out["curve"] = (t[seg] - fe_t, f["z_mean"][seg], f["z_max"][seg])
    return out


def save_plot(path, results, example):
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.6), gridspec_kw={"width_ratios": [2, 2, 2.4]})
    colors = {}
    for r in results:
        c = colors.setdefault(r["session"], f"C{len(colors)}")
        x, zm, zc = r["curve"]
        ax[0].plot(x, np.clip(zm, -10, 60), lw=0.9, alpha=0.7, color=c)
        ax[1].plot(x, np.clip(zc, -10, 60), lw=0.9, alpha=0.7, color=c)
    for i, title in enumerate(["격자 평균 z", "가장 어두운 칸 z"]):
        ax[i].axhline(K_CHECK, color="#555", ls="--", lw=0.9)
        ax[i].axvline(0, color="#555", lw=0.9)
        ax[i].set_xlabel("첫 노출 기준 시간(초)")
        ax[i].set_ylabel("기준선보다 어두운 정도(σ의 몇 배, 60에서 자름)")
        ax[i].set_title(title)
        ax[i].grid(alpha=0.3)
    for s, c in colors.items():
        ax[0].plot([], [], color=c, label=s)
    ax[0].legend(fontsize=8, loc="upper left")
    t, f, row = example
    s_t, fe_t = float(row["start_t"]), float(row["first_exposure_t"])
    seg = (t >= s_t - 15) & (t <= fe_t + 12)
    x = t[seg] - fe_t
    ax[2].plot(x, 100 * f["drop_mean"][seg], lw=1, label="격자 평균 drop(%)")
    ax[2].plot(x, 100 * f["drop_max"][seg], lw=1, label="가장 많이 떨어진 칸 drop(%)")
    fr = f["frozen"][seg] == 1
    ax[2].fill_between(x, 0, 1, where=fr, transform=ax[2].get_xaxis_transform(), color="#999", alpha=0.25,
                       label="기준선 갱신 멈춤")
    before = x < 0
    ax[2].set_ylim(-2, 1.15 * 100 * max(0.01, np.nanmax(f["drop_max"][seg][before])))
    ax[2].axvline(s_t - fe_t, color="#2a7", lw=0.9, label="출발(s)")
    ax[2].axvline(0, color="#555", lw=0.9, label="첫 노출")
    ax[2].set_xlabel("첫 노출 기준 시간(초)")
    ax[2].set_title(f"예: {row['session']} 시행 {row['trial_no']} ({row['walker']}, {row['speed']}, {row['path']})")
    ax[2].grid(alpha=0.3)
    ax[2].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def print_check(sessions_data, out_dir):
    results, out_rows, example = [], [], None
    print("녹화별 특징 점검")
    print("  세션                     녹화   프레임   σ 격자평균  σ 칸(중앙)  갱신 멈춤  다시 갱신  처리(ms/프레임)")
    for session, takes, rows in sessions_data:
        for tk, (t, f, fx, ms) in takes.items():
            ok = ~np.isnan(f["z_mean"])
            free = ok & (f["frozen"] == 0)
            print(f"  {session.name:<24} {tk:>4} {len(t):8d}   "
                  + (f"{100 * np.median(f['sigma_mean'][free]):8.4f}%  {100 * np.median(f['sigma_cell'][free]):8.4f}%  "
                     f"{100 * np.mean(f['frozen'][ok] == 1):7.1f}%  {fx.forced:7d}" if free.any() else "  (짧아서 기준선 없음)")
                  + f"     {ms:6.3f}")
        for row in sorted(rows, key=lambda r: int(r["trial_no"])):
            if row["invalid"] == "1" or row["status"] != "ok":
                continue
            t, f, _, _ = takes[row["take"]]
            row = row | {"session": session.name}
            r = check_trial(t, f, row) | {"session": session.name}
            results.append(r)
            out_rows.append({k: row[k] for k in ("session", "trial_no", "walker", "speed", "path")}
                            | {k: v for k, v in r.items() if k not in ("curve", "session")})
            if example is None:
                example = (t, f, row)

    print("\n시행별(출발 ~ 첫 노출 전)")
    print("  세션                     시행  걷는 사람 속도   경로    σ(%)    최대 z 격자/칸      5σ 리드 격자/칸   첫 노출 때 멈춤  출발 전 3초 최대 z 격자/칸")
    for o in out_rows:
        lm = f"{o['lead_mean']:5.2f}" if o["lead_mean"] is not None else "  -  "
        lc = f"{o['lead_cell']:5.2f}" if o["lead_cell"] is not None else "  -  "
        print(f"  {o['session']:<24} {o['trial_no']:>4}  {o['walker']:<6} {o['speed']:<5} {o['path']:<5} "
              f"{o['sigma_mean_pct']:7.4f}  {o['zmax_mean']:7.1f} / {o['zmax_cell']:7.1f}   {lm} / {lc}       "
              f"{'O' if o['frozen_at_fe'] else 'X'}          {o['pre_zmax_mean']:6.1f} / {o['pre_zmax_cell']:6.1f}")

    print("\n요약")
    for name in [s.name for s, _, _ in sessions_data] + ["전체"]:
        g = [o for o in out_rows if name in ("전체", o["session"])]
        if not g:
            continue
        lm = [o["lead_mean"] for o in g if o["lead_mean"] is not None]
        lc = [o["lead_cell"] for o in g if o["lead_cell"] is not None]
        print(f"  {name:<24} {len(g):2d}회  5σ 넘음 격자 {len(lm):2d}회"
              + (f"(리드 중앙값 {np.median(lm):.2f}초, {min(lm):.2f}~{max(lm):.2f})" if lm else "")
              + f", 칸 {len(lc):2d}회" + (f"(중앙값 {np.median(lc):.2f}초)" if lc else "")
              + f", 첫 노출 때 기준선 멈춤 {sum(o['frozen_at_fe'] for o in g)}회"
              + f", 출발 전 3초에 z>5 격자 {sum(o['pre_zmax_mean'] > K_CHECK for o in g)}회·칸 {sum(o['pre_zmax_cell'] > K_CHECK for o in g)}회")

    fields = ["session", "trial_no", "walker", "speed", "path", "walk_s", "sigma_mean_pct", "zmax_mean", "zmax_cell",
              "dropmax_mean_pct", "dropmax_cell_pct", "lead_mean", "lead_cell", "frozen_at_fe",
              "pre_zmax_mean", "pre_zmax_cell"]
    with open(out_dir / "m0_features.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(out_rows)
    print(f"\n표: {out_dir / 'm0_features.csv'}")
    if plt is not None and results:
        save_plot(out_dir / "m0_features.png", results, example)
        print(f"그래프: {out_dir / 'm0_features.png'}")


def print_alarms(data, out_dir):
    hours = {c: 0.0 for c in NEGATIVE}
    for _, t, f, cls, _ in data:
        ok = ~np.isnan(f["z_mean"])
        dt = np.diff(t, append=t[-1])
        for c in NEGATIVE:
            hours[c] += dt[ok & (cls == c)].sum() / 3600
    print("라벨 0 구간 길이: " + ", ".join(f"{c} {60 * h:.1f}분" for c, h in hours.items())
          + f" (합계 {60 * sum(hours.values()):.1f}분)")
    res = evaluate(data)
    n = res[0]["trials"]
    for key, name in SCORES.items():
        print(f"\n[{name} z]  k = 기준(σ의 몇 배). 시행 {n}회")
        print("     k   접근 중 경보   첫 노출 전 3초 안   3초보다 이른 경보   리드 중앙값(최소~최대)    오경보: 대기 / 빈 장면 / 교란   시간당   안 셈: 사람 보임 / 조명 바꿈")
        for r in res:
            if r["score"] != key:
                continue
            lead = (f"{r['lead_median']:4.2f}초 ({r['lead_min']:.2f}~{r['lead_max']:.2f})" if r["lead_median"] is not None
                    else "      -          ")
            print(f"  {r['k']:4g}     {r['approach_alarm']:3d}/{n}          {r['detected_3s']:3d}/{n}              {r['early_alarm']:3d}"
                  f"          {lead:<22}   {r['fa_대기']:4d} / {r['fa_빈 장면']:4d} / {r['fa_교란']:4d}     {r['fa_per_h']:6.1f}"
                  f"            {r['alarm_seen']:4d} / {r['alarm_lamp']:4d}")
    fields = list(res[0].keys())
    with open(out_dir / "m0_alarms.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(res)
    print(f"\n표: {out_dir / 'm0_alarms.csv'}")


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")
    p = argparse.ArgumentParser(description="M0 평가")
    p.add_argument("--session", nargs="+", required=True, help="세션 폴더(여러 개면 합쳐서)")
    p.add_argument("--labels", nargs="+", default=None, help="라벨 파일 이름 부분, 세션마다 앞에서부터 있는 것을 씀")
    p.add_argument("--out", default=None, help="결과 폴더(생략하면 첫 세션 폴더)")
    p.add_argument("--check", action="store_true", help="1단계 특징 점검만")
    a = p.parse_args()
    sessions = [Path(s) for s in a.session]
    out_dir = Path(a.out) if a.out else sessions[0]
    out_dir.mkdir(parents=True, exist_ok=True)

    sessions_data, data = [], []
    for session in sessions:
        labels_path = labels_for(session, a.labels)
        print(f"세션: {session.name}  라벨 {labels_path.name}")
        _, takes = load_session(session)
        rows = check_pilot_rows(labels_path)
        events = check_pilot_rows(session / "events.csv")
        people = check_pilot_rows(session / "people.csv") if (session / "people.csv").exists() else []
        if not people:
            print("  people.csv가 없어 다른 사람이 보인 시간을 빼지 못합니다(label_tool.py --people).")
        sessions_data.append((session, takes, rows))
        for tk, (t, f, _, _) in takes.items():
            cls = frame_classes(session, tk, t, events, rows, people)
            valid = [r for r in rows if r["take"] == tk and r["invalid"] != "1" and r["status"] == "ok"]
            data.append((session.name, t, f, cls, valid))
    print()
    if a.check:
        print_check(sessions_data, out_dir)
    else:
        print_alarms(data, out_dir)


if __name__ == "__main__":
    main()
