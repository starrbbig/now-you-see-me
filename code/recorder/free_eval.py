r"""자유 녹화 분석 (2026-11-02). 순서표·s 키 없이 자유롭게 찍은 녹화에서 고정 모델 M0·M1·M2가 얼마나 잘 울렸는지 숫자로 낸다.

녹화: recorder.py로 찍은 세션 폴더(--detect가 있든 없든, 조건 코드는 상관없다). 점수는 frames.csv로 다시 계산한다
      (녹화 중 live_scores*.csv와 같은 값이다. 있으면 경보가 같은 프레임인지 맞춰 본다).
모델·기준: 7세션으로 고정한 것(평상시 12/h. M0 k = live_detect.M0_K, M1·M2 = 모델 파일의 thresholds). 여기서는 아무것도 학습하거나 고르지 않는다.

정답(첫 노출)은 영상에서 자동으로 찾는다. 평가에만 쓰고 입력으로 쓰지 않는다(6-2).
  진입 영역(아래 끝을 바닥 y=480까지 늘림, 10/29 결정)이 0.5초 전까지의 모습과 '몸'만큼 달라진 첫 프레임(3프레임 연속,
  label_tool.find_candidate와 같은 기준). 그 직전 CLEAR초 동안 화면 어디에서도 사람이 움직이지 않았고 진입 영역도 조용했을 때만
  "숨은 복도에서 나옴"으로 센다. 화면에 있던 사람이 숨은 복도로 돌아가거나 진입 영역 앞에서 서성이는 것을 빼려고다.
  화면 움직임은 label_tool --people과 같은 기준이다. 가만히 서 있던 사람은 못 잡으므로 free_arrivals.png로 눈으로 확인한다.
평가는 6-5 그대로: 첫 노출 전 3초 안의 경보 = 탐지. 리드 = 접근(첫 노출 전 APPROACH초) 안의 첫 경보부터 첫 노출까지(eval_m0의 접근과 같게).
녹화 안의 구간(아래 것이 위 것을 덮는다)
  평상시     그 밖. 여기서 울리면 오경보
  교란       d 시작 ~ 끝. 오경보로 따로 센다
  사람 보임  평상시 중 누군가 화면에서 움직인 동안(+ PEOPLE_HOLD, PEOPLE_AFTER). 세지 않는다(6-2)
  조명 바꿈  평상시 중 l 앞뒤(eval_m0와 같은 길이). 세지 않는다
  접근       첫 노출 전 APPROACH초. 3초보다 먼저 울린 것은 '일찍'으로 따로 센다(오경보 아님)
  보임·복귀  첫 노출 ~ VISIBLE초 뒤. 세지 않는다
  제외       녹화 처음·끝 EDGE초(r을 누르고 떠나거나 돌아오는 사람, 11/1 E·EL 결정과 같게). 이 안의 첫 노출도 세지 않는다

    python free_eval.py C:\shadow_data\20261103_1400_hallA_B
    python free_eval.py <세션> --labels 진석     사람 라벨이 있는 세션: 자동 첫 노출을 라벨과 비교(자동 정답 점검)
결과(세션 폴더): free_summary.csv(방법별), free_arrivals.csv(나올 때마다), free_alarms.csv(경보마다),
     free_timeline.png(점수·경보·첫 노출), free_arrivals.png(자동으로 찾은 첫 노출 프레임 모음, 눈으로 확인용)
영상을 처음부터 끝까지 한 번 푼다. 푼 결과는 free_video.npz에 남겨 다음 실행에서는 건너뛴다(--rescan으로 다시).
"""
import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import os
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2
import numpy as np

import eval_m0 as E
import m1
from analyze_b import check_pilot_rows
from check_pilot import plt
from features import alarm_indices
from label_tool import (DIFF_FRACTION, DIFF_LEVEL, LIGHT_FRACTION, PEOPLE_AFTER, PEOPLE_FRACTION, PEOPLE_HOLD,
                        PEOPLE_LAG, PEOPLE_SIZE, Frames, entry_gray, extend_entry, intervals, read_frame_index)
from live_detect import M0_K, METHODS, TEST_TARGET
from m2 import M2Model

ENTRY_BOTTOM = 480      # 진입 영역 아래 끝(10/29 결정, label_tool --entry-bottom 480과 같게)
REF_N = 15              # 진입 영역 기준 모습: 프레임 15장(0.5초, find_candidate와 같은 길이)
REF_GAP = 15            # 기준 모습은 지금보다 이만큼(0.5초) 앞에서 끝난다. 막 들어오는 몸이 기준에 섞이지 않게 [Claude 판단]
CLEAR = 3.0             # 첫 노출 전 이만큼 화면에 움직이는 사람이 없어야 "숨은 복도에서 나옴" [Claude 판단]
CLEAR_MARGIN = 0.3      # 그 확인에서 첫 노출 바로 앞 이만큼은 뺀다(나오는 사람 자신이 먼저 잡힐 수 있어서) [Claude 판단]
LIGHT_PAD = 1.0         # 첫 노출 앞뒤 이만큼 안에 화면 30% 넘는 변화(조명 끔·켬)가 있으면 사람으로 보지 않는다 [Claude 판단]
APPROACH = 6.0          # 접근: 출발점(모퉁이에서 4~5 m)에서 보통 속도로 걸어 나오는 시간 + 여유 [Claude 판단]
WINDOW = E.WINDOW       # 6-5: 첫 노출 전 3초 안의 경보 = 탐지
VISIBLE = E.VISIBLE     # 첫 노출 뒤 세지 않는 시간(초)
EDGE = m1.EMPTY_TRIM    # 녹화 처음·끝 세지 않는 시간(초)
MATCH = 1.0             # --labels: 자동 첫 노출과 라벨이 이만큼 안이면 같은 시행으로 본다(초)
COUNTED = ("평상시", "교란")
NOT_COUNTED = ("사람 보임", "조명 바꿈", "보임·복귀", "제외")
NAMES = {"m0": "M0", "m1": "M1", "m2": "M2"}
TILE_PAD = 60           # free_arrivals.png: 진입 영역과 격자를 둘러싼 상자에서 이만큼 넓혀 자른다(픽셀)
TILE_LATER = 15         # 첫 노출 프레임 옆에 이만큼 뒤 프레임도 붙인다(사람인지 확인용)


def scan_video(session, take, rect):
    """녹화 하나의 영상을 한 번 풀면서 프레임마다 (진입 영역이 바뀐 픽셀 비율, 화면 전체에서 '몸'처럼 움직인 비율)."""
    files, vf, t = read_frame_index(session / take["frames_csv"])
    missing = sorted({f for f in files if not (session / f).exists()})
    if missing:
        sys.exit(f"녹화 {take['take']}의 영상이 없습니다({', '.join(missing[:3])} ...). 외장하드에서 세션 폴더로 복사하세요.")
    frames = Frames(session, {"files": files, "vf": vf})
    n = len(t)
    entry, whole = np.zeros(n), np.zeros(n)
    kernel = np.ones((3, 3), np.uint8)
    eg, wg = [], []
    t0 = time.perf_counter()
    for i in range(n):
        img = frames.get(i)
        g = entry_gray(img, rect)
        eg.append(g)
        if len(eg) > REF_N + REF_GAP:
            eg.pop(0)
            refs = np.stack(eg[:REF_N])
            lo = cv2.erode(refs.min(0).astype(np.float32), kernel)
            hi = cv2.dilate(refs.max(0).astype(np.float32), kernel)
            g = g - np.median(g - refs.mean(0))
            entry[i] = ((g < lo - DIFF_LEVEL) | (g > hi + DIFF_LEVEL)).mean()
        w = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), PEOPLE_SIZE, interpolation=cv2.INTER_AREA)
        w = cv2.GaussianBlur(w, (5, 5), 0).astype(np.int16)
        wg.append(w)
        if len(wg) > PEOPLE_LAG:
            d = w - wg.pop(0)
            changed = (np.abs(d - np.median(d)) > DIFF_LEVEL).astype(np.uint8)
            whole[i] = cv2.morphologyEx(changed, cv2.MORPH_OPEN, kernel).mean()
        if i and i % 9000 == 0:
            print(f"  녹화 {take['take']}: 영상 {i}/{n} ({time.perf_counter() - t0:.0f}초)", flush=True)
    frames.close()
    return entry, whole


def load_video(session, takes, rect, rescan):
    """녹화마다 (entry, whole). free_video.npz가 있고 진입 영역·프레임 수가 같으면 다시 풀지 않는다."""
    path = session / "free_video.npz"
    cache = {}
    if path.exists() and not rescan:
        z = np.load(path)
        if list(z["rect"]) == list(rect):
            cache = {k: z[k] for k in z.files}
    out = {}
    for tk in takes:
        name = str(tk["take"])
        if f"entry_{name}" in cache and len(cache[f"entry_{name}"]) == tk["n"]:
            out[name] = (cache[f"entry_{name}"], cache[f"whole_{name}"])
            continue
        print(f"녹화 {name}: 영상 풀기 ({tk['n']}프레임)")
        out[name] = scan_video(session, tk["meta"], rect)
    np.savez(path, rect=np.array(rect), **{f"entry_{k}": v[0] for k, v in out.items()},
             **{f"whole_{k}": v[1] for k, v in out.items()})
    return out


def find_arrivals(t, entry, whole):
    """숨은 복도에서 나온 첫 노출 프레임 번호들과, 빼낸 후보 수(이유별)."""
    hit = entry > DIFF_FRACTION
    busy = np.r_[0, np.cumsum((whole > PEOPLE_FRACTION) | hit)]
    big = np.r_[0, np.cumsum(whole > LIGHT_FRACTION)]

    def any_in(c, a, b):        # 시각 [a, b) 안에 참인 프레임이 있나
        i, j = np.searchsorted(t, [a, b])
        return c[j] > c[i]

    out, skipped, run = [], Counter(), 0
    for i in range(len(t)):
        run = run + 1 if hit[i] else 0
        if run != 3:
            continue
        fe = i - 2
        if any_in(big, t[fe] - LIGHT_PAD, t[fe] + LIGHT_PAD):
            skipped["큰 변화(조명 등)"] += 1
        elif any_in(busy, t[fe] - CLEAR, t[fe] - CLEAR_MARGIN):
            skipped["사람이 이미 보이던 중"] += 1
        elif t[fe] - t[0] < EDGE or t[-1] - t[fe] < EDGE:
            skipped["녹화 처음·끝"] += 1
        else:
            out.append(fe)
    return out, skipped


def frame_classes(t, events, take, arrivals, whole):
    """프레임마다 구간 이름(맨 위 설명). eval_m0.frame_classes와 같은 순서로 칠한다."""
    cls = np.full(len(t), "평상시", dtype=object)
    ev = [e for e in events if e["take"] == take]
    starts = [float(e["t_perf"]) for e in ev if e["event"] == "disturb" and e["value"] == "start"]
    ends = [float(e["t_perf"]) for e in ev if e["event"] == "disturb" and e["value"] == "end"]
    for a, b in zip(starts, ends + [np.inf] * (len(starts) - len(ends))):
        cls[(t >= a) & (t < b)] = "교란"
    seen = np.zeros(len(t), bool)
    for a, b in intervals(t, whole > PEOPLE_FRACTION, PEOPLE_HOLD, PEOPLE_AFTER):
        seen[a:b + 1] = True
    cls[seen & (cls == "평상시")] = "사람 보임"
    for e in ev:
        if e["event"] == "lamp":
            lt = float(e["t_perf"])
            cls[(t >= lt - E.LAMP_BEFORE) & (t < lt + E.LAMP_AFTER) & (cls == "평상시")] = "조명 바꿈"
    for fe in arrivals:
        cls[(t >= t[fe] - APPROACH) & (t < t[fe])] = "접근"
        cls[(t >= t[fe]) & (t < t[fe] + VISIBLE)] = "보임·복귀"
    cls[(t - t[0] < EDGE) | (t[-1] - t < EDGE)] = "제외"
    return cls


def evaluate(takes, k):
    """방법별 요약, 첫 노출마다 결과, 경보마다 구간."""
    summary, alarms = [], []
    arrivals = [{"take": tk["take"], "no": j + 1, "frame": fe, "sec": round(float(tk["t"][fe] - tk["t"][0]), 2)}
                for tk in takes for j, fe in enumerate(tk["arrivals"])]
    for m in METHODS:
        leads, det, early = [], 0, 0
        where = Counter()
        hours = dict.fromkeys(COUNTED, 0.0)
        rows = iter(arrivals)
        for tk in takes:
            t, s, cls = tk["t"], tk["scores"][m], tk["cls"]
            ok, dt = ~np.isnan(s), np.diff(t, append=t[-1])
            for c in COUNTED:
                hours[c] += dt[ok & (cls == c)].sum() / 3600
            idx = alarm_indices(t, s, k[m])
            tk["alarms"][m] = idx
            for i in idx:
                where[cls[i]] += 1
                alarms.append({"method": NAMES[m], "take": tk["take"], "frame": int(i),
                               "sec": round(float(t[i] - t[0]), 2), "class": cls[i]})
            ta = t[idx]
            for fe in tk["arrivals"]:
                r = next(rows)
                a = ta[(ta >= t[fe] - APPROACH) & (ta < t[fe])]
                hit = bool(np.any(a >= t[fe] - WINDOW))
                det += hit
                early += bool(np.any(a < t[fe] - WINDOW))
                if len(a):
                    leads.append(t[fe] - a[0])
                r[f"{NAMES[m]}_detected"] = int(hit)
                r[f"{NAMES[m]}_lead"] = round(float(t[fe] - a[0]), 2) if len(a) else ""
        n = len(arrivals)
        summary.append({"method": NAMES[m], "k": round(k[m], 3), "arrivals": n, "detected_3s": det,
                        "detection_rate": round(det / n, 3) if n else "", "early": early,
                        "lead_median": round(float(np.median(leads)), 2) if leads else "",
                        "lead_min": round(min(leads), 2) if leads else "", "lead_max": round(max(leads), 2) if leads else "",
                        "fa_평상시": where["평상시"], "h_평상시": round(hours["평상시"], 4),
                        "fa_per_h_평상시": round(where["평상시"] / hours["평상시"], 2) if hours["평상시"] else "",
                        "fa_교란": where["교란"], "h_교란": round(hours["교란"], 4),
                        **{f"alarm_{c}": where[c] for c in NOT_COUNTED}})
    return summary, arrivals, alarms


def check_live(session, tk):
    """--detect로 찍은 녹화면 녹화 중 경보(live_scores)와 다시 계산한 경보가 같은 프레임인지, 받은 뒤 점수까지 걸린 시간."""
    live = tk["meta"].get("live")
    if not live or not (session / live["file"]).exists():
        return None
    rows = check_pilot_rows(session / live["file"])
    same = {m: ({int(r["frame"]) for r in rows if r[f"alarm_{m}"] == "1"}, set(tk["alarms"][m].tolist()))
            for m in METHODS}
    lag = np.array([float(r["lag_ms"]) for r in rows if r["lag_ms"]])
    return same, lag


def compare_labels(session, names, takes):
    """사람 라벨이 있는 세션에서 자동 첫 노출이 라벨과 얼마나 맞나(자동 정답 점검)."""
    path = E.labels_for(session, names)
    trials = [r for r in check_pilot_rows(path) if r["invalid"] != "1" and r["status"] == "ok"]
    by_take = {tk["take"]: tk for tk in takes}
    diffs, missed, used = [], [], set()
    for r in trials:
        tk = by_take.get(r["take"])
        fe_t = float(r["first_exposure_t"])
        cand = [(abs(tk["t"][fe] - fe_t), fe) for fe in tk["arrivals"]] if tk else []
        best = min(cand, default=None)
        if best is None or best[0] > MATCH:
            missed.append(r["trial_no"])
            continue
        used.add((r["take"], best[1]))
        diffs.append(best[1] - int(r["first_exposure_frame"]))
    extra = sum(len(tk["arrivals"]) for tk in takes) - len(used)
    d = np.array(diffs)
    print(f"\n[자동 첫 노출 점검] 라벨 {path.name}, 시행 {len(trials)}회")
    print(f"  맞음({MATCH:g}초 안) {len(d)}회, 못 찾음 {len(missed)}회" + (f"(시행 {', '.join(missed)})" if missed else "")
          + f", 라벨 없는 자동 첫 노출 {extra}개")
    if len(d):
        print(f"  자동 - 라벨(프레임): 같음 {int(np.sum(d == 0))}회, 1프레임 이내 {int(np.sum(np.abs(d) <= 1))}회, "
              f"중앙값 {np.median(d):+.0f}, 범위 {d.min():+d} ~ {d.max():+d}  (음수 = 자동이 더 이름)")


def save_timeline(path, takes, k):
    fig, axes = plt.subplots(len(takes), 1, figsize=(14, 3.2 * len(takes)), squeeze=False)
    colors = {"m0": "#888888", "m1": "#2a9d4a", "m2": "#e0a400"}
    for ax, tk in zip(axes[:, 0], takes):
        t = (tk["t"] - tk["t"][0]) / 60
        for c, color in (("사람 보임", "#dddddd"), ("보임·복귀", "#f4c7c3"), ("제외", "#eeeeee"), ("교란", "#cfe2f3")):
            on = tk["cls"] == c
            ax.fill_between(t, 0, 3.9, where=on, color=color, step="post", linewidth=0)
        for j, m in enumerate(METHODS):
            ax.plot(t, np.clip(tk["scores"][m] / k[m], 0, 3), color=colors[m], lw=0.6, label=f"{NAMES[m]} 점수 ÷ 기준")
            ax.plot(t[tk["alarms"][m]], np.full(len(tk["alarms"][m]), 3.2 + 0.25 * j), "v", color=colors[m], ms=5)
        for fe in tk["arrivals"]:
            ax.axvline(t[fe], color="red", lw=0.8, ls="--")
        ax.axhline(1, color="black", lw=0.5)
        ax.set_ylim(0, 3.9)
        ax.set_xlim(t[0], t[-1])
        ax.set_title(f"녹화 {tk['take']}: 빨간 점선 = 자동 첫 노출, ▼ = 경보(위에서부터 M2·M1·M0), "
                     "회색 = 사람 보임, 분홍 = 보임·복귀, 파랑 = 교란", fontsize=9)
        ax.set_xlabel("녹화 시작 뒤(분)")
    axes[0, 0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def save_arrival_tiles(path, session, takes, rect, regions, cols=4, limit=60):
    """자동 첫 노출마다 [첫 노출 프레임 | TILE_LATER 뒤] 잘라 모은 그림. 사람이 정말 숨은 복도에서 나왔는지 눈으로 본다."""
    x, y, w, h = rect
    pts = np.array(regions["roi_points"] + [[x, y], [x + w, y + h]])
    fw, fh = regions["frame_size"]
    x0, y0 = (int(max(0, v - TILE_PAD)) for v in pts.min(0))
    x1, y1 = int(min(fw, pts[:, 0].max() + TILE_PAD)), int(min(fh, pts[:, 1].max() + TILE_PAD))
    tiles = []
    for tk in takes:
        files, vf, _ = read_frame_index(session / tk["meta"]["frames_csv"])
        frames = Frames(session, {"files": files, "vf": vf})
        for j, fe in enumerate(tk["arrivals"]):
            pair = []
            for i in (fe, min(fe + TILE_LATER, tk["n"] - 1)):
                img = frames.get(i).copy()
                cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 255), 2)
                pair.append(cv2.resize(img[y0:y1, x0:x1], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
            tile = np.hstack(pair)
            label = f"take{tk['take']} #{j + 1}  {tk['t'][fe] - tk['t'][0]:.1f}s"
            cv2.putText(tile, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
            cv2.putText(tile, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            tiles.append(tile)
        frames.close()
    if not tiles:
        return False
    tiles = tiles[:limit]
    blank = np.zeros_like(tiles[0])
    tiles += [blank] * (-len(tiles) % cols)
    sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    cv2.imencode(".png", sheet)[1].tofile(str(path))     # 한글 경로도 되게
    return True


def analyze(session, labels=None, rescan=False):
    """세션 하나를 분석해 화면에 표를 내고 세션 폴더에 결과 파일을 쓴다. live_detect.py --record가 끝날 때도 부른다."""
    t_start = time.perf_counter()
    meta, data = E.load_session(session)
    rect = extend_entry(meta["regions"].get("entry_rect") or sys.exit("session.json에 진입 영역이 없습니다."), ENTRY_BOTTOM)
    events = check_pilot_rows(session / "events.csv")
    m1m, m2m = m1.M1Model.load(), M2Model.load()
    k = {"m0": M0_K, "m1": float(m1m.d["thresholds"][TEST_TARGET]), "m2": float(m2m.d["thresholds"][TEST_TARGET])}
    takes = []
    for tk_meta in meta["takes"]:
        name = str(tk_meta["take"])
        t, f, _, _ = data[name]
        X = m1.inputs(f)
        takes.append({"take": name, "meta": tk_meta, "t": t, "n": len(t), "alarms": {},
                      "scores": {"m0": f["z_mean"], "m1": m1m.score_x(X), "m2": m2m.score_x(X)}})
    video = load_video(session, takes, rect, rescan)
    skipped = Counter()
    for tk in takes:
        entry, whole = video[tk["take"]]
        tk["arrivals"], sk = find_arrivals(tk["t"], entry, whole)
        skipped += sk
        tk["cls"] = frame_classes(tk["t"], events, tk["take"], tk["arrivals"], whole)
    summary, arrivals, alarms = evaluate(takes, k)

    minutes = sum(tk["t"][-1] - tk["t"][0] for tk in takes) / 60
    h = summary[0]
    print(f"\n[자유 녹화 분석] {session.name}: 녹화 {len(takes)}개, {minutes:.1f}분 "
          f"(센 시간: 평상시 {h['h_평상시'] * 60:.1f}분, 교란 {h['h_교란'] * 60:.1f}분)")
    print(f"모델: M1 {m1m.d.get('made', '?')}, M2 {m2m.d.get('made', '?')} (7세션으로 학습, 기준 {TEST_TARGET})")
    print(f"숨은 복도에서 나옴(자동): {len(arrivals)}번"
          + (f"  (빼낸 후보: {', '.join(f'{r} {n}' for r, n in skipped.items())})" if skipped else ""))
    print("  방법   기준    탐지(3초 안)  리드 중앙값(범위)        일찍   평상시 오경보(시간당)  교란 오경보   안 센 경보(보임·조명·복귀·제외)")
    for r in summary:
        lead = (f"{m1.fmt_lead(r['lead_median'])} ({r['lead_min']:.2f}~{r['lead_max']:.2f})"
                if r["lead_median"] != "" else "  -")
        fa_h = f"{r['fa_per_h_평상시']:.1f}" if r["fa_per_h_평상시"] != "" else "-"
        print(f"  {r['method']}   {r['k']:6.2f}   {r['detected_3s']:3d}/{r['arrivals']:<3d}      {lead:24s} {r['early']:3d}    "
              f"{r['fa_평상시']:4d} ({fa_h:>5s})           {r['fa_교란']:4d}          "
              + " · ".join(str(r[f"alarm_{c}"]) for c in NOT_COUNTED))
    for tk in takes:
        live = check_live(session, tk)
        if live is None:
            continue
        same, lag = live
        print(f"  녹화 {tk['take']} 녹화 중 경보(live_scores)와 비교: "
              + ", ".join(f"{NAMES[m]} {len(a & b)}/{len(a | b)} 같음" for m, (a, b) in same.items())
              + (f". 받은 뒤 점수까지 중앙값 {np.median(lag):.0f} ms, 95% {np.percentile(lag, 95):.0f} ms" if len(lag) else ""))
    for tk in takes:
        mm = tk["meta"].get("measured", {})
        if mm:
            print(f"  녹화 {tk['take']}: {mm.get('fps', 0):.2f} fps, 누락 추정 {mm.get('dropped_est', '?')}, "
                  f"긴 간격 {mm.get('long_gaps', '?')}회")
    if labels:
        compare_labels(session, labels, takes)

    m1.write_csv(session / "free_summary.csv", summary)
    arr_fields = ["take", "no", "frame", "sec"] + [f"{NAMES[m]}_{c}" for m in METHODS for c in ("detected", "lead")]
    m1.write_csv(session / "free_arrivals.csv", arrivals, arr_fields)
    m1.write_csv(session / "free_alarms.csv", alarms, ["method", "take", "frame", "sec", "class"])
    out = ["free_summary.csv", "free_arrivals.csv", "free_alarms.csv"]
    if plt is not None:
        save_timeline(session / "free_timeline.png", takes, k)
        out.append("free_timeline.png")
    if save_arrival_tiles(session / "free_arrivals.png", session, takes, rect, meta["regions"]):
        out.append("free_arrivals.png")
    print(f"-> {session}: {', '.join(out)} ({time.perf_counter() - t_start:.0f}초)")
    return summary


def main():
    p = argparse.ArgumentParser(description="자유 녹화 분석: 고정 모델 M0·M1·M2의 탐지·리드·오경보 (자동 첫 노출)")
    p.add_argument("session", help="세션 폴더(경로나 --root 안 이름)")
    p.add_argument("--root", default=str(m1.DATA_ROOT))
    p.add_argument("--labels", nargs="+", default=None, help="사람 라벨(labels_<이름>.csv)이 있으면 자동 첫 노출과 비교")
    p.add_argument("--rescan", action="store_true", help="free_video.npz가 있어도 영상을 다시 푼다")
    a = p.parse_args()
    session = Path(a.session)
    if not session.is_absolute() and not session.exists():
        session = Path(a.root) / a.session
    if not (session / "session.json").exists():
        sys.exit(f"세션 폴더가 아닙니다: {session}")
    analyze(session, a.labels, a.rescan)


if __name__ == "__main__":
    main()
