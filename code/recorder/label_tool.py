r"""첫 노출 라벨링 도구 (CLAUDE.md 6-2).

첫 노출 = 걷는 사람의 몸 어느 부분이든 처음 화면에 들어온 프레임.
시행(s)마다 진입 영역(분홍 상자)에서 몸처럼 큰 변화가 처음 생긴 프레임을 후보로 찾아 띄우고,
사람이 앞뒤 프레임을 보며 확정한다(Enter). 그림자처럼 옅은 변화(몇 %)는 후보 찾기에서 걸러진다.

    python label_tool.py --labeler 진석                                  가장 최근 본 촬영 세션(파일럿 제외)
    python label_tool.py --session C:\shadow_data\20261028_1530_hallA_B --labeler 진석
    python label_tool.py --session ... --labeler 영재 --second           두 번째 사람: 정해진 20%만
    python label_tool.py --session ... --compare 진석 영재               두 사람 결과 비교
    python label_tool.py --session ... --labeler 진석 --entry-bottom 480  후보 찾는 분홍 상자를 바닥(y=480)까지 늘림
    python label_tool.py --session ... --people                          사람이 화면에 보인 구간 자동으로 찾기 -> people.csv
    python label_tool.py --session ... --shift                           카메라가 움직이지 않았나(10초마다 밀린 픽셀) -> camera_shift.csv

키: <- / -> 1프레임   위 / 아래 10프레임(앞 / 뒤)   Enter 이 프레임이 첫 노출   n 사람이 안 나옴
    c 후보로 돌아가기   b 이전 시행   q 저장하고 끝(다음에 이어서)
결과: 세션 폴더의 labels_<이름>.csv (시행 하나 확정할 때마다 저장)
라벨은 학습·평가에만 쓰고 입력으로 쓰지 않는다.
"""
import argparse
import csv
import datetime
import json
import math
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2
import numpy as np

import recorder
import roi_tools

DATA_ROOT = r"C:\shadow_data"
SEARCH_SECONDS = 20.0   # 출발(s) 뒤 이만큼 안에서 첫 노출을 찾는다
DIFF_LEVEL = 25         # 진입 영역에서 '몸'으로 볼 밝기 차이(8비트). 그림자(1~2%, 2~4단계)보다 훨씬 크다
DIFF_FRACTION = 0.02    # 진입 영역 픽셀 중 이 비율 넘게 바뀌면 후보
KEY_LEFT, KEY_UP, KEY_RIGHT, KEY_DOWN = 2424832, 2490368, 2555904, 2621440  # cv2.waitKeyEx (Windows)
FIELDS = ["take", "trial_no", "plan_no", "walker", "speed", "path", "invalid", "start_frame", "start_t",
          "candidate_frame", "first_exposure_frame", "first_exposure_t", "seconds_after_start", "status",
          "labeler", "labeled_at"]


# ---------------------------------------------------------------------------
# 세션 읽기
# ---------------------------------------------------------------------------

def find_session(root):
    found = [p.parent for p in Path(root).glob("*/session.json")]
    if not found:
        sys.exit(f"{root} 아래에 촬영 세션이 없습니다(파일럿은 --session으로 직접 지정).")
    return max(found, key=lambda p: p.stat().st_mtime)


def read_csv(path, encoding="utf-8-sig"):
    with open(path, newline="", encoding=encoding) as f:
        return list(csv.DictReader(f))


def read_frame_index(path):
    """frames.csv에서 프레임 번호 -> (영상 파일, 그 파일 안 번호, 받은 시각)만 읽는다."""
    files, vf, t = [], [], []
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = csv.reader(f)
        head = next(rows)
        i_file, i_vf, i_t = head.index("video_file"), head.index("video_frame"), head.index("t_perf")
        for r in rows:
            if r:
                files.append(r[i_file]); vf.append(int(r[i_vf])); t.append(float(r[i_t]))
    return files, np.array(vf), np.array(t)


def load_trials(session):
    """events.csv의 시행(s) 목록. 시행마다 그 녹화(take)의 시작 프레임과 찾아볼 끝 프레임을 붙인다."""
    meta = json.loads((session / "session.json").read_text(encoding="utf-8"))
    events = read_csv(session / "events.csv")
    invalid = {e["trial_no"] for e in events if e["event"] == "trial_invalid"}
    # 현장에서 화면 안내와 다르게 걸었으면 세션 폴더의 trial_fix.csv(trial_no, path, speed, invalid, note)가 실제 값을 준다.
    # invalid는 비우면 원래대로, 0이면 유효(x를 실수로 누름), 1이면 무효
    # events.csv(원본 기록)는 고치지 않는다
    fix_path = session / "trial_fix.csv"
    fixes = {r["trial_no"]: r for r in read_csv(fix_path)} if fix_path.exists() else {}
    if fixes:
        print(f"{fix_path.name}: 시행 {len(fixes)}개의 경로·속도를 실제로 걸은 값으로 바꿔 씁니다.")
    takes = {}
    for take in meta["takes"]:
        files, vf, t = read_frame_index(session / take["frames_csv"])
        takes[str(take["take"])] = {"files": files, "vf": vf, "t": t}
    trials = []
    starts = [e for e in events if e["event"] == "trial_start" and e["take"] in takes]
    stops = [e for e in events if e["event"] in ("trial_start", "disturb", "rec_stop") and e["take"] in takes]
    for e in starts:
        tk = takes[e["take"]]
        start = min(int(e["frame"]), len(tk["t"]) - 1)
        t0 = tk["t"][start]
        later = [int(s["frame"]) for s in stops if s["take"] == e["take"] and int(s["frame"]) > start]
        end = min([len(tk["t"]) - 1] + later)
        end = min(end, int(np.searchsorted(tk["t"], t0 + SEARCH_SECONDS)))
        fx = fixes.get(e["trial_no"], {})
        trials.append({"take": e["take"], "trial_no": e["trial_no"], "plan_no": e["plan_no"], "walker": e["walker"],
                       "speed": fx.get("speed") or e["speed"], "path": fx.get("path") or e["path"],
                       "invalid": (fx["invalid"] == "1") if fx.get("invalid") in ("0", "1") else e["trial_no"] in invalid,
                       "start": start, "end": end, "start_t": t0})
    if not trials:
        sys.exit("이 세션에는 시행(s)이 없습니다.")
    return meta, takes, trials


class Frames:
    """녹화(take)의 프레임 번호로 영상 프레임을 꺼낸다. 영상은 5분마다 나뉜 MJPG 조각들."""

    def __init__(self, session, take):
        self.session, self.take = session, take
        self.cap, self.file, self.pos = None, None, None

    def get(self, i):
        name, k = self.take["files"][i], int(self.take["vf"][i])
        if name != self.file:
            if self.cap is not None:
                self.cap.release()
            self.cap = cv2.VideoCapture(str(self.session / name))
            self.file, self.pos = name, 0
        if self.pos != k:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, k)
        ok, img = self.cap.read()
        self.pos = k + 1
        if not ok:
            raise RuntimeError(f"{name}의 {k}번째 프레임을 읽지 못했습니다.")
        return img

    def close(self):
        if self.cap is not None:
            self.cap.release()


def entry_gray(img, rect):
    """진입 영역 회색조. 살짝 흐리게 해서 압축 노이즈와 1픽셀 떨림에 모서리 선이 '변화'로 잡히지 않게 한다."""
    x, y, w, h = rect
    g = cv2.cvtColor(img[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(g, (5, 5), 0).astype(np.int16)


def find_candidate(frames, trial, rect):
    """출발 직전 0.5초의 진입 영역을 기준으로, 큰 변화(몸)가 3프레임 연속 생긴 첫 프레임.

    픽셀마다 기준 0.5초 동안의 최소~최대를 이웃 1픽셀까지 넓힌 범위를 허용하고(카메라 1픽셀 떨림에 모서리 선이
    걸리지 않게), 그 범위를 DIFF_LEVEL 넘게 벗어난 픽셀만 센다. 영역 전체가 같이 밝아지거나 어두워진 만큼
    (중앙값)은 빼고 본다(주변 사람·조명 변화). 후보는 출발점일 뿐이고 사람이 앞뒤 프레임을 보고 확정한다.
    """
    a = max(0, trial["start"] - 15)
    refs = np.stack([entry_gray(frames.get(i), rect) for i in range(a, trial["start"] + 1)])
    ref = np.median(refs, 0)
    kernel = np.ones((3, 3), np.uint8)
    lo = cv2.erode(refs.min(0).astype(np.float32), kernel)
    hi = cv2.dilate(refs.max(0).astype(np.float32), kernel)
    hits = 0
    for i in range(trial["start"] + 1, trial["end"] + 1):
        g = entry_gray(frames.get(i), rect)
        g = g - np.median(g - ref)
        changed = ((g < lo - DIFF_LEVEL) | (g > hi + DIFF_LEVEL)).mean()
        hits = hits + 1 if changed > DIFF_FRACTION else 0
        if hits == 3:
            return i - 2
    return None


# ---------------------------------------------------------------------------
# 사람이 화면에 보인 구간 (--people)
# ---------------------------------------------------------------------------
# 첫 노출 라벨은 걷는 사람만 있다. 행인·팀원이 화면에 들어온 시간을 자동으로 찾아 people.csv에 적는다.
# 평가(eval_m0.py)는 이 구간의 경보를 오경보로 세지 않는다(6-2: 사람이 보이는 프레임은 무시).
# 0.5초 전 프레임과 비교해 '몸'처럼 크게 바뀐 픽셀이 화면의 PEOPLE_FRACTION을 넘으면 움직임으로 본다.
# 그림자(몇 %)는 DIFF_LEVEL에 못 미쳐 걸러진다. 가만히 서 있는 사람은 못 잡는다(PEOPLE_HOLD만큼만 이어 본다).
PEOPLE_SIZE = (320, 180)    # 줄여서 본다
PEOPLE_LAG = 15             # 몇 프레임 전과 비교하나(0.5초)
PEOPLE_FRACTION = 0.002     # 화면 픽셀 중 이 비율 넘게 바뀌면 움직임 [Claude 판단]
LIGHT_FRACTION = 0.3        # 이 비율 넘게 바뀌면 "큰 변화"(조명을 끄고 켬, 카메라 바로 앞을 지나는 사람) [Claude 판단]
PEOPLE_HOLD = 2.0           # 움직임이 멈춰도 이만큼은 사람이 있다고 본다(초)
PEOPLE_AFTER = 0.5          # 6-2: 사람이 보이는 프레임 뒤 0.5초도 무시


def motion_series(session, take):
    """녹화 하나의 프레임마다 0.5초 전 프레임과 비교해 크게 바뀐 픽셀 비율."""
    frames = Frames(session, take)
    n = len(take["t"])
    frac = np.zeros(n)
    kernel = np.ones((3, 3), np.uint8)
    past = []
    for i in range(n):
        g = cv2.resize(cv2.cvtColor(frames.get(i), cv2.COLOR_BGR2GRAY), PEOPLE_SIZE, interpolation=cv2.INTER_AREA)
        g = cv2.GaussianBlur(g, (5, 5), 0).astype(np.int16)
        past.append(g)
        if len(past) > PEOPLE_LAG:
            d = g - past.pop(0)
            changed = (np.abs(d - np.median(d)) > DIFF_LEVEL).astype(np.uint8)
            frac[i] = cv2.morphologyEx(changed, cv2.MORPH_OPEN, kernel).mean()
        if i and i % 3000 == 0:
            print(f"  녹화 {take['name']}: {i}/{n}", flush=True)
    frames.close()
    return frac


def intervals(t, on, hold, after):
    """on이 3프레임 연속인 곳부터, 마지막으로 참인 프레임 + hold초까지를 한 구간으로. 끝에 after초를 더한다."""
    out, run, start, last = [], 0, None, None
    for i in range(len(t)):
        run = run + 1 if on[i] else 0
        if run >= 3:
            if start is None or t[i - 2] > last + hold:
                if start is not None:
                    out.append((start, last))
                start = i - 2
            last = t[i]
    if start is not None:
        out.append((start, last))
    return [(s, int(np.searchsorted(t, e + hold + after, side="right")) - 1) for s, e in out]


def find_people(session):
    meta = json.loads((session / "session.json").read_text(encoding="utf-8"))
    rows = []
    for take in meta["takes"]:
        files, vf, t = read_frame_index(session / take["frames_csv"])
        tk = {"files": files, "vf": vf, "t": t, "name": str(take["take"])}
        frac = motion_series(session, tk)
        for kind, on in (("사람", (frac > PEOPLE_FRACTION) & (frac <= LIGHT_FRACTION)), ("큰 변화", frac > LIGHT_FRACTION)):
            for a, b in intervals(t, on, PEOPLE_HOLD, PEOPLE_AFTER):
                rows.append({"take": tk["name"], "kind": kind, "start_frame": a, "end_frame": b,
                             "start_t": f"{t[a]:.6f}", "end_t": f"{t[b]:.6f}", "seconds": f"{t[b] - t[a]:.1f}",
                             "max_fraction": f"{frac[a:b + 1].max():.4f}"})
        print(f"  녹화 {tk['name']}: 사람 {sum(r['kind'] == '사람' and r['take'] == tk['name'] for r in rows)}구간, "
              f"큰 변화 {sum(r['kind'] == '큰 변화' and r['take'] == tk['name'] for r in rows)}구간")
    rows.sort(key=lambda r: (int(r["take"]), r["start_frame"]))
    path = session / "people.csv"
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["take", "kind", "start_frame", "end_frame", "start_t", "end_t", "seconds",
                                          "max_fraction"])
        w.writeheader()
        w.writerows(rows)
    print(f"-> {path}")


# ---------------------------------------------------------------------------
# 카메라가 움직이지 않았나 (--shift)
# ---------------------------------------------------------------------------

SHIFT_EVERY = 10.0          # 몇 초마다 프레임 하나를 본다
SHIFT_MARGIN = 20           # 바닥 영역(ROI) 위 끝에서 이만큼 위까지만 쓴다(픽셀)


def gray_f32(img, top=None):
    """회색조. top을 주면 0~top 행(바닥 위의 벽·문틀)만: 밟히거나 차여서 밀리는 판이 카메라 움직임처럼 재지지 않게."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return g[:top] if top else g


def phase_shift(ref, img, win):
    """두 회색조 프레임 사이의 평행 이동(픽셀, 소수점까지)과 응답(1에 가까울수록 확실).
    OpenCV 5의 phaseCorrelate는 넣은 배열을 고쳐 쓰므로 사본을 넣는다(안 그러면 기준 프레임이 부를 때마다 망가진다)."""
    (dx, dy), resp = cv2.phaseCorrelate(ref.copy(), img.copy(), win)
    return dx, dy, resp


def camera_shift(session, ref_session=None):
    """SHIFT_EVERY초마다 프레임 하나를 첫 녹화의 첫 프레임과 비교해 화면이 몇 픽셀 밀렸는지 잰다.
    바닥 위(벽·문틀)만 비교하고, 사람이 보인 시간(people.csv)은 건너뛴다. 결과: 세션 폴더의 camera_shift.csv"""
    meta = json.loads((session / "session.json").read_text(encoding="utf-8"))
    top = int(min(p[1] for p in meta["regions"]["roi_points"])) - SHIFT_MARGIN
    people = read_csv(session / "people.csv") if (session / "people.csv").exists() else []
    if not people:
        print("  people.csv가 없어 사람이 보이는 프레임도 씁니다(--people을 먼저 돌리면 더 정확).")
    rows, ref, win = [], None, None
    for take in meta["takes"]:
        files, vf, t = read_frame_index(session / take["frames_csv"])
        tk = {"files": files, "vf": vf, "t": t}
        busy = np.zeros(len(t), bool)
        for p in people:
            if p["take"] == str(take["take"]):
                busy[int(p["start_frame"]):int(p["end_frame"]) + 1] = True
        frames = Frames(session, tk)
        for target in np.arange(t[0], t[-1], SHIFT_EVERY):
            i = int(np.searchsorted(t, target))
            while i < len(t) and busy[i]:
                i += 1
            if i >= len(t) or t[i] >= target + SHIFT_EVERY:
                continue
            g = gray_f32(frames.get(i), top)
            if ref is None:
                ref, win = g, cv2.createHanningWindow(g.shape[::-1], cv2.CV_32F)
            dx, dy, resp = phase_shift(ref, g, win)
            rows.append({"take": take["take"], "frame": i, "t": f"{t[i] - t[0]:.1f}", "dx": f"{dx:.3f}", "dy": f"{dy:.3f}",
                         "response": f"{resp:.3f}"})
        frames.close()
    d = np.array([[float(r["dx"]), float(r["dy"])] for r in rows])
    mag = np.hypot(d[:, 0], d[:, 1])
    path = session / "camera_shift.csv"
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["take", "frame", "t", "dx", "dy", "response"])
        w.writeheader()
        w.writerows(rows)
    print(f"  프레임 {len(rows)}장(녹화 {len(meta['takes'])}개, {SHIFT_EVERY:g}초마다): 첫 프레임 대비 밀림 중앙값 {np.median(mag):.2f}px, "
          f"95% {np.percentile(mag, 95):.2f}px, 최대 {mag.max():.2f}px (dx {d[mag.argmax(), 0]:+.2f}, dy {d[mag.argmax(), 1]:+.2f}, "
          f"녹화 {rows[int(mag.argmax())]['take']} {rows[int(mag.argmax())]['t']}초)")
    if ref_session is not None:
        other = json.loads((ref_session / "session.json").read_text(encoding="utf-8"))["takes"][0]
        files, vf, t = read_frame_index(ref_session / other["frames_csv"])
        fr = Frames(ref_session, {"files": files, "vf": vf, "t": t})
        dx, dy, resp = phase_shift(gray_f32(fr.get(0), top), ref, win)
        fr.close()
        print(f"  {ref_session.name} 첫 프레임 대비 이 세션 첫 프레임: dx {dx:+.2f}px, dy {dy:+.2f}px (응답 {resp:.2f})")
    print(f"-> {path}")


# ---------------------------------------------------------------------------
# 화면
# ---------------------------------------------------------------------------

def compose(img, i, trial, cand, regions, rect, ktext, n_done, n_total):
    s = 0.75
    view = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    if regions is not None:
        regions.draw(view, s, numbers=False)
        if tuple(rect) != regions.entry_rect:  # --entry-bottom으로 늘린 후보 찾기 영역
            x, y, w, h = (int(round(v * s)) for v in rect)
            cv2.rectangle(view, (x, y), (x + w, y + h), (255, 0, 255), 1)
    x, y, w, h = rect
    crop = img[y:y + h, x:x + w]
    zoom = min(3.0, view.shape[0] / h, 360 / w)
    crop = cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
    pane = np.full((view.shape[0], crop.shape[1] + 20, 3), 30, np.uint8)
    pane[10:10 + crop.shape[0], 10:10 + crop.shape[1]] = crop[:view.shape[0] - 10]
    top = np.hstack([view, pane])
    after = trial["t"][i] - trial["start_t"]
    lines = [f"시행 {trial['trial_no']}  ({n_done}/{n_total} 확정)   {trial['walker']}, {trial['speed']}, {trial['path']}"
             + ("   [무효로 표시된 시행]" if trial["invalid"] else ""),
             f"지금 프레임: 출발 뒤 {i - trial['start']}프레임 ({after:.2f}초)   "
             + (f"후보: {cand - trial['start']}프레임" if cand is not None else "후보 없음(진입 영역에 큰 변화가 없음)")
             + "   오른쪽 = 진입 영역 확대",
             "<- / -> 1프레임   위 / 아래 10프레임   Enter 이 프레임이 첫 노출   n 사람이 안 나옴   c 후보로   b 이전 시행   q 저장하고 끝"]
    colors = [(120, 255, 120) if not trial["invalid"] else (80, 80, 255), (235, 235, 235), (120, 220, 255)]
    return np.vstack([top, ktext.band(lines, top.shape[1], colors=colors)])


def label_one(frames, trial, cand, regions, rect, ktext, win, n_done, n_total):
    i = cand if cand is not None else trial["start"]
    while True:
        cv2.imshow(win, compose(frames.get(i), i, trial, cand, regions, rect, ktext, n_done, n_total))
        k = cv2.waitKeyEx(0)
        if k in (KEY_LEFT, ord("a")):
            i = max(trial["start"], i - 1)
        elif k in (KEY_RIGHT, ord("d")):
            i = min(trial["end"], i + 1)
        elif k == KEY_UP:
            i = min(trial["end"], i + 10)
        elif k == KEY_DOWN:
            i = max(trial["start"], i - 10)
        elif k in (13, 10, 32):
            return "ok", i
        elif k == ord("n"):
            return "no_exposure", None
        elif k == ord("c") and cand is not None:
            i = cand
        elif k == ord("b"):
            return "back", None
        elif k in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            return "quit", None


def save_labels(path, labels):
    rows = sorted(labels.values(), key=lambda r: int(r["trial_no"]))
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def second_subset(trials, seed):
    """두 번째 사람이 따로 라벨링할 20%(무효 시행 제외). seed가 같으면 누가 돌려도 같은 시행."""
    valid = sorted((t["trial_no"] for t in trials if not t["invalid"]), key=int)
    k = max(1, math.ceil(0.2 * len(valid)))
    return set(random.Random(seed).sample(valid, min(k, len(valid))))


def extend_entry(rect, bottom):
    """후보 찾기에만 쓰는 진입 영역의 아래 끝을 bottom(y 픽셀)까지 늘린다. 녹화 때 무릎 높이부터 잡았는데 발이 먼저
    보이는 경우가 많아서다(2026-10-29). 그림자는 밝기를 2~4단계만 바꿔 DIFF_LEVEL에 걸리지 않으므로 격자와 겹쳐도 된다.
    녹화 파일·session.json·roi_<장소>.json은 바꾸지 않는다."""
    x, y, w, h = (int(v) for v in rect)
    if bottom is None or bottom <= y + h:
        return [x, y, w, h]
    print(f"후보 찾기 진입 영역: 아래 끝을 y={y + h} -> {bottom}으로 늘림(녹화 파일은 그대로)")
    return [x, y, w, int(bottom) - y]


def run_labeling(session, labeler, second, include_invalid, entry_bottom=None):
    meta, takes, trials = load_trials(session)
    rect = meta["regions"].get("entry_rect")
    if not rect:
        sys.exit("session.json에 진입 영역이 없습니다.")
    rect = extend_entry(rect, entry_bottom)
    regions = roi_tools.Regions.from_dict(meta["regions"])
    todo = [t for t in trials if include_invalid or not t["invalid"]]
    if second:
        subset = second_subset(trials, meta.get("trial_seed"))
        todo = [t for t in todo if t["trial_no"] in subset]
        print(f"두 번째 라벨링: 무효를 뺀 시행의 20%인 {len(todo)}개 (시행 {', '.join(sorted(subset, key=int))})")
    path = session / f"labels_{labeler}.csv"
    labels = {r["trial_no"]: r for r in read_csv(path)} if path.exists() else {}
    if labels:
        print(f"이어서 합니다: 이미 확정한 시행 {len(labels)}개 ({path.name})")
    ktext = recorder.KoreanText(18)
    win = "first exposure labeling"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    readers = {}
    pos = 0
    while pos < len(todo):
        tr = todo[pos]
        if tr["trial_no"] in labels:
            pos += 1
            continue
        take = takes[tr["take"]]
        tr["t"] = take["t"]
        fr = readers.setdefault(tr["take"], Frames(session, take))
        cand = find_candidate(fr, tr, rect)
        status, frame = label_one(fr, tr, cand, regions, rect, ktext, win,
                                  sum(t["trial_no"] in labels for t in todo), len(todo))
        if status == "quit":
            break
        if status == "back":
            prev = [j for j in range(pos) if todo[j]["trial_no"] in labels]
            if prev:
                pos = prev[-1]
                labels.pop(todo[pos]["trial_no"])
                save_labels(path, labels)
            continue
        labels[tr["trial_no"]] = {
            "take": tr["take"], "trial_no": tr["trial_no"], "plan_no": tr["plan_no"], "walker": tr["walker"],
            "speed": tr["speed"], "path": tr["path"], "invalid": int(tr["invalid"]),
            "start_frame": tr["start"], "start_t": f"{tr['start_t']:.6f}",
            "candidate_frame": "" if cand is None else cand,
            "first_exposure_frame": "" if frame is None else frame,
            "first_exposure_t": "" if frame is None else f"{take['t'][frame]:.6f}",
            "seconds_after_start": "" if frame is None else f"{take['t'][frame] - tr['start_t']:.3f}",
            "status": status, "labeler": labeler, "labeled_at": f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}"}
        save_labels(path, labels)
        pos += 1
    for fr in readers.values():
        fr.close()
    cv2.destroyAllWindows()
    done = sum(t["trial_no"] in labels for t in todo)
    print(f"확정 {done}/{len(todo)}개 -> {path}")
    if done == len(todo):
        print("모두 끝났습니다.")


def compare(session, a, b):
    la = {r["trial_no"]: r for r in read_csv(session / f"labels_{a}.csv")}
    lb = {r["trial_no"]: r for r in read_csv(session / f"labels_{b}.csv")}
    both = sorted(set(la) & set(lb), key=int)
    if not both:
        sys.exit("두 사람이 같이 확정한 시행이 없습니다.")
    diffs, status_diff = [], []
    print(f"두 사람이 같이 확정한 시행 {len(both)}개")
    for n in both:
        ra, rb = la[n], lb[n]
        if ra["status"] != rb["status"]:
            status_diff.append(n)
            print(f"  시행 {n}: {a} {ra['status']} / {b} {rb['status']}  <- 판단이 다름")
        elif ra["status"] == "ok":
            d = int(rb["first_exposure_frame"]) - int(ra["first_exposure_frame"])
            diffs.append(d)
            print(f"  시행 {n}: 프레임 차이 {d:+d} ({d / 30 * 1000:+.0f} ms)")
    if diffs:
        d = np.abs(np.array(diffs))
        print(f"일치도: 차이 절댓값 평균 {d.mean():.2f}프레임, 최대 {d.max()}프레임, "
              f"0프레임 {np.mean(d == 0) * 100:.0f}%, 1프레임 이내 {np.mean(d <= 1) * 100:.0f}%, "
              f"3프레임(0.1초) 이내 {np.mean(d <= 3) * 100:.0f}%")
    if status_diff:
        print(f"사람이 나왔는지 판단이 다른 시행 {len(status_diff)}개")


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")
    p = argparse.ArgumentParser(description="첫 노출 라벨링")
    p.add_argument("--session", default=None, help="세션 폴더. 생략하면 C:\\shadow_data 아래 가장 최근 세션(파일럿 제외)")
    p.add_argument("--data-root", default=DATA_ROOT)
    p.add_argument("--labeler", help="라벨링하는 사람 이름(파일 이름에 들어감)")
    p.add_argument("--second", action="store_true", help="두 번째 사람: 정해진 20%% 시행만")
    p.add_argument("--include-invalid", action="store_true", help="무효(x) 시행도 라벨링")
    p.add_argument("--compare", nargs=2, metavar=("이름1", "이름2"), help="두 사람의 라벨 비교")
    p.add_argument("--people", action="store_true", help="사람이 화면에 보인 구간을 영상에서 자동으로 찾아 people.csv로")
    p.add_argument("--entry-bottom", type=int, default=None,
                   help="후보 찾는 진입 영역(분홍 상자)의 아래 끝을 이 y(픽셀)까지 늘린다. hallA는 480(격자 아래 끝). 녹화 파일은 그대로")
    p.add_argument("--shift", action="store_true", help="카메라가 움직이지 않았나: 10초마다 첫 프레임과 비교해 밀린 픽셀 -> camera_shift.csv")
    p.add_argument("--shift-ref", default=None, help="--shift와 함께: 이 세션의 첫 프레임과도 비교(다른 날 같은 자리였나)")
    a = p.parse_args()
    session = Path(a.session) if a.session else find_session(a.data_root)
    print(f"세션: {session}")
    if a.compare:
        compare(session, *a.compare)
        return
    if a.people:
        find_people(session)
        return
    if a.shift:
        camera_shift(session, Path(a.shift_ref) if a.shift_ref else None)
        return
    if not a.labeler:
        p.error("--labeler 이름을 넣으세요(예: --labeler 진석)")
    run_labeling(session, a.labeler, a.second, a.include_invalid, a.entry_bottom)


if __name__ == "__main__":
    main()
