r"""데이터 수집 녹화기 (3단계).

    python recorder.py --camera 1 --location 복도A --condition B --walkers 진석 규호 우주
    python recorder.py --source 녹화.avi --location 복도A --condition B --walkers 가 나 다     (동영상으로 시험)
    python recorder.py --camera 1 --location 복도A --condition B --walkers 가 나 다 --pilot  (파일럿은 따로 저장)
    python recorder.py --location hallA --condition B --walkers 가 나 --detect   (시험 세션: 고정 모델로 실시간 검출, 2026-11-02)

키: r 녹화 시작/종료   s 시행 시작   x 직전 시행 무효   p 정지 스윕 위치   l 스탠드 끔/켬
    d 교란 시작/종료   c 최근 60초 노이즈   e 영역 다시 지정(녹화 중 불가)   q 종료
    [ / ] 노출 한 단계 내림 / 올림(대기 중에만, events.csv에 기록. 화면 왼쪽 위에 노출과 바닥의 가장 밝은 값)
    b 변화 화면 기준선 초기화   + / - 변화 화면 증폭   m 흑백 / 색 전환 (이 넷은 화면에만 영향, 기록하지 않음)

구조: 카메라(또는 동영상)를 받는 스레드 -> 처리·저장 스레드 -> 화면(주 스레드).
화면이 잠깐 멈춰도 받기·저장은 멈추지 않는다. 키 입력은 누른 시각 이후 처음 받은 프레임에 붙는다.
화면 오른쪽 색깔 화면(최근 5초 대비 밝기 변화, live_change_view.ChangeMap)은 화면 스레드에서만 계산한다.
저장되는 영상·CSV와는 무관하다. --no-change-view로 끌 수 있다.
저장(세션 폴더 <data-root>/<날짜>_<시분>_<장소>_<조건>/, 예: C:\shadow_data\20261028_1530_hallA_B):
  video_000.avi ..., frames.csv
                          r을 누를 때마다 새 묶음(두 번째부터 video_2_000.avi, frames_2.csv).
                          영상은 5분(또는 3GB)마다 다음 번호 파일로 넘어간다. frames.csv의
                          video_file, video_frame 칸이 각 프레임이 어느 파일의 몇 번째인지 알려 준다.
  events.csv              모든 키 입력
  trials.csv              시행 순서표(seed 포함)
  session.json            카메라 설정, 해상도, 실측 fps, 코덱, 영역 좌표, seed, 프로그램 버전
  live_scores.csv ...     (--detect만) 녹화 묶음마다 프레임별 M0·M1·M2 점수, 경보, 받은 뒤 점수까지 걸린 시간(live_detect.LiveDetector).
                          쓴 기준·모델은 session.json의 그 묶음 "live"에. 저장 데이터(영상·frames.csv)는 --detect가 없을 때와 같다.
"""
import os

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

import argparse
import collections
import csv
import datetime
import json
import math
import platform
import queue
import random
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

import live_change_view
import probe_camera
import roi_tools

VERSION = "0.5 (2026-11-02)"
CONDITIONS = ["B", "S1", "S2", "S3", "BL", "S1L", "S2L", "S3L", "E", "EL", "U", "N", "P2"]
# B·S1·S2·S3 = 지금 타일(어두운 바닥), 뒤에 L = 밝은 매트를 깐 바닥, E·EL = 긴 빈 장면(사람 없음), U·N = 옛 계획(안 씀)
SPEEDS = ["보통", "빠르게"]
PATHS = ["가운데", "옆"]
VIDEO_FOURCC = "MJPG"  # OpenCV 내장 MJPEG 저장(프레임당 약 2.5ms). 한글 경로는 못 연다
VIDEO_QUALITY = 95
SEGMENT_SECONDS = 300  # 내장 AVI 저장은 파일이 4GB를 넘으면 마무리하다 프로그램째 죽는다 -> 5분마다 새 파일
SEGMENT_BYTES = 3.0e9  # 장면이 복잡해 파일이 빨리 커지면 5분이 안 돼도 나눈다
GRAPH_SECONDS = 10
NOISE_SECONDS = 60
EXPOSURE_RANGE = (-11, -6)  # C920: -5부터는 30fps가 안 나온다(2026-10-27). -8 이하는 깜빡임 시험을 안 했다
RAW_LIMIT = 230  # 바닥 원본 값이 이보다 밝으면 그림자가 255에 막혀 잘린다(CLAUDE.md 5-1)
FONT = cv2.FONT_HERSHEY_SIMPLEX
KOREAN_FONT = r"C:\Windows\Fonts\malgun.ttf"


def now_wall():
    return datetime.datetime.now().isoformat(timespec="milliseconds")


def luma(bgr):
    bgr = np.asarray(bgr, dtype=float)
    return 0.114 * bgr[..., 0] + 0.587 * bgr[..., 1] + 0.299 * bgr[..., 2]


# ---------------------------------------------------------------------------
# 시행 순서표
# ---------------------------------------------------------------------------

def make_trials(walkers, repeats, seed):
    """걷는 사람 x 속도 x 경로를 repeats번 반복하고 seed로 섞는다."""
    base = [(w, s, p) for w in walkers for s in SPEEDS for p in PATHS]
    trials = [{"plan_no": 0, "walker": w, "speed": s, "path": p, "repeat": r}
              for r in range(1, repeats + 1) for (w, s, p) in base]
    random.Random(seed).shuffle(trials)
    for i, t in enumerate(trials, 1):
        t["plan_no"] = i
    return trials


# ---------------------------------------------------------------------------
# 받는 스레드: 카메라 또는 동영상
# ---------------------------------------------------------------------------

class Source(threading.Thread):
    """프레임을 받자마자 시각을 찍어 큐에 넣는다. 여기서는 다른 일을 하지 않는다."""

    def __init__(self, args, out_queue):
        super().__init__(daemon=True, name="source")
        self.args = args
        self.q = out_queue
        self.ready = threading.Event()
        self.ended = threading.Event()
        self.end_reason = None
        self.info = {}
        self.overflow = 0
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        try:
            if self.args.source:
                self._run_file()
            else:
                self._run_camera()
        except Exception as e:  # 받는 쪽이 죽어도 저장은 마무리되게 한다
            self.end_reason = f"error: {e!r}"
        finally:
            if self.end_reason is None:
                self.end_reason = "stopped"
            self.ready.set()
            self.ended.set()

    def _push(self, seq, frame, t):
        try:
            self.q.put_nowait((seq, frame, t, now_wall()))
        except queue.Full:
            self.overflow += 1  # 처리 스레드가 30초 넘게 밀린 경우. 정상이라면 일어나지 않는다

    def _run_camera(self):
        a = self.args
        saved = probe_camera.load_camera_settings(probe_camera.DEFAULT_CAMERA_SETTINGS)
        if saved is not None and a.exposure is not None:
            # 바닥마다 노출을 한 번 정해 고정한다(밝은 판 바닥 = -7, CLAUDE.md 10번 2026-10-29). 나머지 값은 파일 그대로
            saved = dict(saved, manual=dict(saved["manual"], exposure=a.exposure))
        cap, applied = probe_camera.open_configured(a.camera, a.width, a.height, a.fps, a.fourcc, saved)
        if cap is None:
            self.end_reason = f"카메라 {a.camera}번을 열지 못했습니다"
            return
        try:
            self.info = {"type": "camera", "index": a.camera, "applied_manual_values": applied,
                         "settings_at_open": probe_camera.read_camera_settings(cap, a.camera)}
            self.ready.set()
            seq = 0
            while not self._stop:
                ok, frame = cap.read()
                t = time.perf_counter()
                if not ok:
                    self.end_reason = "camera_disconnected"
                    return
                self._push(seq, frame, t)
                seq += 1
        finally:
            cap.release()

    def _run_file(self):
        cap = cv2.VideoCapture(self.args.source)
        if not cap.isOpened():
            self.end_reason = f"동영상을 열지 못했습니다: {self.args.source}"
            return
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.info = {"type": "file", "path": str(Path(self.args.source).resolve()), "file_fps": fps,
                     "file_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT))}
        self.ready.set()
        t_next = time.perf_counter()
        seq = 0
        try:
            while not self._stop:
                ok, frame = cap.read()
                if not ok:
                    self.end_reason = "file_end"
                    return
                t_next += 1.0 / fps  # 실시간 속도로 흘려보낸다(카메라와 같은 코드 경로)
                delay = t_next - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                self._push(seq, frame, time.perf_counter())
                seq += 1
        finally:
            cap.release()


# ---------------------------------------------------------------------------
# 처리·저장 스레드
# ---------------------------------------------------------------------------

class Recorder(threading.Thread):
    def __init__(self, args, session_dir, frames_q, source, regions, trials):
        super().__init__(daemon=True, name="recorder")
        self.args = args
        self.dir = session_dir
        self.q = frames_q
        self.source = source
        self.regions = regions
        self.trials = trials
        self.commands = queue.Queue()
        self.lock = threading.Lock()
        self.quit = threading.Event()  # q: 끝내라는 신호
        self.done = threading.Event()  # 녹화 묶음을 닫고 파일 정리를 다 마쳤다는 신호
        self.nominal = 1.0 / args.fps

        # 녹화 상태
        self.recording = False
        self.take = 0
        self.takes = []
        self.writer = None
        self.frames_file = None
        self.frames_csv = None
        self.frame_idx = 0
        self.take_info = None
        self.seg = None  # 지금 쓰는 영상 조각 {"file", "writing_to", "first_frame", "frames"}
        self.suffix = ""
        self.segment_frames = int(args.fps * SEGMENT_SECONDS)
        self.session_tag = f"{datetime.datetime.now():%Y%m%d_%H%M%S}"

        # 시행·표시 상태
        self.next_trial = 0
        self.trial_count = 0
        self.last_trial = None
        self.sweep_pos = 0
        self.lamp_on = True
        self.disturbing = False
        self.message = ("", 0.0)
        self.noise_text = ""
        self.exposure = self.exposure0 = camera_exposure(source.info)  # 동영상 입력이면 None
        self.raw_max = None  # 격자 칸·기준영역 원본 평균 중 가장 밝은 색 성분(0~255)

        # 받은 프레임 통계(과거만 사용)
        self.latest = None
        self.latest_t = None
        self.prev_t = None
        self.prev_dt = None
        self.recv_times = collections.deque(maxlen=90)
        self.history = collections.deque(maxlen=int(NOISE_SECONDS * args.fps * 1.2))  # (t, ROI 밝기, 기준 밝기)
        self.long_gaps = 0
        self.dropped = 0
        self.proc_ms = 0.0
        self.detector = None  # --detect: live_detect.LiveDetector(main에서 start 전에 넣는다)

        self.events_file = open(self.dir / "events.csv", "w", newline="", encoding="utf-8-sig")
        self.events_csv = csv.writer(self.events_file)
        self.events_csv.writerow(["t_perf", "wall_time", "take", "frame", "event", "value",
                                  "trial_no", "plan_no", "walker", "speed", "path"])

    # -- 주 스레드에서 부르는 것 --------------------------------------------

    def send(self, key, value=None):
        self.commands.put((key, time.perf_counter(), now_wall(), value))

    def snapshot(self):
        with self.lock:
            return {
                "frame": self.latest,
                "frame_t": self.latest_t,
                "recording": self.recording,
                "take": self.take,
                "frame_idx": self.frame_idx,
                "rec_start": self.take_info["t_start"] if self.take_info else None,
                "fps": (len(self.recv_times) - 1) / (self.recv_times[-1] - self.recv_times[0])
                if len(self.recv_times) > 2 else 0.0,
                "long_gaps": self.long_gaps,
                "dropped": self.dropped,
                "proc_ms": self.proc_ms,
                "history": list(self.history)[-int(GRAPH_SECONDS * self.args.fps * 1.5):],
                "message": self.message,
                "noise": self.noise_text,
                "next_trial": self.trials[self.next_trial] if self.next_trial < len(self.trials) else None,
                "trial_progress": (self.next_trial, len(self.trials)),
                "sweep": self.sweep_pos,
                "lamp_on": self.lamp_on,
                "disturbing": self.disturbing,
                "regions": self.regions,
                "overflow": self.source.overflow,
                "exposure": self.exposure,
                "exposure0": self.exposure0,
                "raw_max": self.raw_max,
            }

    # -- 스레드 본체 ---------------------------------------------------------

    def run(self):
        pending = []
        try:
            while True:
                while True:
                    try:
                        pending.append(self.commands.get_nowait())
                    except queue.Empty:
                        break
                try:
                    seq, frame, t, wall = self.q.get(timeout=0.2)
                except queue.Empty:
                    if self.source.ended.is_set() and self.q.empty():
                        break  # 카메라가 끊겼거나 동영상이 끝남: 남은 키를 처리하고 마무리
                    # 프레임이 한동안 안 들어와도 q 같은 키는 처리되게 한다
                    stale = [c for c in pending if c[1] <= time.perf_counter() - 0.5]
                    pending = [c for c in pending if c not in stale]
                    for c in stale:
                        self._command(*c)
                    if self.quit.is_set():
                        break
                    continue
                # 이 프레임을 받기 전에 누른 키부터 처리한다
                ready = [c for c in pending if c[1] <= t]
                pending = [c for c in pending if c[1] > t]
                for c in ready:
                    self._command(*c)
                if self.quit.is_set():
                    break
                self._process(frame, t, wall)
        finally:
            for c in pending:
                self._command(*c)
            if self.recording:
                self._stop_take(time.perf_counter(), now_wall(), reason=self.source.end_reason or "quit")
            if self.detector is not None:
                self.detector.close()  # 남은 프레임 점수를 다 적고 live_scores*.csv를 닫는다
            self.events_file.close()
            self.done.set()

    def _say(self, text):
        with self.lock:
            self.message = (text, time.perf_counter())

    def _log(self, t, wall, event, value="", trial=None):
        trial = trial or {}
        self.events_csv.writerow([f"{t:.6f}", wall, self.take if self.recording else "",
                                  self.frame_idx if self.recording else "", event, value,
                                  trial.get("trial_no", ""), trial.get("plan_no", ""),
                                  trial.get("walker", ""), trial.get("speed", ""), trial.get("path", "")])
        self.events_file.flush()

    def _command(self, key, t, wall, value):
        if key == "r":
            if self.recording:
                self._log(t, wall, "rec_stop")
                self._stop_take(t, wall)
            elif self.regions is None:
                self._log(t, wall, "rec_blocked", "no_regions")
                self._say("영역이 없어 녹화할 수 없습니다. e로 먼저 지정하세요.")
            else:
                self._start_take(t, wall)
                self._log(t, wall, "rec_start")
        elif key == "s":
            if not self.recording:
                self._log(t, wall, "trial_ignored", "not_recording")
                self._say("녹화 중이 아닙니다. r로 녹화를 먼저 시작하세요.")
                return
            self.trial_count += 1
            if self.next_trial < len(self.trials):
                trial = dict(self.trials[self.next_trial], trial_no=self.trial_count)
                self.next_trial += 1
            else:
                trial = {"trial_no": self.trial_count}
            self.last_trial = trial
            self._log(t, wall, "trial_start", "", trial)
            self._say(f"시행 {self.trial_count} 시작: {trial.get('walker', '?')}, {trial.get('speed', '?')}, "
                      f"{trial.get('path', '?')}")
        elif key == "x":
            if self.last_trial is None:
                self._log(t, wall, "invalid_ignored", "no_trial")
                self._say("무효로 표시할 시행이 없습니다.")
                return
            trial = self.last_trial
            self._log(t, wall, "trial_invalid", "", trial)
            if "plan_no" in trial:  # 같은 조합을 순서표 맨 뒤에 다시 넣어 횟수를 맞춘다
                self.trials.append({k: trial[k] for k in ("plan_no", "walker", "speed", "path", "repeat")})
                self._write_trials()
            self._say(f"시행 {trial['trial_no']} 무효. 같은 조합을 순서표 끝에 다시 넣었습니다.")
            self.last_trial = None
        elif key == "p":
            self.sweep_pos += 1
            self._log(t, wall, "sweep", self.sweep_pos)
            self._say(f"정지 스윕 위치 {self.sweep_pos}")
        elif key == "l":
            self.lamp_on = not self.lamp_on
            self._log(t, wall, "lamp", "on" if self.lamp_on else "off")
            self._say("스탠드 " + ("켬" if self.lamp_on else "끔"))
        elif key == "d":
            self.disturbing = not self.disturbing
            self._log(t, wall, "disturb", "start" if self.disturbing else "end")
            self._say("교란 " + ("시작" if self.disturbing else "끝"))
        elif key == "c":
            text, value = self._noise(t)
            self._log(t, wall, "noise", value)
            with self.lock:
                self.noise_text = text
            self._say(text)
        elif key == "e_blocked":
            self._log(t, wall, "regions_edit_blocked", "recording")
            self._say("녹화 중에는 영역을 바꿀 수 없습니다. r로 녹화를 끝낸 뒤 e를 누르세요.")
        elif key == "regions":
            with self.lock:
                self.regions = value
            self._log(t, wall, "regions_changed", str(roi_tools.regions_path(self.args.location).name))
            self._write_session()
            self._say("영역을 새로 저장했습니다.")
        elif key == "exposure":
            self._change_exposure(t, wall, value)
        elif key == "q":
            self._log(t, wall, "quit")
            self.quit.set()

    def _change_exposure(self, t, wall, step):
        """대기 중에만 노출을 한 단계 바꾼다. 녹화 묶음마다 camera_at_start에도 실제 값이 남는다."""
        if self.recording:
            self._log(t, wall, "exposure_blocked", "recording")
            self._say("녹화 중에는 노출을 바꿀 수 없습니다. r로 녹화를 끝낸 뒤 [ ]를 누르세요.")
            return
        if self.exposure is None:
            self._say("카메라 입력이 아니어서 노출을 바꿀 수 없습니다.")
            return
        want = min(max(self.exposure + step, EXPOSURE_RANGE[0]), EXPOSURE_RANGE[1])
        if want == self.exposure:
            self._say(f"노출은 {EXPOSURE_RANGE[0]}~{EXPOSURE_RANGE[1]} 사이만 됩니다(-5부터는 30fps가 안 나옴).")
            return
        try:
            probe_camera.dshow_set_manual(self.args.camera, {"exposure": want})
            got = probe_camera.settings_value(probe_camera.dshow_read(self.args.camera) or {}, "exposure")
        except OSError as e:
            self._log(t, wall, "exposure_failed", str(e))
            self._say(f"노출을 바꾸지 못했습니다: {e}")
            return
        self.exposure = got[0] if got else want
        self._log(t, wall, "exposure", self.exposure)
        self._say(f"노출 {self.exposure} (시작 값 {self.exposure0}). 바닥 값이 {RAW_LIMIT} 밑인지 보고 b를 누른 뒤 시작하세요."
                  + (" -8 이하는 깜빡임 시험을 안 했습니다." if self.exposure < -7 else ""))

    def _noise(self, t):
        """최근 60초 ROI 평균 밝기의 변동률(표준편차/평균). 지금까지 받은 프레임만 쓴다."""
        with self.lock:
            hist = [h for h in self.history if h[0] >= t - NOISE_SECONDS and h[0] <= t]
        if len(hist) < 30:
            return "노이즈: 기록이 아직 부족합니다", ""
        y = np.array([h[1] for h in hist])
        span = hist[-1][0] - hist[0][0]
        cv_pct = 100 * y.std(ddof=1) / y.mean()
        return f"노이즈(최근 {span:.0f}초): ROI 변동률 {cv_pct:.3f}%", f"{cv_pct:.4f}"

    # -- 프레임 처리 ---------------------------------------------------------

    def _process(self, frame, t, wall):
        p0 = time.perf_counter()
        dt = None if self.prev_t is None else t - self.prev_t
        # 누락: 1.5배 넘는 간격. 도착 시각만 흔들린 경우는 다음 간격이 짧아지므로 두 간격 합으로 거른다
        if self.prev_dt is not None and self.prev_dt > 1.5 * self.nominal and self.prev_dt + dt > 2.5 * self.nominal:
            self.dropped += 1
        if dt is not None and dt > 1.5 * self.nominal:
            self.long_gaps += 1
        bright = probe_camera.frame_brightness(frame)
        regions = self.regions
        cells = ref = lcells = lref = None
        if regions is not None:
            try:
                cells, ref = regions.cell_means(frame)
                lcells, lref = regions.cell_means(frame, linear=True)
            except ValueError as e:
                self._say(str(e))
                regions = None
        rec_no = None  # 이 프레임의 frames.csv 프레임 번호(녹화 중일 때만)
        if self.recording:
            seg = self.seg
            if seg["frames"] >= self.segment_frames or (
                    seg["frames"] % 300 == 0 and seg["frames"] and os.path.getsize(seg["writing_to"]) > SEGMENT_BYTES):
                self._close_segment()
                if not self._open_segment():
                    self._say("다음 영상 파일을 열지 못해 녹화를 멈췄습니다.")
                    self._stop_take(t, wall, reason="video_open_failed")
            if self.recording:
                seg = self.seg
                self.writer.write(frame)
                row = [self.frame_idx, seg["file"], seg["frames"], f"{t:.6f}", wall,
                       "" if dt is None else f"{dt * 1000:.3f}", None, f"{bright:.3f}"]
                row += [f"{v:.3f}" for v in ref] + [f"{v:.3f}" for v in cells.ravel()]
                row += [f"{v:.6f}" for v in lref] + [f"{v:.6f}" for v in lcells.ravel()]
                proc = (time.perf_counter() - p0) * 1000
                row[6] = f"{proc:.3f}"
                self.frames_csv.writerow(row)
                if self.frame_idx % 30 == 0:
                    self.frames_file.flush()
                self._take_times.append(t)
                rec_no = self.frame_idx
                seg["frames"] += 1
                self.frame_idx += 1
        if self.detector is not None and lcells is not None:
            self.detector.push(t, lref, lcells, regions, rec_no)
        proc = (time.perf_counter() - p0) * 1000
        with self.lock:
            self.latest = frame
            self.latest_t = t
            self.recv_times.append(t)
            self.proc_ms = proc
            if regions is not None:
                roi_y = float((luma(cells) * regions.cell_pixels).sum() / regions.cell_pixels.sum())
                self.history.append((t, roi_y, float(luma(ref))))
                self.raw_max = float(max(cells.max(), ref.max()))
        self.prev_dt = dt
        self.prev_t = t

    # -- 녹화 묶음 -----------------------------------------------------------

    def _open_segment(self):
        """이 묶음의 다음 영상 조각을 연다."""
        k = len(self.take_info["videos"])
        final = self.dir / f"video{self.suffix}_{k:03d}.avi"
        if str(final).isascii():
            target = final
        else:  # 내장 MJPEG 저장은 한글 경로를 못 열어서, 영문 경로에 쓰다가 조각을 닫을 때 세션 폴더로 옮긴다
            target = Path(self.args.data_root) / f"_writing_{self.session_tag}_take{self.take}_{k:03d}.avi"
        w, h = self.regions.frame_size
        writer = cv2.VideoWriter(str(target), cv2.CAP_OPENCV_MJPEG, cv2.VideoWriter_fourcc(*VIDEO_FOURCC),
                                 self.args.fps, (w, h))
        if not writer.isOpened():
            self._say(f"영상 파일을 열지 못했습니다: {target}")
            return False
        writer.set(cv2.VIDEOWRITER_PROP_QUALITY, VIDEO_QUALITY)
        self.writer = writer
        self.seg = {"file": final.name, "writing_to": str(target), "first_frame": self.frame_idx, "frames": 0}
        self.take_info["videos"].append(self.seg)
        self._write_session()
        return True

    def _close_segment(self):
        self.writer.release()
        self.writer = None
        final = self.dir / self.seg["file"]
        if Path(self.seg["writing_to"]) != final:
            os.replace(self.seg["writing_to"], final)
        self.seg["writing_to"] = None
        self._write_session()

    def _start_take(self, t, wall):
        self.take += 1
        self.suffix = "" if self.take == 1 else f"_{self.take}"
        frames = self.dir / f"frames{self.suffix}.csv"
        self.frame_idx = 0
        self._take_times = []
        camera_now = None
        if not self.args.source:
            try:
                camera_now = probe_camera.dshow_read(self.args.camera)
            except OSError as e:
                camera_now = {"error": str(e)}
        self.take_info = {"take": self.take, "frames_csv": frames.name, "videos": [],
                          "codec": {"fourcc": VIDEO_FOURCC, "backend": "CV_MJPEG", "quality": VIDEO_QUALITY,
                                    "segment_seconds": SEGMENT_SECONDS, "segment_bytes": SEGMENT_BYTES},
                          "t_start": t, "wall_start": wall, "camera_at_start": camera_now}
        self.takes.append(self.take_info)
        if not self._open_segment():
            self.takes.pop()
            self.take -= 1
            return
        self.frames_file = open(frames, "w", newline="", encoding="utf-8")
        self.frames_csv = csv.writer(self.frames_file)
        n = self.regions.n_cells
        header = ["frame", "video_file", "video_frame", "t_perf", "wall_time", "dt_ms", "proc_ms", "brightness",
                  "ref_b", "ref_g", "ref_r"]
        header += [f"c{k:02d}_{ch}" for k in range(n) for ch in "bgr"]
        header += ["lref_b", "lref_g", "lref_r"] + [f"lc{k:02d}_{ch}" for k in range(n) for ch in "bgr"]
        self.frames_csv.writerow(header)
        if self.detector is not None:
            # v2 검출은 "live_v2"에 적는다("live"는 free_eval이 v1 M0·M1·M2 경보와 맞춰 보는 자리라 섞지 않는다, 2026-12-02)
            key = "live_v2" if getattr(self.detector, "version", "v1") == "v2" else "live"
            self.take_info[key] = self.detector.start_take(self.suffix)
        with self.lock:
            self.recording = True
        self._write_session()
        self._say(f"녹화 {self.take} 시작")

    def _stop_take(self, t, wall, reason="r"):
        with self.lock:
            self.recording = False
        if self.writer is not None:
            self._close_segment()
        self.frames_file.close()
        if self.detector is not None:
            self.detector.stop_take()
        stats = probe_camera.interval_stats(self._take_times, self.args.fps) if self._take_times else {}
        self.take_info.update({"t_stop": t, "wall_stop": wall, "stop_reason": reason, "frames": self.frame_idx,
                               "measured": stats})
        self._write_session()
        self._say(f"녹화 {self.take} 끝: {self.frame_idx}프레임, 영상 {len(self.take_info['videos'])}개, "
                  f"실측 {stats.get('fps', 0):.2f}fps")

    def _write_trials(self):
        write_trials(self.dir / "trials.csv", self.trials, self.args.seed)

    def _write_session(self):
        write_session(self.dir, self.args, self.source, self.regions, self.takes)


def write_trials(path, trials, seed):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["plan_no", "walker", "speed", "path", "repeat", "seed"])
        for i, t in enumerate(trials):
            w.writerow([t["plan_no"], t["walker"], t["speed"], t["path"], t["repeat"], seed if i == 0 else ""])


def write_session(session_dir, args, source, regions, takes, ended=None):
    data = {
        "program": "recorder.py",
        "version": VERSION,
        "computer": platform.node(),  # 어느 노트북에서 찍었는지
        "args": {k: v for k, v in vars(args).items()},
        "location": args.location,
        "condition": args.condition,
        "walkers": args.walkers,
        "repeats": args.repeats,
        "trial_seed": args.seed,
        "source": source.info,
        "requested": {"width": args.width, "height": args.height, "fps": args.fps, "fourcc": args.fourcc},
        "regions": regions.to_dict() if regions is not None else None,
        "takes": takes,
        "updated_at": now_wall(),
        "ended": ended,
    }
    tmp = session_dir / "session.json.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)
    os.replace(tmp, session_dir / "session.json")


def camera_exposure(info):
    """카메라를 열 때 실제로 읽은 노출 값. 동영상 입력이거나 못 읽었으면 None."""
    try:
        return info["settings_at_open"]["directshow"]["camera_control"]["exposure"]["value"]
    except (KeyError, TypeError):
        return None


# ---------------------------------------------------------------------------
# 화면
# ---------------------------------------------------------------------------

def exposure_line(snap):
    exp, raw = snap["exposure"], snap["raw_max"]
    head = "exposure -" if exp is None else f"exposure {exp}" + (f" (start {snap['exposure0']})" if exp != snap["exposure0"] else "")
    if raw is None:
        return head
    tail = "  TOO BRIGHT: shadow clipped" if raw >= RAW_LIMIT else ""
    keys = "[ ]: locked while REC" if snap["recording"] else "[ ]: change"
    return f"{head}   floor max {raw:.0f} / {RAW_LIMIT}{tail}   {keys}"


def exposure_color(raw):
    if raw is None or raw < RAW_LIMIT - 10:
        return (255, 255, 255)
    return (80, 80, 255) if raw >= RAW_LIMIT else (0, 190, 255)  # 230 이상 빨강, 220~229 주황

class KoreanText:
    """한글 글자 띠. 같은 내용은 다시 그리지 않는다(프레임마다 수 ms를 아끼려고)."""

    def __init__(self, size=20):
        from PIL import ImageFont
        self.font = ImageFont.truetype(KOREAN_FONT, size)
        self.cache = {}

    def band(self, lines, width, line_h=28, colors=None):
        key = (tuple(lines), width, tuple(colors or ()))
        img = self.cache.get(key)
        if img is None:
            from PIL import Image, ImageDraw
            pil = Image.new("RGB", (width, line_h * len(lines) + 8), (24, 24, 24))
            draw = ImageDraw.Draw(pil)
            for i, line in enumerate(lines):
                color = (colors[i] if colors else (235, 235, 235))
                draw.text((10, 4 + i * line_h), line, font=self.font, fill=color[::-1])
            img = np.array(pil)[:, :, ::-1].copy()
            if len(self.cache) > 200:
                self.cache.clear()
            self.cache[key] = img
        return img


def draw_graph(history, width, height=150, now=None):
    """최근 10초 ROI 평균 밝기(노랑)와 기준영역 밝기(하늘색). 창 안 평균 대비 %로 그린다."""
    g = np.full((height, width, 3), 16, np.uint8)
    cv2.putText(g, f"last {GRAPH_SECONDS}s  ROI (yellow) / REF (cyan), % from window mean", (8, 16), FONT, 0.45,
                (200, 200, 200), 1, cv2.LINE_AA)
    if len(history) < 3:
        return g
    t_end = now if now is not None else history[-1][0]
    pts = [h for h in history if h[0] >= t_end - GRAPH_SECONDS]
    if len(pts) < 3:
        return g
    t = np.array([p[0] for p in pts])
    series = []
    for i in (1, 2):
        y = np.array([p[i] for p in pts])
        series.append(100 * (y / y.mean() - 1))
    span = max(0.5, float(max(np.abs(s).max() for s in series)) * 1.15)
    top, bot = 24, height - 8
    mid = (top + bot) / 2
    cv2.line(g, (0, int(mid)), (width, int(mid)), (60, 60, 60), 1)
    for s, color in zip(series, ((0, 220, 255), (255, 200, 0))):
        x = (t - (t_end - GRAPH_SECONDS)) / GRAPH_SECONDS * (width - 1)
        y = mid - s / span * (bot - top) / 2
        cv2.polylines(g, [np.stack([x, y], 1).round().astype(np.int32)], False, color, 1, cv2.LINE_AA)
    cv2.putText(g, f"+{span:.2f}%", (width - 80, top + 10), FONT, 0.4, (160, 160, 160), 1, cv2.LINE_AA)
    cv2.putText(g, f"-{span:.2f}%", (width - 80, bot), FONT, 0.4, (160, 160, 160), 1, cv2.LINE_AA)
    return g


def text_block(img, lines, colors=None, indents=None, y0=22, step=22, size=0.5):
    """왼쪽 위에 글자 몇 줄. 뒤를 어둡게 깔고 얇은 글자로 쓴다.
    (OpenCV 5는 굵기에 따라 글자 폭이 달라져 굵은 검은 테두리 글자와 얇은 글자가 어긋난다.)"""
    colors = colors or [(255, 255, 255)] * len(lines)
    indents = indents or [10] * len(lines)
    right = max(x + cv2.getTextSize(t, FONT, size, 1)[0][0] for t, x in zip(lines, indents)) + 8
    box = img[0:y0 + step * (len(lines) - 1) + 8, 0:min(right, img.shape[1])]
    box[:] = (box * 0.35).astype(np.uint8)
    for i, (t, x, c) in enumerate(zip(lines, indents, colors)):
        cv2.putText(img, t, (x, y0 + i * step), FONT, size, c, 1, cv2.LINE_AA)


def change_panel(change, regions, scale, size, mode=3):
    """오른쪽 변화 화면: 최근 tau초 대비 밝기 변화 + 바닥 칸.
    mode 3 = 흑백(바탕 흰색, 어두워진 곳만 검게, 기본), 0 = 색(파랑 = 어두워짐, 빨강 = 밝아짐). m 키로 바꾼다."""
    w, h = size
    if change.rel_s is None:
        panel = np.full((h, w, 3), 40, np.uint8)
        text_block(panel, ["change view: waiting for frames..."])
        return panel, None
    panel = change.image(mode)
    if (w, h) != (panel.shape[1], panel.shape[0]):
        panel = cv2.resize(panel, (w, h), interpolation=cv2.INTER_LINEAR)
    if regions is not None:
        regions.draw(panel, scale, numbers=False, grid_color=(70, 70, 70))  # 연한 회색 바탕이라 격자는 어둡게
    mn, (x, y) = change.darkest()
    spot = None
    if mn < -0.01:  # 1% 넘게 어두워진 곳: 양쪽 화면 같은 위치에 노란 원
        spot = (int(x * w / live_change_view.PW), int(y * h / live_change_view.PH))
        cv2.circle(panel, spot, 18, (0, 215, 255), 2, cv2.LINE_AA)
    wait = change.warmup_left()
    legend = "black = darker (shadow)" if mode == 3 else "blue = darker   red = brighter"
    text_block(panel, [f"CHANGE vs last {change.tau:.0f}s   {legend}",
                       (f"baseline warming up {change.tau - wait:.0f}/{change.tau:.0f}s" if wait > 0 else
                        f"x{change.gain:.0f} (1% = {change.gain / 100:.0f} steps)   darkest {mn * 100:+.2f}%"),
                       "b: reset   + / -: gain   m: color / BW"])
    return panel, spot


def render(snap, args, ktext, scale, change=None, mode=3, det=None):
    """det = LiveDetector.snapshot()(--detect일 때): 경보 테두리, 검출 줄, 아래 점수 띠."""
    frame = snap["frame"]
    w = int(round(args.width * scale))
    h = int(round(args.height * scale))
    if frame is None:
        view = np.zeros((h, w, 3), np.uint8)
        cv2.putText(view, "waiting for frames...", (20, 40), FONT, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    else:
        view = cv2.resize(frame, (w, int(round(frame.shape[0] * scale))), interpolation=cv2.INTER_AREA)
        if snap["regions"] is not None:
            snap["regions"].draw(view, scale)
    right = None
    if change is not None:
        right, spot = change_panel(change, snap["regions"], scale, (view.shape[1], view.shape[0]), mode)
        if spot is not None:
            cv2.circle(view, spot, 18, (0, 215, 255), 2, cv2.LINE_AA)
    now = time.perf_counter()
    # 영문 상태 줄(위)
    if snap["recording"]:
        el = now - snap["rec_start"]
        status = f"REC {int(el // 60):02d}:{el % 60:04.1f}  take {snap['take']}  frame {snap['frame_idx']}"
    else:
        status = "STANDBY (r: record)"
    lines = [status,
             f"fps {snap['fps']:5.2f}   long gaps {snap['long_gaps']}   dropped {snap['dropped']}   proc {snap['proc_ms']:4.1f} ms",
             f"condition {args.condition}"]
    colors = [(80, 80, 255) if snap["recording"] else (255, 255, 255)] + [(255, 255, 255)] * (len(lines) - 1)
    lines.append(exposure_line(snap))
    colors.append(exposure_color(snap["raw_max"]))
    if snap["overflow"]:
        lines.append(f"QUEUE OVERFLOW {snap['overflow']} frames lost")
        colors.append((255, 255, 255))
    text_block(view, lines, colors, indents=[32] + [10] * (len(lines) - 1))
    if snap["recording"]:
        cv2.circle(view, (17, 17), 7, (0, 0, 255), -1, cv2.LINE_AA)
    # 한글 안내 띠
    nt = snap["next_trial"]
    done, total = snap["trial_progress"]
    trial_line = (f"다음: {nt['walker']}, {nt['speed']}, {nt['path']} 경로   ({done + 1}/{total})" if nt
                  else f"순서표 끝 ({done}/{total})")
    state = f"조건 {args.condition}   정지 스윕 {snap['sweep']}   스탠드 {'켬' if snap['lamp_on'] else '끔'}   " \
            f"교란 {'중' if snap['disturbing'] else '아님'}"
    msg, t_msg = snap["message"]
    msg_line = msg if msg and now - t_msg < 6 else (snap["noise"] or " ")
    lines = [trial_line, state, msg_line]
    colors = [(120, 255, 120), (235, 235, 235), (120, 220, 255)]
    if det is not None:
        import live_detect
        show = det["show"]
        alarm = now - det["last"][show] < live_detect.BANNER
        if alarm:
            cv2.rectangle(view, (0, 0), (view.shape[1] - 1, view.shape[0] - 1), (0, 0, 255), 8)
        lines.append(f"경보: 모퉁이 뒤에서 사람이 다가옵니다 ({show.upper()})" if alarm else
                     f"실시간 검출 {show.upper()} (고정 기준 {live_detect.TEST_TARGET}: "
                     + " ".join(f"{m.upper()} {k:g}" for m, k in det["k"].items()) + ")")
        colors.append((80, 80, 255) if alarm else (200, 200, 200))
    top = view if right is None else np.hstack([view, right])
    band = ktext.band(lines, top.shape[1], colors=colors)
    graph = draw_graph(snap["history"], top.shape[1], now=None)
    parts = [top, band, graph]
    if det is not None:
        parts.append(live_detect.draw_live_scores(det, top.shape[1]))
    return np.vstack(parts)


# ---------------------------------------------------------------------------

def make_session_dir(args):
    root = Path(args.data_root) / ("pilot" if args.pilot else "")
    root.mkdir(parents=True, exist_ok=True)
    # 시각(시분)까지 넣어 노트북을 바꿔 가며 찍어도 폴더 이름이 겹치지 않게 한다
    base = f"{datetime.datetime.now():%Y%m%d_%H%M}_{args.location}_{args.condition}"
    path, n = root / base, 1
    while path.exists():
        n += 1
        path = root / f"{base}_{n}"
    path.mkdir()
    return path


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")
    p = argparse.ArgumentParser(description="모퉁이 그림자 데이터 수집 녹화기 (3단계)")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--camera", default=None,
                     help="카메라 번호나 이름 일부. 생략하면 camera_settings.json의 카메라를 이름으로 찾는다")
    src.add_argument("--source", help="카메라 대신 동영상 파일(시험·재생용, 같은 코드로 처리)")
    p.add_argument("--location", required=True, help="장소 이름. roi_<장소>.json을 쓴다")
    p.add_argument("--condition", required=True, choices=CONDITIONS)
    p.add_argument("--walkers", nargs="+", required=True, help="걷는 사람 이름 목록")
    p.add_argument("--repeats", type=int, default=None,
                   help="순서표 반복 횟수(기본: B·BL은 24회, 빈 장면 E·EL은 0회, 나머지는 12회가 되도록 걷는 사람 수에 맞춰 정한다)")
    p.add_argument("--seed", type=int, default=None, help="순서표 seed(기본: 무작위로 정해 기록)")
    p.add_argument("--fourcc", default="MJPG", help="카메라 형식(C920은 MJPG)")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--exposure", type=int, default=None,
                   help="노출만 이 값으로 넣는다(예: -7 = 밝은 바닥). 생략하면 camera_settings.json 값")
    p.add_argument("--data-root", default=r"C:\shadow_data", help="저장 위치(OneDrive 밖, 영문 경로)")
    p.add_argument("--pilot", action="store_true", help="파일럿 녹화: <data-root>\\pilot 아래에 따로 저장")
    p.add_argument("--view-scale", type=float, default=None,
                   help="미리보기 배율(기본: 색깔 화면을 같이 띄우면 0.5, 끄면 0.75)")
    p.add_argument("--no-change-view", action="store_true",
                   help="오른쪽 색깔 화면(최근 5초 대비 밝기 변화)을 띄우지 않는다. 저장 데이터는 같다")
    p.add_argument("--detect", action="store_true",
                   help="시험 세션: 7세션으로 고정한 M0·M1·M2로 실시간 검출(화면 경보, 녹화 묶음마다 live_scores*.csv)")
    p.add_argument("--detect-show", choices=["m2", "m1", "m0"], default="m2", help="--detect: 화면 경보와 소리를 낼 방법")
    p.add_argument("--no-sound", action="store_true", help="--detect: 경보 소리를 끈다")
    args = p.parse_args()
    if args.view_scale is None:
        args.view_scale = 0.75 if args.no_change_view else 0.5
    if args.repeats is None:
        # 계획의 시행 수(B·BL 24회, 나머지 12회, 빈 장면 0회)를 걷는 사람 수와 상관없이 채운다.
        # 한 사람당 한 번 = 속도 2 x 경로 2 = 4회
        target = 0 if args.condition in ("E", "EL") else 24 if args.condition in ("B", "BL") else 12
        args.repeats = math.ceil(target / (4 * len(args.walkers)))
    if args.seed is None:
        args.seed = random.SystemRandom().randrange(1, 10**6)
    args.fourcc = args.fourcc.upper() if args.fourcc else None
    if not str(Path(args.data_root)).isascii():
        sys.exit("--data-root는 영문 경로여야 합니다(영상 저장이 한글 경로를 못 엽니다).")
    if not args.source:
        args.camera = probe_camera.resolve_camera(
            args.camera, probe_camera.load_camera_settings(probe_camera.DEFAULT_CAMERA_SETTINGS))

    regions_file = roi_tools.regions_path(args.location)
    regions = roi_tools.Regions.load(regions_file) if regions_file.exists() else None
    session_dir = make_session_dir(args)
    trials = make_trials(args.walkers, args.repeats, args.seed)
    write_trials(session_dir / "trials.csv", trials, args.seed)
    print(f"세션 폴더: {session_dir}")
    print(f"순서표: {len(trials)}회 (걷는 사람 {len(args.walkers)} x 속도 2 x 경로 2 x 반복 {args.repeats}), seed {args.seed}")

    frames_q = queue.Queue(maxsize=int(args.fps * 30))
    source = Source(args, frames_q)
    source.start()
    source.ready.wait(20)
    if not source.info:
        sys.exit(f"영상을 받지 못했습니다: {source.end_reason}")
    if source.info.get("type") == "camera":
        probe_camera.print_applied(source.info.get("applied_manual_values"))
    rec = Recorder(args, session_dir, frames_q, source, None, trials)
    if args.detect:
        import live_detect
        rec.detector = live_detect.LiveDetector(session_dir, show=args.detect_show, sound=not args.no_sound)
        rec.detector.start()
        print(f"실시간 검출(고정 모델, 기준 {live_detect.TEST_TARGET}): "
              + ", ".join(f"{m.upper()} {k:g}" for m, k in rec.detector.k.items()) + f". 화면·소리는 {args.detect_show.upper()}")
    rec.start()
    write_session(session_dir, args, source, None, [])

    def latest_frame():
        return rec.snapshot()["frame"]

    # 영역 확인: 없거나 크기가 다르면 바로 지정 화면
    first = None
    t_wait = time.perf_counter() + 10
    while first is None and time.perf_counter() < t_wait:
        first = latest_frame()
        time.sleep(0.05)
    if first is None:
        source.stop()
        sys.exit("프레임이 들어오지 않습니다.")
    fh, fw = first.shape[:2]
    if regions is not None and regions.frame_size != (fw, fh):
        print(f"[주의] {regions_file.name}의 화면 크기 {regions.frame_size}가 지금 {fw}x{fh}와 달라 다시 지정합니다.")
        regions = None
    if regions is None:
        print(f"{regions_file.name}이 없어 영역 지정 화면을 엽니다.")
        regions = roi_tools.define_regions(latest_frame, (fw, fh), args.location)
        if regions is None:
            print("영역 지정을 취소해서 끝냅니다.")
            rec.send("q")
            source.stop()
            rec.join(5)
            return
        regions.save(regions_file)
    rec.send("regions", regions)
    for w in roi_tools.region_warnings(regions):
        print("  [주의] " + w)

    print("키: r 녹화 시작/종료, s 시행 시작, x 직전 시행 무효, p 정지 스윕, l 스탠드, d 교란, c 노이즈, e 영역, q 종료")
    print("    [ / ] 노출 한 단계 내림 / 올림(대기 중에만, 기록됨). 화면 왼쪽 위: 노출과 바닥의 가장 밝은 값(230 넘으면 빨강)")
    change = None
    if not args.no_change_view:
        change = live_change_view.ChangeMap()
        print("    변화 화면(오른쪽, 기본 흑백 = 어두워진 곳이 검게): b 기준선 초기화, + / - 증폭, m 흑백/색 전환 (화면에만 영향)")
    ktext = KoreanText()
    win = "recorder"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    ended_reason = None
    shown_t = None
    view_mode = 3  # 오른쪽 변화 화면: 3 = 흑백(기본), 0 = 색
    t_drawn = 0.0
    try:
        while True:
            snap = rec.snapshot()
            fresh = snap["frame_t"] != shown_t
            # 새 프레임이 왔을 때만 다시 그린다(프레임이 안 와도 0.2초마다는 그린다)
            if fresh or time.perf_counter() - t_drawn > 0.2:
                if fresh and change is not None and snap["frame"] is not None:
                    change.update(snap["frame"], snap["frame_t"])  # 화면이 늦으면 건너뛴다(간격은 받은 시각으로)
                shown_t = snap["frame_t"]
                det = rec.detector.snapshot() if rec.detector is not None else None
                cv2.imshow(win, render(snap, args, ktext, args.view_scale, change, view_mode, det))
                t_drawn = time.perf_counter()
            key = cv2.waitKey(5) & 0xFF
            if rec.done.is_set():
                ended_reason = source.end_reason if source.ended.is_set() else "quit"
                break
            if key == 255:
                continue
            ch = chr(key).lower() if key < 128 else ""
            if ch in ("r", "s", "x", "p", "l", "d", "c"):
                rec.send(ch)
            elif change is not None and ch == "b":
                change.reset()
            elif change is not None and ch in ("+", "="):
                change.gain = min(change.gain * 1.5, 100000)
            elif change is not None and ch == "-":
                change.gain = max(change.gain / 1.5, 50)
            elif change is not None and ch == "m":
                view_mode = 0 if view_mode == 3 else 3
            elif ch in ("[", "]"):
                rec.send("exposure", -1 if ch == "[" else 1)
            elif ch == "e":
                if snap["recording"]:
                    rec.send("e_blocked")
                else:
                    new = roi_tools.define_regions(latest_frame, (fw, fh), args.location)
                    if new is not None:
                        new.save(regions_file)
                        rec.send("regions", new)
            elif ch == "q" or key == 27:
                rec.send("q")
                rec.join(30)  # 영상 파일을 닫고 session.json을 쓸 때까지 기다린다
                ended_reason = "quit"
                break
        if source.ended.is_set() and source.end_reason not in (None, "stopped"):
            # 카메라가 끊김 / 동영상 끝: 저장이 끝날 때까지 기다렸다가 알린다
            rec.join(30)
            print(f"영상 입력이 끝났습니다({source.end_reason}). 지금까지의 데이터는 저장했습니다.")
    finally:
        source.stop()
        # 카메라를 다 닫을 때까지 기다린다. 닫는 도중에 프로그램이 끝나면 프로세스가 드라이버에 걸려
        # 종료되지 않고 남는다(2026-10-27, C920 + 이 노트북에서 확인)
        source.join(15)
        if rec.is_alive():
            rec.send("q")
            rec.join(30)
        cv2.destroyAllWindows()
        write_session(session_dir, args, source, rec.regions, rec.takes, ended=ended_reason or source.end_reason)
    for take in rec.takes:
        m = take.get("measured") or {}
        print(f"녹화 {take['take']}: {take.get('frames', 0)}프레임, 실측 {m.get('fps', 0):.2f}fps, "
              f"긴 간격 {m.get('long_gaps', 0)}회, 누락 추정 {m.get('dropped_est', 0)}회 -> "
              + ", ".join(v["file"] for v in take.get("videos", [])))
    print(f"저장: {session_dir}")


if __name__ == "__main__":
    main()
