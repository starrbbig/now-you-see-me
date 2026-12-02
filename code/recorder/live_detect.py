r"""실시간 그림자 감지 시연 (CLAUDE.md 6-6). 카메라와 녹화 재생에서 같은 코드로 돈다.

처리: roi_tools.Regions.cell_means(선형화) -> features.FeatureExtractor -> 점수 -> features.Alarm
  점수: M2(기본) = m2_model.joblib 랜덤포레스트 점수(로그 오즈), 기준은 모델에 적힌 "평상시 12/h"(2026-11-01 결정)
        M1 = m1_model.json 로지스틱 점수, M0 = 격자 평균 z(기준선보다 어두운 정도 ÷ 최근 노이즈), 기준 --k
  평가(eval_m0.py, m1.py)와 같은 특징·같은 경보 규칙(3프레임 연속, 3초 재경보 금지)이다.
화면: 왼쪽 = 영상 + ROI 칸(어두워질수록 진한 파랑) + 기준영역, 오른쪽 = 최근 10초 점수 그래프와 기준선.
      경보가 울리면 빨간 띠와 소리.

    python live_detect.py                                   카메라(camera_settings.json 값 복원, 자동 기능 켜지 않음), ROI = roi_hallA.json, M2
    python live_detect.py --session C:\shadow_data\20261029_1300_hallA_BL --take 2      녹화 재생(그 세션의 ROI, 실제 속도)
    python live_detect.py --session ... --take 2 --fast     재생을 최대 속도로(처리 시간 재기, 결과 확인)
    python live_detect.py ... --method m1                   M1로(기준은 m1_model.json의 --target)
    python live_detect.py ... --method m0 --k 20            M0로
    python live_detect.py ... --save C:\shadow_data\demo.mp4   화면을 영상으로 저장(발표용, 경로는 영어만)
키: q 끝   space 일시정지(재생만)   b 기준선 다시 쌓기
끝나면: 처리 시간 X(ms/프레임), 경보 목록, 경보 지연 Y(원신호가 처음 기준을 넘은 때 -> 경보, M0만),
        재생이면 라벨과 맞춰 시행마다 첫 노출 몇 초 전에 울렸는지.

시험 세션은 녹화기 안에서 돈다: python recorder.py ... --detect (LiveDetector, 아래).
  7세션으로 고정한 M0·M1·M2를 동시에 돌려 화면에 경보를 내고, 녹화 묶음마다 live_scores*.csv에 프레임별 점수·경보를 적는다.

켜 두고 지나가는 사람으로 시험(--record, 2026-11-02): 켜면 M0·M1·M2가 동시에 돌고(화면에 셋 다, 소리는 --method), r을 누르면
  영상·frames.csv·live_scores.csv를 <data-root>\live\<날짜_시각>_<장소>_live\에 저장하기 시작한다(시간당 약 30GB). 순서표·시행 키는 없다.
  녹화 중 r이나 q로 끄면(또는 --duration초가 지나면) free_eval.py가 사람이 숨은 복도에서 나온 순간을 영상에서 찾아 세 방법의 탐지·리드·오경보를 표와 CSV로 낸다.
  받기·저장·검출은 recorder.py --detect와 같은 코드(recorder.Source·Recorder, LiveDetector)다.
    python live_detect.py --record
    python live_detect.py --record --duration 300 --tag S                      5분 뒤 저절로 끝, 폴더 이름 끝에 _S
    python live_detect.py --record --exposure -7                               밝은 바닥(판)
    python live_detect.py --record --video C:\shadow_data\...\video_000.avi    카메라 대신 동영상(시험용, 실제 속도)

판(--version, 2026-12-02 추가, 기본 v2):
  v2 = 11/27 잠근 최종 판(CLAUDE.md 10번). 특징 final/v2/features_int.py(기준선 복원 + 갱신 중지), 화면 세 칸 =
       M0(v2 특징의 z_mean, 기준 18.5), M2H(v2 랜덤포레스트 final/v2/out/v2nb8/model_all.joblib, 경보 = 점수 > -0.7 또는 (붙잡기 중 z > 120)),
       RBF(v2 커널 로지스틱 out/v2nb8_rbf, 2.2·15). 소리는 --method(기본 m2 = M2H). 잠근 파일은 읽기만 한다.
       --record면 live_scores_v2*.csv에 적고, 끝나면 free_eval 표(v1) 아래에 v2 표를 더 낸다(같은 자동 첫 노출, unseen_p2s.py와 같은 세는 규칙).
  v1 = 11/1 고정본(M0·M1·M2, 18.5 / 4.2 / 1.9). 지난 녹화 재현용: --version v1
"""
import argparse
import csv
import functools
import json
import queue
import sys
import threading
import time
from collections import deque
from pathlib import Path

import os
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import roi_tools
from features import Alarm, FeatureExtractor

HERE = Path(__file__).resolve().parent
try:
    FONT = ImageFont.truetype(r"C:\Windows\Fonts\malgun.ttf", 18)
    BIG = ImageFont.truetype(r"C:\Windows\Fonts\malgunbd.ttf", 34)
except OSError:
    FONT = BIG = ImageFont.load_default()
VW, VH = 960, 540           # 영상 칸
PW = 400                    # 오른쪽 칸 폭
HISTORY = 10.0              # 그래프 시간(초)
BANNER = 2.0                # 경보 띠를 보여 주는 시간(초)
WARM = 15.0                 # --start 앞에서 기준선을 쌓는 시간(초, 기준선 5초 + 여유)
BASE_WAIT = 5.0             # 재생 결과에 넣는 시행: 처리를 시작하고 이만큼 뒤에 출발한 것부터(기준선이 쌓인 뒤)

# 판(--version). v2 파일(features_int.py, model_all.joblib)은 11/27 잠금 대상이라 읽기만 한다.
V2DIR = HERE.parent / "final" / "v2"
VERSION_METHODS = {"v1": ("m0", "m1", "m2"), "v2": ("m0", "m2", "rbf")}
LABELS = {"m0": "M0", "m1": "M1", "m2": "M2", "rbf": "RBF"}
V2_MODELS = {"m2": "v2nb8", "rbf": "v2nb8_rbf"}   # final/v2/out/<이름>/model_all.joblib


@functools.lru_cache(maxsize=1)
def load_v2():
    """v2 특징 추출기 클래스와 모델 두 개. {"FX": 클래스, "m2"/"rbf": {"score": 함수, "pair": (k2, kh)}, "k0": M0 기준}."""
    import joblib
    if str(V2DIR) not in sys.path:
        sys.path.insert(0, str(V2DIR))
    import features_int as FI
    from live_int import score as rf_score
    out = {"FX": FI.FeatureExtractorInt}
    for m, tag in V2_MODELS.items():
        mdl = joblib.load(V2DIR / "out" / tag / "model_all.joblib")
        est = mdl["rf"]
        if "n_jobs" in est.get_params():
            est.set_params(n_jobs=1)
        if m == "rbf":   # unseen_p2s.py와 같은 점수(결정 함수, 입력에 NaN이 있으면 NaN)
            fn = (lambda e: (lambda X: np.where(np.isnan(X).any(1), np.nan, e.decision_function(np.nan_to_num(X)))))(est)
        else:
            fn = (lambda e: (lambda X: rf_score(e, X)))(est)
        out[m] = {"score": fn, "pair": tuple(float(v) for v in mdl["pair_m2h"])}
        out["k0"] = float(mdl["K0"])
    return out


def v2_comb(s, z, hold, k2, kh):
    """경보 규칙 M2H(final/v2/live_int.comb와 같음): 점수 > k2 또는 (붙잡기 중이고 z_mean > kh) -> 1, 아니면 0, 점수 NaN이면 NaN."""
    s = np.asarray(s, float)
    a = np.nan_to_num(s, nan=-np.inf) > k2
    b = (np.nan_to_num(np.asarray(hold, float)) == 1) & (np.nan_to_num(np.asarray(z, float), nan=-np.inf) > kh)
    out = np.where(a | b, 1.0, 0.0)
    out[np.isnan(s)] = np.nan
    return out


def make_fx(version, regions):
    if version == "v2":
        return load_v2()["FX"](regions.cell_pixels, hold=True, revert=True, cols=regions.cols)
    return FeatureExtractor(regions.cell_pixels, cols=regions.cols)


def beep():
    try:
        import winsound
        threading.Thread(target=winsound.Beep, args=(1800, 1000), daemon=True).start()
    except (ImportError, RuntimeError):
        pass


class Scorer:
    def __init__(self, method, k, model_path, target, version="v1"):
        self.method, self.version = method, version
        if version == "v2":
            if method not in VERSION_METHODS["v2"]:
                raise SystemExit(f"v2에는 {method.upper()}가 없습니다(m0, m2, rbf 중에서). v1 방법은 --version v1.")
            v2 = load_v2()
            if method == "m0":
                self.k = v2["k0"] if k is None else k
                self.name = f"v2 M0 격자 평균 z (k {self.k:g})"
            else:
                self.v2 = v2[method]
                self.k = 0.5                                  # M2H 결과는 0/1
                k2, kh = self.v2["pair"]
                self.name = f"v2 {'M2H 랜덤포레스트' if method == 'm2' else 'RBF 커널 로지스틱'} (기준 {k2:g}·{kh:g}, 잠금)"
            return
        if method in ("m1", "m2"):
            if method == "m1":
                from m1 import M1Model
                self.model = M1Model.load(model_path or HERE / "m1_model.json")
            else:
                from m2 import M2Model
                self.model = M2Model.load(model_path or HERE / "m2_model.joblib")
            th = self.model.d.get("thresholds", {})
            self.k = k if k is not None else th.get(target)
            if self.k is None:
                raise SystemExit(f"모델에 '{target}' 기준이 없습니다. --k로 정하세요(있는 것: {list(th)}).")
            self.name = (f"{'M1 로지스틱' if method == 'm1' else 'M2 랜덤포레스트'} "
                         f"(기준 {self.k:g}, {target if k is None else '직접 정함'})")
        else:
            self.k = 20.0 if k is None else k
            self.name = f"M0 격자 평균 z (k {self.k:g})"

    def __call__(self, f):
        if self.version == "v2" and self.method != "m0":
            import m1
            s = self.v2["score"](m1.inputs(f)[None, :])
            return float(v2_comb(s, [f["z_mean"]], [f["hold"]], *self.v2["pair"])[0])
        return float(self.model.score(f)) if self.method in ("m1", "m2") else f["z_mean"]

    @property
    def binary(self):
        """v2 M2H·RBF는 점수가 0/1(경보 규칙 결과)이라 그래프 눈금을 따로 잡는다."""
        return self.version == "v2" and self.method != "m0"


class FrameSource:
    """카메라나 녹화(세션 폴더의 영상 조각을 순서대로). next() -> (받은 시각, 프레임) 또는 None."""

    def __init__(self, a):
        self.replay = a.session is not None
        if self.replay:
            from label_tool import read_frame_index
            self.session = Path(a.session)
            meta = json.loads((self.session / "session.json").read_text(encoding="utf-8"))
            tk = next((t for t in meta["takes"] if t["take"] == a.take), None)
            if tk is None:
                raise SystemExit(f"녹화 {a.take}가 없습니다(있는 것: {[t['take'] for t in meta['takes']]}).")
            self.regions = roi_tools.Regions.from_dict(meta["regions"])
            self.files, _, self.t = read_frame_index(self.session / tk["frames_csv"])
            self.take, self.i, self.cap, self.file = tk, 0, None, None
            self.fast, self.skip = a.fast, a.start - WARM
            self.wall0 = None
        else:
            import probe_camera as pc
            saved = pc.load_camera_settings(str(pc.DEFAULT_CAMERA_SETTINGS))
            if saved is None:
                raise SystemExit("camera_settings.json이 없습니다. probe_camera.py settings로 먼저 저장하세요.")
            idx = pc.resolve_camera(a.camera, saved)
            self.cap, applied = pc.open_configured(idx, 1280, 720, 30, "MJPG", saved)
            if self.cap is None:
                raise SystemExit("카메라를 열지 못했습니다.")
            pc.print_applied(applied)
            self.regions = roi_tools.Regions.load(HERE / a.roi)

    def next(self):
        if not self.replay:
            ok, frame = self.cap.read()
            return (time.perf_counter(), frame) if ok else None
        if self.i >= len(self.t):
            return None
        if self.files[self.i] != self.file:
            if self.cap is not None:
                self.cap.release()
            self.file = self.files[self.i]
            self.cap = cv2.VideoCapture(str(self.session / self.file))
        t = self.t[self.i]
        self.i += 1
        if t - self.t[0] < self.skip:           # --start 앞: 풀지 않고 건너뛴다
            return (t, None) if self.cap.grab() else None
        ok, frame = self.cap.read()
        if not ok:
            return None
        if not self.fast:                       # 녹화 때와 같은 속도로
            if self.wall0 is None:
                self.wall0 = time.perf_counter() - t
            wait = self.wall0 + t - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
        return t, frame

    def close(self):
        if self.cap is not None:
            self.cap.release()


def shade_cells(img, regions, z_cells):
    """어두워진 칸을 파랗게(z 20에서 가장 진함)."""
    if z_cells is None:
        return img
    over = img.copy()
    for poly, z in zip(regions.cell_polygons, z_cells):
        a = float(np.clip(np.nan_to_num(z) / 20, 0, 1))
        if a > 0.05:
            cv2.fillPoly(over, [np.round(poly).astype(np.int32)], (int(255 * a), int(80 * (1 - a)), 0))
    return cv2.addWeighted(over, 0.45, img, 0.55, 0)


def draw_view(frame, regions, fx, hist, scorer, info, alarm_age):
    img = shade_cells(frame.copy(), regions, fx.z_cells)
    regions.draw(img, numbers=False)
    left = cv2.resize(img, (VW, VH), interpolation=cv2.INTER_AREA)

    panel = np.full((VH, PW, 3), 28, np.uint8)
    gx0, gy0, gw, gh = 20, 150, PW - 40, 300
    cv2.rectangle(panel, (gx0, gy0), (gx0 + gw, gy0 + gh), (70, 70, 70), 1)
    if hist:
        ts = np.array([h[0] for h in hist])
        ss = np.array([h[1] for h in hist], float)
        if scorer.binary:
            lo, hi = -0.5, 1.5
        elif scorer.method in ("m1", "m2"):
            lo, hi = -2.0, max(scorer.k * 2.0, np.nanmax(np.r_[ss, scorer.k]) * 1.1)
        else:
            lo, hi = -2.0, max(scorer.k * 2.0, min(np.nanmax(np.r_[ss, scorer.k]) * 1.1, 200))
        x = gx0 + (ts - (ts[-1] - HISTORY)) / HISTORY * gw
        y = gy0 + gh - (np.clip(np.nan_to_num(ss, nan=lo), lo, hi) - lo) / (hi - lo) * gh
        pts = np.stack([x, y], 1).astype(np.int32)
        cv2.polylines(panel, [pts], False, (255, 200, 80), 2, cv2.LINE_AA)
        yk = int(gy0 + gh - (scorer.k - lo) / (hi - lo) * gh)
        cv2.line(panel, (gx0, yk), (gx0 + gw, yk), (60, 60, 230), 1, cv2.LINE_AA)
    view = np.hstack([left, panel])
    if alarm_age is not None and alarm_age < BANNER:
        cv2.rectangle(view, (0, 0), (VW + PW - 1, VH - 1), (0, 0, 255), 12)
        cv2.rectangle(view, (0, VH - 70), (VW, VH), (0, 0, 200), -1)

    pil = Image.fromarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    d.text((VW + 20, 15), scorer.name, font=FONT, fill=(235, 235, 235))
    for i, line in enumerate(info):
        d.text((VW + 20, 45 + i * 24), line, font=FONT, fill=(200, 200, 200))
    d.text((VW + 20, gy0 + gh + 10), f"최근 {HISTORY:g}초 점수, 빨간 선 = 기준", font=FONT, fill=(160, 160, 160))
    if alarm_age is not None and alarm_age < BANNER:
        d.text((20, VH - 60), "경보: 모퉁이 뒤에서 사람이 다가옵니다", font=BIG, fill=(255, 255, 255))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def report_replay(src, alarms, label_names, t_from, t_to):
    """재생이면 라벨과 맞춰 시행마다 결과를 보여 준다(평가 코드와 같은 3초 규칙). 재생한 시간 안의 시행만."""
    from eval_m0 import labels_for
    from analyze_b import check_pilot_rows
    try:
        rows = check_pilot_rows(labels_for(src.session, label_names))
    except SystemExit:
        return
    trials = [r for r in rows if r["take"] == str(src.take["take"]) and r["invalid"] != "1" and r["status"] == "ok"
              and t_from <= float(r["start_t"]) and float(r["first_exposure_t"]) <= t_to]
    if not trials:
        return
    ta = np.array([a[0] for a in alarms])
    hit = 0
    print("시행마다(첫 노출 전 3초 안 = 탐지):")
    for r in trials:
        s_t, fe = float(r["start_t"]), float(r["first_exposure_t"])
        a = ta[(ta >= s_t) & (ta < fe)] if len(ta) else []
        win = len(ta) and np.any((ta >= fe - 3) & (ta < fe))
        hit += bool(win)
        print(f"  시행 {r['trial_no']:>2} ({r['walker']}, {r['speed']}, {r['path']}): "
              + (f"첫 노출 {fe - a[0]:.2f}초 전 경보" if len(a) else "접근 중 경보 없음") + ("" if win else "  <- 놓침"))
    print(f"탐지 {hit}/{len(trials)}")


# ---------------------------------------------------------------------------
# 녹화기 안의 실시간 검출 (recorder.py --detect, 2026-11-02)
# ---------------------------------------------------------------------------
# 7세션으로 고정한 모델과 기준(평상시 12/h)을 그대로 쓴다. 여기서는 아무것도 학습하거나 고르지 않는다.
# 녹화기가 frames.csv에 적는 값(시각·선형 밝기, 소수 6자리)으로 계산해서, 녹화 뒤 frames.csv로 다시 계산한 점수·경보와 같게 한다.
TEST_TARGET = "평상시 12/h"
M0_K = 18.5             # M0 k: 7세션에서 평상시 12/h 목표로 고른 값(m2.py --test, C:\shadow_data\m2_results\empty_test.csv)
METHODS = VERSION_METHODS["v1"]   # free_eval·recorder가 쓰는 v1 이름(그대로 둠). LiveDetector는 판마다 self.methods를 쓴다
BATCH = 15              # M2는 프레임을 모아 한 번에 점수를 낸다(나무 200그루를 도는 시간이 1줄이든 15줄이든 비슷하다)
GATHER = 0.1            # 첫 프레임 뒤 이만큼 더 모은다(초). 1장씩 부르면 M2가 초당 30번 돌며 받는 스레드를 밀어낸다.
                        # 기록하는 경보 시각은 프레임 시각이라 평가와 상관없고, 화면·소리만 최대 이만큼 늦다
SCORE_COLORS = {"m0": (170, 170, 170), "m1": (120, 220, 120), "m2": (0, 220, 255), "rbf": (120, 220, 120)}   # BGR: 회색, 초록, 노랑


def as_logged(x):
    """frames.csv에 적히는 값(소수 6자리)과 똑같이 맞춘다."""
    a = np.asarray(x, float)
    return np.array([float(f"{v:.6f}") for v in a.ravel()]).reshape(a.shape)


class LiveDetector(threading.Thread):
    """녹화기 처리 스레드가 넘긴 프레임 값으로 M0·M1·M2 점수와 경보를 낸다(같은 특징, 같은 경보 규칙).
    녹화 묶음(r)마다 특징·경보를 처음부터 다시 쌓고(평가와 같게) live_scores*.csv에 프레임마다 적는다.
    녹화기는 큐에 넣기만 하고 기다리지 않는다."""

    def __init__(self, session_dir, show="m2", sound=True, version="v1"):
        super().__init__(daemon=True, name="detector")
        import m1
        self.inputs = m1.inputs
        self.version, self.methods = version, VERSION_METHODS[version]
        if show not in self.methods:
            raise SystemExit(f"{version}에는 {show.upper()}가 없습니다({', '.join(m.upper() for m in self.methods)} 중에서).")
        self.dir, self.show, self.sound = Path(session_dir), show, sound
        if version == "v2":
            self.v2 = load_v2()
            self.k = {"m0": self.v2["k0"], "m2": 0.5, "rbf": 0.5}          # M2H·RBF는 경보 규칙 결과(0/1)에 0.5
            self.k_text = {"m0": f"{self.v2['k0']:g}"} | {m: "{:g}·{:g}".format(*self.v2[m]["pair"]) for m in ("m2", "rbf")}
        else:
            from m2 import M2Model
            self.m1, self.m2 = m1.M1Model.load(), M2Model.load()
            self.k = {"m0": M0_K, "m1": float(self.m1.d["thresholds"][TEST_TARGET]),
                      "m2": float(self.m2.d["thresholds"][TEST_TARGET])}
            self.k_text = {m: f"{v:g}" for m, v in self.k.items()}
        self.q = queue.Queue(maxsize=30 * 60)          # 1분어치. 넘치면 버리고 센다(정상이면 일어나지 않음)
        self.lock = threading.Lock()
        self.fx = self.alarms = self.regions = None
        self.file = self.out = None
        self.rows = 0
        self.hist = deque(maxlen=30 * (int(HISTORY) + 2))   # (받은 시각, 점수 ÷ 기준 x 3), 화면용(v2 M2H·RBF는 점수 - k2 + 1)
        self.last = dict.fromkeys(self.methods, -np.inf)    # 마지막 경보(받은 시각)
        self.count = dict.fromkeys(self.methods, 0)         # 이번 녹화 묶음의 경보 수
        self.lags = deque(maxlen=300)
        self.lost = 0
        self.z_cells = None                                 # 칸별 z(--record 화면에서 어두워진 칸 칠하기)

    # -- 녹화기 스레드에서 부르는 것 -------------------------------------------

    def push(self, t, lref, lcells, regions, frame_no):
        """frame_no = 녹화 중이면 frames.csv의 프레임 번호, 대기 중이면 None(화면에만 쓰고 적지 않음)."""
        try:
            self.q.put_nowait(("frame", t, lref, lcells, regions, frame_no))
        except queue.Full:
            self.lost += 1

    def start_take(self, suffix):
        """녹화 묶음 시작. 반환값은 session.json의 그 묶음에 남긴다."""
        if self.version == "v2":
            name = f"live_scores_v2{suffix}.csv"
            self.q.put(("start", name))
            return {"version": "v2", "file": name, "methods": list(self.methods), "thresholds": self.k_text, "shown": self.show,
                    "models": {m: f"final/v2/out/{t}/model_all.joblib" for m, t in V2_MODELS.items()},
                    "features": "final/v2/features_int.py hold=True revert=True"}
        name = f"live_scores{suffix}.csv"
        self.q.put(("start", name))
        return {"file": name, "target": TEST_TARGET, "thresholds": self.k, "shown": self.show,
                "models": {"m1": self.m1.d.get("made"), "m2": self.m2.d.get("made")}}

    def stop_take(self):
        self.q.put(("stop",))

    def close(self, timeout=30):
        self.q.put(None)
        self.join(timeout)

    def snapshot(self):
        with self.lock:
            return {"hist": list(self.hist), "last": dict(self.last), "count": dict(self.count), "k": self.k,
                    "k_text": self.k_text, "methods": self.methods, "version": self.version,
                    "show": self.show, "lag_ms": float(np.median(self.lags)) if self.lags else np.nan,
                    "lost": self.lost, "recording": self.out is not None, "z_cells": self.z_cells}

    # -- 스레드 본체 ---------------------------------------------------------

    def run(self):
        while True:
            items = [self.q.get()]
            until = time.perf_counter() + GATHER
            while len(items) < BATCH and items[-1] is not None:
                try:
                    items.append(self.q.get(timeout=max(0.0, until - time.perf_counter())))
                except queue.Empty:
                    break
            batch = []
            for it in items:
                if it is not None and it[0] == "frame":
                    batch.append(it)
                    continue
                self._score(batch)
                batch = []
                if it is None:
                    self._close_file()
                    return
                self._close_file()
                self.fx = None                          # 묶음 시작·끝: 특징과 경보를 처음부터(평가가 묶음마다 새로 하듯)
                if it[0] == "start":
                    self.file = open(self.dir / it[1], "w", newline="", encoding="utf-8")
                    self.out = csv.writer(self.file)
                    extra = ["m2_score", "rbf_score", "hold"] if self.version == "v2" else []
                    self.out.writerow(["frame", "t_perf"] + list(self.methods) + extra + [f"alarm_{m}" for m in self.methods] + ["lag_ms"])
                    with self.lock:
                        self.count = dict.fromkeys(self.methods, 0)
            self._score(batch)

    def _close_file(self):
        if self.file is not None:
            self.file.close()
        self.file = self.out = None

    def _score(self, batch):
        if not batch:
            return
        rows = []
        for _, t, lref, lcells, regions, frame_no in batch:
            if self.fx is None or regions is not self.regions:
                self.regions = regions
                self.fx = make_fx(self.version, regions)
                self.alarms = {m: Alarm(self.k[m]) for m in self.methods}
            tl = float(f"{t:.6f}")
            f = self.fx.update(tl, as_logged(lref), as_logged(lcells))
            s1 = float(self.m1.score(f)) if self.version == "v1" else np.nan
            rows.append((t, tl, frame_no, float(f["z_mean"]), s1, self.inputs(f), float(f.get("hold", np.nan))))
        X = np.stack([r[5] for r in rows])
        if self.version == "v2":
            z = np.array([r[3] for r in rows])
            hold = np.array([r[6] for r in rows])
            raw = {m: self.v2[m]["score"](X) for m in ("m2", "rbf")}
            comb = {m: v2_comb(raw[m], z, hold, *self.v2[m]["pair"]) for m in ("m2", "rbf")}
        else:
            s2 = self.m2.score_x(X)
        now = time.perf_counter()
        for i, (t, tl, frame_no, s0, s1, _, hd) in enumerate(rows):
            if self.version == "v2":
                sc = {"m0": s0, "m2": float(comb["m2"][i]), "rbf": float(comb["rbf"][i])}
                # 그래프: M0는 z ÷ k, M2H·RBF는 (모델 점수 - k2) + 1 (빨간 선 1 = 점수 기준. 붙잡기 경보는 경보등으로만)
                disp = (s0 / self.k["m0"],) + tuple(raw[m][i] - self.v2[m]["pair"][0] + 1.0 for m in ("m2", "rbf"))
                extra = ["" if np.isnan(raw[m][i]) else f"{raw[m][i]:.6f}" for m in ("m2", "rbf")] + ["" if np.isnan(hd) else f"{hd:g}"]
            else:
                sc = {"m0": s0, "m1": s1, "m2": float(s2[i])}
                disp = tuple(sc[m] / self.k[m] for m in self.methods)
                extra = []
            fired = {m: self.alarms[m].update(tl, sc[m]) for m in self.methods}
            lag = 1000 * (now - t)
            if self.out is not None and frame_no is not None:
                self.out.writerow([frame_no, f"{tl:.6f}"] + ["" if np.isnan(sc[m]) else f"{sc[m]:.6f}" for m in self.methods]
                                  + extra + [int(fired[m]) for m in self.methods] + [f"{lag:.1f}"])
                self.rows += 1
                if self.rows % 30 == 0:
                    self.file.flush()
            with self.lock:
                self.hist.append((t,) + disp)
                self.lags.append(lag)
                for m in self.methods:
                    if fired[m]:
                        self.last[m] = t
                        if self.out is not None:
                            self.count[m] += 1
            if fired[self.show] and self.sound:
                beep()
        with self.lock:
            self.z_cells = None if self.fx.z_cells is None else np.array(self.fx.z_cells)


def draw_live_scores(snap, width, height=120):
    """녹화기 화면 아래 띠: 최근 HISTORY초 세 방법의 점수 ÷ 기준(빨간 선 1 = 경보 기준). 화면에 내는 방법은 굵게."""
    g = np.full((height, width, 3), 16, np.uint8)
    methods = snap.get("methods", METHODS)
    head = (f"{snap.get('version', 'v1')} score/threshold (red line = alarm)  "
            + ("M0 gray M2H yellow RBF green" if snap.get("version") == "v2" else "M0 gray M1 green M2 yellow")
            + " | alarms " + " ".join(f"{LABELS[m]} {snap['count'][m]}" for m in methods) + f" | lag {snap['lag_ms']:.0f} ms"
            + (f" | LOST {snap['lost']}" if snap["lost"] else ""))
    cv2.putText(g, head, (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
    top, bot, lo, hi = 26, height - 6, -2.0, 2.0      # M1·M2는 평소 음수(로그 오즈)라 아래를 넉넉히

    def y(v):
        return bot - (np.clip(v, lo, hi) - lo) / (hi - lo) * (bot - top)

    cv2.line(g, (0, int(y(1.0))), (width, int(y(1.0))), (60, 60, 230), 1)
    hist = snap["hist"]
    if len(hist) > 2:
        t = np.array([h[0] for h in hist])
        x = (t - (t[-1] - HISTORY)) / HISTORY * (width - 1)
        for i, m in enumerate(methods, 1):
            v = np.array([h[i] for h in hist], float)
            ok = (x >= 0) & ~np.isnan(v)
            if ok.sum() > 1:
                cv2.polylines(g, [np.stack([x[ok], y(v[ok])], 1).round().astype(np.int32)], False, SCORE_COLORS[m],
                              2 if m == snap["show"] else 1, cv2.LINE_AA)
    return g


# ---------------------------------------------------------------------------
# 켜 두고 지나가는 사람으로 시험 (--record, 2026-11-02, 맨 위 설명)
# ---------------------------------------------------------------------------
LIVE_DIR = "live"           # --record 세션은 <data-root>\live\ 아래(촬영 세션·파일럿과 섞이지 않게)


def draw_multi(snap, det, regions, info):
    """--record 화면. 왼쪽 = 영상(어두워진 칸 파랑), 오른쪽 = M0·M1·M2 경보등과 경보 수, 최근 HISTORY초 점수 ÷ 기준.
    한 방법이라도 BANNER초 안에 울렸으면 빨간 테두리와 아래 띠(울린 방법 이름)."""
    img = shade_cells(snap["frame"].copy(), regions, det["z_cells"])
    regions.draw(img, numbers=False)
    left = cv2.resize(img, (VW, VH), interpolation=cv2.INTER_AREA)
    panel = np.full((VH, PW, 3), 28, np.uint8)
    now = snap["frame_t"]
    methods = det["methods"]
    lit = [m for m in methods if now - det["last"][m] < BANNER]
    lamp_x = [20 + i * 125 for i in range(len(methods))]
    for x0, m in zip(lamp_x, methods):
        cv2.rectangle(panel, (x0, 48), (x0 + 110, 100), (0, 0, 220) if m in lit else (55, 55, 55), -1)
        cv2.rectangle(panel, (x0, 48), (x0 + 110, 100), SCORE_COLORS[m], 2)
    gx0, gy0, gw, gh, lo, hi = 20, 175, PW - 40, 210, -2.0, 3.0   # M1·M2는 평소 음수(로그 오즈)라 아래를 넉넉히
    cv2.rectangle(panel, (gx0, gy0), (gx0 + gw, gy0 + gh), (70, 70, 70), 1)

    def gy(v):
        return gy0 + gh - (np.clip(v, lo, hi) - lo) / (hi - lo) * gh

    cv2.line(panel, (gx0, int(gy(1.0))), (gx0 + gw, int(gy(1.0))), (60, 60, 230), 1, cv2.LINE_AA)
    hist = det["hist"]
    if len(hist) > 2:
        x = gx0 + (np.array([h[0] for h in hist]) - (now - HISTORY)) / HISTORY * gw
        for i, m in enumerate(methods, 1):
            v = np.array([h[i] for h in hist], float)
            ok = (x >= gx0) & (x <= gx0 + gw) & ~np.isnan(v)
            if ok.sum() > 1:
                cv2.polylines(panel, [np.stack([x[ok], gy(v[ok])], 1).round().astype(np.int32)], False, SCORE_COLORS[m],
                              2 if m == det["show"] else 1, cv2.LINE_AA)
    view = np.hstack([left, panel])
    if lit:
        cv2.rectangle(view, (0, 0), (VW + PW - 1, VH - 1), (0, 0, 255), 12)
        cv2.rectangle(view, (0, VH - 70), (VW, VH), (0, 0, 200), -1)

    pil = Image.fromarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    d.text((VW + 20, 12), f"실시간 감지 + 녹화 ({det['version']}, 세 방법 동시)", font=FONT, fill=(235, 235, 235))
    for x0, m in zip(lamp_x, methods):
        lab = LABELS[m] + ("H" if det["version"] == "v2" and m == "m2" else "")
        d.text((VW + x0 + (18 if len(lab) > 2 else 28), 54), lab, font=BIG, fill=(255, 255, 255))
        d.text((VW + x0 + 2, 106), f"경보 {det['count'][m]}번", font=FONT, fill=(220, 220, 220))
        d.text((VW + x0 + 2, 130), f"기준 {det['k_text'][m]}", font=FONT, fill=(150, 150, 150))
    d.text((VW + gx0, gy0 + gh + 6), f"최근 {HISTORY:g}초 점수 ÷ 기준 (빨간 선 = 경보)", font=FONT, fill=(160, 160, 160))
    d.text((VW + gx0, gy0 + gh + 28), "회색 M0 · 노랑 M2H · 초록 RBF" if det["version"] == "v2" else "회색 M0 · 초록 M1 · 노랑 M2",
           font=FONT, fill=(160, 160, 160))
    for i, line in enumerate(info):
        d.text((VW + gx0, gy0 + gh + 58 + i * 22), line, font=FONT, fill=(200, 200, 200))
    if lit:
        d.text((20, VH - 60), f"경보 {' · '.join(LABELS[m] for m in lit)}: 사람이 다가옵니다", font=BIG, fill=(255, 255, 255))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def run_record(a):
    """--record 본체(맨 위 설명). 녹화기의 받기(Source)·처리·저장(Recorder)·검출(LiveDetector) 스레드를 그대로 쓰고,
    r을 누르면 녹화 묶음 하나를 열어 r·q·--duration까지 찍는다. 끝나면 free_eval.analyze로 세 방법을 비교한다."""
    import datetime
    import free_eval
    import probe_camera as pc
    import recorder as R
    if not str(Path(a.data_root)).isascii() or not (a.tag or "").isascii():
        sys.exit("--data-root와 --tag는 영문이어야 합니다(영상 저장·읽기가 한글 경로를 못 엽니다).")
    regions = roi_tools.Regions.load(HERE / a.roi)
    location = regions.location or Path(a.roi).stem.removeprefix("roi_")
    args = argparse.Namespace(camera=a.camera, source=a.video, location=location, condition="live", walkers=[],
                              repeats=0, seed=None, fourcc="MJPG", width=1280, height=720, fps=30, exposure=a.exposure,
                              data_root=a.data_root, pilot=False, detect=True, detect_show=a.method, no_sound=a.no_sound,
                              tag=a.tag, duration=a.duration)
    if not args.source:
        args.camera = pc.resolve_camera(args.camera, pc.load_camera_settings(pc.DEFAULT_CAMERA_SETTINGS))
    session = Path(a.data_root) / LIVE_DIR / (f"{datetime.datetime.now():%Y%m%d_%H%M%S}_{location}_live"
                                              + (f"_{a.tag}" if a.tag else ""))
    session.mkdir(parents=True)

    frames_q = queue.Queue(maxsize=args.fps * 30)
    source = R.Source(args, frames_q)
    source.start()
    source.ready.wait(20)
    if not source.info:
        sys.exit(f"영상을 받지 못했습니다: {source.end_reason}")
    if source.info.get("type") == "camera":
        pc.print_applied(source.info.get("applied_manual_values"))
    rec = R.Recorder(args, session, frames_q, source, None, [])
    det = rec.detector = LiveDetector(session, show=a.method, sound=not a.no_sound, version=a.version)
    det.start()
    rec.start()
    R.write_session(session, args, source, None, [])
    first, until = None, time.perf_counter() + 10
    while first is None and time.perf_counter() < until:
        first = rec.snapshot()["frame"]
        time.sleep(0.05)
    problem = ("프레임이 들어오지 않습니다." if first is None else
               f"{a.roi}의 화면 크기 {regions.frame_size}가 영상 {first.shape[1]}x{first.shape[0]}와 다릅니다."
               if regions.frame_size != (first.shape[1], first.shape[0]) else None)
    if problem:
        rec.send("q")
        source.stop()
        source.join(15)
        rec.join(10)
        sys.exit(problem)
    rec.send("regions", regions)
    print(f"저장: {session}")
    print(f"{a.version} " + "·".join(LABELS[m] for m in det.methods) + f" 동시(잠근 기준): "
          + ", ".join(f"{LABELS[m]} {det.k_text[m]}" for m in det.methods)
          + f". 소리는 {LABELS[a.method]}" + (" (끔)" if a.no_sound else "") + ".")
    print("창을 한 번 클릭하고 r = 녹화 시작, 녹화 중 r 또는 q = 끝내고 분석"
          + (f" ({a.duration:g}초가 지나면 저절로 끝)" if a.duration else "") + ". 녹화 전에는 화면만 보고 저장하지 않습니다.")
    win = "live_detect"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, VW + PW, VH)
    shown_t, rec_s = None, 0.0
    try:
        while not rec.done.is_set():
            snap = rec.snapshot()
            if snap["frame"] is not None and snap["frame_t"] != shown_t:
                shown_t = snap["frame_t"]
                ds = det.snapshot()
                rec_s = shown_t - snap["rec_start"] if snap["recording"] and snap["rec_start"] else 0.0
                raw = snap["raw_max"]                   # 격자·기준영역 원본 평균 중 가장 밝은 값(230 넘으면 그림자가 안 보임)
                info = [(f"녹화 {int(rec_s // 60):02d}:{int(rec_s % 60):02d}"
                         + (f" / {int(a.duration // 60):02d}:{int(a.duration % 60):02d}" if a.duration else "")
                         if snap["recording"] else "대기 중(저장 안 함)")
                        + (f" · 바닥 최대 {raw:.0f}" + (" (230 넘음!)" if raw >= 230 else "") if raw is not None else ""),
                        f"{snap['fps']:.1f} fps · 누락 {snap['dropped']} · 점수 지연 {ds['lag_ms']:.0f} ms"
                        + (f" · 버림 {ds['lost']}" if ds["lost"] else ""),
                        f"소리 {a.method.upper()}" + (" (끔)" if a.no_sound else "")
                        + (" · r/q = 끝내고 분석" if snap["recording"] else " · r = 녹화 시작, q = 끝")]
                cv2.imshow(win, draw_multi(snap, ds, regions, info))
            k = cv2.waitKey(5) & 0xFF
            if k in (ord("q"), 27) or (shown_t is not None and cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1):
                break
            if k == ord("r"):
                if not snap["recording"]:
                    rec.send("r")                   # 녹화 묶음 하나를 연다. 다시 r이면 끝내고 분석
                    print("녹화 시작")
                elif rec_s > 1.0:                   # 막 시작한 직후 두 번 눌린 r은 무시
                    break
            if a.duration and rec_s >= a.duration:
                print(f"{a.duration:g}초가 지나 녹화를 끝냅니다.")
                break
    finally:
        rec.send("q")
        rec.join(30)                            # 영상 파일을 닫고 session.json을 쓸 때까지 기다린다
        source.stop()
        source.join(15)                         # 카메라를 다 닫을 때까지(recorder.py와 같은 이유)
        cv2.destroyAllWindows()
    if source.end_reason not in (None, "stopped"):
        print(f"영상 입력이 끝났습니다({source.end_reason}). 지금까지의 데이터는 저장했습니다.")
    takes = json.loads((session / "session.json").read_text(encoding="utf-8"))["takes"]
    if not takes or not takes[0].get("frames"):
        print("녹화된 프레임이 없어 분석하지 않습니다.")
        return
    m = takes[0].get("measured", {})
    print(f"녹화 {takes[0]['frames']}프레임({takes[0]['frames'] / 30 / 60:.1f}분), {m.get('fps', 0):.2f} fps, "
          f"누락 추정 {m.get('dropped_est', '?')}, 녹화 중 경보 " + ", ".join(f"{x.upper()} {n}번" for x, n in det.count.items()))
    print("분석 중: 영상을 한 번 풀어 사람이 나온 순간을 찾습니다(녹화 길이의 약 1/4 걸림).")
    free_eval.analyze(session)
    if a.version == "v2":
        summarize_v2(session)


def summarize_v2(session):
    """--record --version v2 녹화가 끝난 뒤: free_eval이 찾은 자동 첫 노출(free_arrivals.csv, 사진 확인 전)과
    녹화 중 v2 경보(live_scores_v2*.csv)로 탐지·리드·오경보를 센다. 세는 규칙은 final/v2/unseen_p2s.py와 같다:
    녹화 처음·끝 30초 제외, 첫 노출 전 3초 안 경보 = 탐지(6초 안도), 첫 노출 6초 전 ~ 10초 뒤 밖의 경보 = 오경보.
    계획에 없던 사람 구간은 여기서 빼지 않는다(정식 평가 때 영상을 보고 뺀다)."""
    session = Path(session)
    meta = json.loads((session / "session.json").read_text(encoding="utf-8"))
    for tk in meta["takes"]:
        live = tk.get("live_v2")
        if not live or not (session / live["file"]).exists():
            continue
        rows = list(csv.DictReader(open(session / live["file"], encoding="utf-8")))
        if not rows:
            continue
        fr = list(csv.DictReader(open(session / tk["frames_csv"], encoding="utf-8-sig")))
        t0, t_end = float(fr[0]["t_perf"]), float(fr[-1]["t_perf"])
        at = {r["frame"]: float(r["t_perf"]) for r in fr}
        arr_path = session / "free_arrivals.csv"
        fes = ([at[r["frame"]] - t0 for r in csv.DictReader(open(arr_path, encoding="utf-8-sig"))
                if r.get("take", str(tk["take"])) == str(tk["take"]) and r["frame"] in at] if arr_path.exists() else [])
        a0, a1 = 30.0, t_end - t0 - 30.0
        print(f"\n[v2 표] 녹화 {tk['take']}: 자동 첫 노출 {len(fes)}번(사진 확인 전), 기준 "
              + ", ".join(f"{LABELS[m]} {live['thresholds'][m]}" for m in live["methods"])
              + ". 탐지 = 첫 노출 전 3초 안, 오경보 = 첫 노출 6초 전~10초 뒤 밖(처음·끝 30초 제외)")
        print("  방법   탐지(3초 안)  6초 안  리드 중앙값   오경보")
        for m in live["methods"]:
            ta = np.array([float(r["t_perf"]) - t0 for r in rows if r.get(f"alarm_{m}") == "1"])
            det, det6, leads = 0, 0, []
            keep = (ta >= a0) & (ta < a1)
            for fe in fes:
                w = ta[(ta >= fe - 3.0) & (ta < fe)]
                if len(w):
                    det += 1
                    leads.append(fe - w.min())
                det6 += int(np.any((ta >= fe - 6.0) & (ta < fe)))
                keep &= ~((ta >= fe - 6.0) & (ta < fe + 10.0))
            lead = f"{np.median(leads):.2f}초" if leads else "-"
            print(f"  {LABELS[m] + ('H' if m == 'm2' else ''):<5} {det:>3}/{len(fes):<3}      {det6:>3}     {lead:>8}   {int(keep.sum()):>4}")


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")
    p = argparse.ArgumentParser(description="실시간 그림자 감지 시연")
    p.add_argument("--camera", default=None, help="카메라 번호나 이름 일부(생략하면 camera_settings.json의 카메라)")
    p.add_argument("--roi", default="roi_hallA.json", help="카메라일 때 ROI 파일(recorder 폴더 안)")
    p.add_argument("--session", default=None, help="녹화 재생: 세션 폴더")
    p.add_argument("--take", type=int, default=2, help="녹화 재생: 녹화 번호")
    p.add_argument("--labels", nargs="+", default=None, help="재생 결과를 맞춰 볼 라벨 이름(생략하면 시행이 가장 많은 파일)")
    p.add_argument("--fast", action="store_true", help="재생을 최대 속도로")
    p.add_argument("--start", type=float, default=0.0, help="재생: 녹화 시작 뒤 이 초부터 보여 주기(기준선은 그 WARM초 전부터 쌓음)")
    p.add_argument("--duration", type=float, default=None,
                   help="재생: 이 초만큼만 보여 주고 끝(발표용 짧은 영상). --record: 녹화가 이 초를 넘으면 저절로 끝내고 분석")
    p.add_argument("--version", choices=["v2", "v1"], default="v2",
                   help="v2 = 11/27 잠근 최종 판(M0·M2H·RBF, 기본), v1 = 11/1 고정본(M0·M1·M2, 지난 녹화 재현용)")
    p.add_argument("--method", choices=["m2", "m1", "m0", "rbf"], default="m2",
                   help="화면(재생·카메라)·소리에 쓸 방법. v2: m0·m2(M2H)·rbf, v1: m0·m1·m2")
    p.add_argument("--k", type=float, default=None, help="경보 기준(M0 기본 20, M1·M2 기본은 모델의 --target 값)")
    p.add_argument("--target", default="평상시 12/h", help="M1·M2 기준 이름(모델 파일의 thresholds)")
    p.add_argument("--model", default=None, help="모델 파일(생략하면 m2_model.joblib / m1_model.json)")
    p.add_argument("--save", default=None, help="화면을 이 mp4로 저장(경로는 영어만)")
    p.add_argument("--no-window", action="store_true", help="창 없이(재생 결과·처리 시간만)")
    p.add_argument("--no-sound", action="store_true")
    p.add_argument("--record", action="store_true",
                   help="켜 두고 지나가는 사람으로 시험: 세 방법 동시(v2 M0·M2H·RBF / v1 M0·M1·M2), 영상·CSV 저장, q로 끄면 free_eval로 분석")
    p.add_argument("--video", default=None, help="--record와 함께: 카메라 대신 이 동영상을 실제 속도로(시험용)")
    p.add_argument("--tag", default=None, help="--record: 세션 폴더 이름 끝에 붙일 조건 표시(영문, 예: S = 스탠드 켬·어두운 바닥)")
    p.add_argument("--exposure", type=int, default=None, help="--record: 노출만 이 값으로(밝은 바닥 = -7)")
    p.add_argument("--data-root", default=r"C:\shadow_data", help="--record: 저장 위치(영문 경로)")
    a = p.parse_args()
    if a.record:
        return run_record(a)

    if a.method not in VERSION_METHODS[a.version]:
        sys.exit(f"{a.version}에는 {a.method.upper()}가 없습니다({', '.join(VERSION_METHODS[a.version])} 중에서).")
    scorer = Scorer(a.method, a.k, a.model, a.target, version=a.version)
    src = FrameSource(a)
    regions = src.regions
    fx = make_fx(a.version, regions)
    alarm = Alarm(scorer.k)
    hist, alarms, proc, last_alarm = [], [], [], None
    raw_cross = None                            # M0: 원신호(평활 전 z)가 기준을 처음 넘은 시각(경보 지연 Y)
    writer, paused, n = None, False, 0
    win = "live_detect"
    if not a.no_window:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, VW + PW, VH)
    print(f"{scorer.name}. 창을 한 번 클릭하고 q로 끝냅니다.")
    t_first = None
    while True:
        if not paused:
            got = src.next()
            if got is None:
                break
            t, frame = got
            t_first = t if t_first is None else t_first
            if frame is None:                                   # 보여 줄 곳보다 한참 앞(--start): 건너뜀
                continue
            if a.duration is not None and t - t_first > a.start + a.duration:
                break
            t0 = time.perf_counter()
            cells, ref = regions.cell_means(frame, linear=True)
            f = fx.update(t, ref, cells)
            score = scorer(f)
            fired = alarm.update(t, score)
            proc.append(1000 * (time.perf_counter() - t0))
            zr = f["z_raw"]
            if scorer.method == "m0":
                raw_cross = (raw_cross or t) if zr == zr and zr > scorer.k else None
            if fired:
                # Y는 원신호가 기준을 넘고 난 뒤 첫 경보만(재경보 금지가 끝나 다시 울린 경보는 넘은 지 오래라 빼고 잰다)
                first = raw_cross is not None and (last_alarm is None or raw_cross > last_alarm)
                y = t - raw_cross if first else np.nan
                alarms.append((t, y))
                last_alarm = t
                print(f"  경보 {len(alarms)}: 시작 뒤 {t - t_first:7.1f}초, 점수 {score:.1f}"
                      + (f", 경보 지연 Y {y:.2f}초" if y == y else ""))
                if not a.no_sound:
                    beep()
            hist.append((t, score))
            while hist and hist[0][0] < t - HISTORY:
                hist.pop(0)
            n += 1
        if a.no_window and writer is None and not a.save:
            continue
        if src.replay and t - t_first < a.start:              # 기준선 쌓는 중(화면·저장 안 함)
            continue
        if not a.no_window or a.save:
            ms = np.median(proc[-300:]) if proc else 0
            info = [f"처리 {ms:.2f} ms/프레임 (기준 33 ms)", f"경보 {len(alarms)}번",
                    f"z 격자 평균 {f['z_mean']:.1f}" if f["z_mean"] == f["z_mean"] else "기준선 쌓는 중",
                    "재생: " + Path(a.session).name + f" 녹화 {a.take}" if src.replay else "카메라"]
            view = draw_view(frame, regions, fx, hist, scorer, info, None if last_alarm is None else t - last_alarm)
            if a.save:
                if writer is None:
                    writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), 30, (view.shape[1], view.shape[0]))
                if not paused:
                    writer.write(view)
            if not a.no_window:
                cv2.imshow(win, view)
                k = cv2.waitKey(1) & 0xFF
                if k in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if k == ord(" ") and src.replay:
                    paused = not paused
                if k == ord("b"):
                    fx = make_fx(a.version, regions)
                    print("  기준선을 다시 쌓습니다.")
    src.close()
    if writer is not None:
        writer.release()
    if not a.no_window:
        cv2.destroyAllWindows()
    if proc:
        pr = np.array(proc)
        print(f"\n프레임 {n}장. 처리 시간 X(칸 평균 + 특징 + 점수): 중앙값 {np.median(pr):.2f} ms, 95% {np.percentile(pr, 95):.2f} ms, "
              f"최대 {pr.max():.2f} ms (기준 33 ms)")
    ys = [y for _, y in alarms if y == y]
    if ys:
        print(f"경보 지연 Y(원신호가 기준을 처음 넘은 때 -> 경보): 중앙값 {np.median(ys):.2f}초, 범위 {min(ys):.2f}~{max(ys):.2f}초 ({len(ys)}번)")
    if src.replay and t_first is not None:
        report_replay(src, alarms, a.labels, t_first + max(0.0, a.start - WARM) + BASE_WAIT, t)


if __name__ == "__main__":
    main()
