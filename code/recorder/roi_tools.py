"""ROI·기준영역·진입 영역과 칸별 밝기 (2단계).

녹화(recorder.py)와 나중의 실시간 감지·재생 평가가 이 파일의 함수를 그대로 쓴다.

    python roi_tools.py --location 복도A --camera 1 --fourcc MJPG          카메라 화면에서 영역 지정 -> roi_복도A.json
    python roi_tools.py --location 복도A --source 녹화.avi                 동영상에서 영역 지정
    python roi_tools.py --location 복도A --camera 1 --fourcc MJPG --check  저장된 영역을 겹쳐 보고 처리 시간 측정

영역 세 가지
  ROI        모퉁이 바로 너머 바닥. 꼭짓점 4개 클릭 -> 원근에 맞춰 rows x cols 칸(기본 4 x 4).
             클릭 순서: 아래 왼쪽 -> 아래 오른쪽 -> 위 오른쪽 -> 위 왼쪽.
             칸 번호 = 행 x cols + 열, 행 0은 1·2번 꼭짓점(아래) 쪽, 열 0은 1·4번 꼭짓점(왼쪽) 쪽.
  기준영역   카메라 쪽, ROI와 같은 바닥재인데 그림자가 안 닿는 곳. 드래그한 직사각형.
  진입 영역  사람이 처음 화면에 들어오는 모퉁이 가장자리. 드래그한 직사각형(첫 노출 후보 찾기용).
"""
import os

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

import argparse
import datetime
import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
LINEAR_GAMMA = 2.2  # 6-3 선형화(역감마 약 2.2)
_LINEAR_LUT = ((np.arange(256) / 255.0) ** LINEAR_GAMMA).astype(np.float32)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def regions_path(location):
    """장소 이름별 영역 파일 경로(프로그램 폴더의 roi_<장소>.json)."""
    safe = re.sub(r'[\\/:*?"<>|\s]+', "_", location.strip())
    return HERE / f"roi_{safe}.json"


def _rect_from(x0, y0, x1, y1, w, h):
    x0, x1 = sorted((int(round(x0)), int(round(x1))))
    y0, y1 = sorted((int(round(y0)), int(round(y1))))
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    return (x0, y0, max(0, x1 - x0), max(0, y1 - y0))


class Regions:
    """ROI 칸·기준영역·진입 영역. 칸 마스크를 미리 만들어 두고 프레임마다 평균만 낸다."""

    def __init__(self, frame_size, roi_points, reference_rect, entry_rect=None, rows=4, cols=4, location=""):
        self.location = location
        self.frame_size = (int(frame_size[0]), int(frame_size[1]))  # (가로, 세로)
        self.roi_points = np.asarray(roi_points, np.float32).reshape(4, 2)
        self.reference_rect = tuple(int(v) for v in reference_rect)
        self.entry_rect = tuple(int(v) for v in entry_rect) if entry_rect else None
        self.rows, self.cols = int(rows), int(cols)
        self.n_cells = self.rows * self.cols
        w, h = self.frame_size

        if not cv2.isContourConvex(np.round(self.roi_points).astype(np.int32).reshape(-1, 1, 2)):
            raise ValueError("ROI 꼭짓점 4개가 볼록한 사각형이 아닙니다(순서가 꼬였거나 한 점이 안쪽에 있음).")
        unit = np.float32([[0, 0], [self.cols, 0], [self.cols, self.rows], [0, self.rows]])
        self.homography = cv2.getPerspectiveTransform(unit, self.roi_points)
        self.cell_polygons = []
        for r in range(self.rows):
            for c in range(self.cols):
                corners = np.float32([[[c, r], [c + 1, r], [c + 1, r + 1], [c, r + 1]]])
                self.cell_polygons.append(cv2.perspectiveTransform(corners, self.homography)[0])

        # 픽셀마다 칸 번호(-1 = ROI 밖). 이웃 칸 경계 픽셀은 나중에 그린 칸 하나에만 속한다
        labels = np.full((h, w), -1, np.int16)
        for k, poly in enumerate(self.cell_polygons):
            cv2.fillPoly(labels, [np.round(poly * 16).astype(np.int32)], k, lineType=cv2.LINE_8, shift=4)
        flat = labels.ravel()
        self._idx = np.flatnonzero(flat >= 0)
        self._cell_of = flat[self._idx].astype(np.intp)
        self.cell_pixels = np.bincount(self._cell_of, minlength=self.n_cells)
        if (self.cell_pixels == 0).any():
            raise ValueError("픽셀이 하나도 없는 칸이 있습니다. ROI를 더 크게 잡거나 칸 수를 줄이세요.")

        x, y, rw, rh = self.reference_rect
        if rw < 8 or rh < 8 or x < 0 or y < 0 or x + rw > w or y + rh > h:
            raise ValueError(f"기준영역 {self.reference_rect}이 너무 작거나 화면 밖입니다.")
        self._ref_slice = (slice(y, y + rh), slice(x, x + rw))

    # -- 프레임 처리 ---------------------------------------------------------

    def check_frame(self, frame):
        h, w = frame.shape[:2]
        if (w, h) != self.frame_size or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"프레임 크기 {w}x{h}가 영역을 정한 크기 {self.frame_size[0]}x{self.frame_size[1]}와 다릅니다.")

    def cell_means(self, frame, linear=False):
        """칸별 B, G, R 평균 (n_cells, 3)과 기준영역 B, G, R 평균 (3,).

        linear=False: 8비트 원본 값 그대로의 평균(감마 보정 등 가공 없음). 녹화 기록용.
        linear=True : 픽셀마다 역감마(2.2)로 선형화한 뒤 평균(0~1). 6-3 처리 순서(선형화 -> 칸 평균)용.
        """
        self.check_frame(frame)
        px = frame.reshape(-1, 3)[self._idx]
        ref = frame[self._ref_slice]
        if linear:
            px = _LINEAR_LUT[px]
            ref_mean = _LINEAR_LUT[ref].reshape(-1, 3).mean(axis=0, dtype=np.float64)
        else:
            ref_mean = np.array(cv2.mean(ref)[:3])
        cells = np.empty((self.n_cells, 3))
        for ch in range(3):
            cells[:, ch] = np.bincount(self._cell_of, weights=px[:, ch], minlength=self.n_cells)
        cells /= self.cell_pixels[:, None]
        return cells, ref_mean

    def crop(self, frame, which="entry"):
        """기준영역("reference") 또는 진입 영역("entry")을 잘라 돌려준다(사본 아님)."""
        rect = self.entry_rect if which == "entry" else self.reference_rect
        if rect is None:
            return None
        x, y, rw, rh = rect
        return frame[y:y + rh, x:x + rw]

    # -- 화면 표시 -----------------------------------------------------------

    def draw(self, img, scale=1.0, numbers=True, grid_color=(0, 255, 255)):
        """img(원본을 scale배 한 화면용 사본)에 칸 격자·번호, 기준영역, 진입 영역을 그린다."""
        for k, poly in enumerate(self.cell_polygons):
            p = np.round(poly * scale * 16).astype(np.int32)
            cv2.polylines(img, [p], True, grid_color, 1, cv2.LINE_AA, shift=4)
            bw, bh = (poly.max(axis=0) - poly.min(axis=0)) * scale
            if numbers and bw >= 22 and bh >= 14:  # 칸이 너무 작게 보이면 번호끼리 겹쳐서 생략
                cx, cy = poly.mean(axis=0) * scale
                # 그림자 글자는 같은 굵기로 1픽셀 비켜 쓴다(OpenCV 5는 굵기가 다르면 글자 폭이 달라 어긋난다)
                cv2.putText(img, str(k), (int(cx) - 6, int(cy) + 6), FONT, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
                cv2.putText(img, str(k), (int(cx) - 7, int(cy) + 5), FONT, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
        for rect, color, name in ((self.reference_rect, (255, 255, 0), "REF"), (self.entry_rect, (255, 0, 255), "ENTRY")):
            if rect:
                x, y, rw, rh = (int(round(v * scale)) for v in rect)
                cv2.rectangle(img, (x, y), (x + rw, y + rh), color, 1, cv2.LINE_AA)
                cv2.putText(img, name, (x + 3, y + 16), FONT, 0.5, color, 1, cv2.LINE_AA)

    # -- 저장 / 불러오기 -----------------------------------------------------

    def to_dict(self):
        return {
            "location": self.location,
            "frame_size": list(self.frame_size),
            "grid": {"rows": self.rows, "cols": self.cols},
            "roi_points": self.roi_points.round(2).tolist(),
            "reference_rect": list(self.reference_rect),
            "entry_rect": list(self.entry_rect) if self.entry_rect else None,
            "cell_pixels": self.cell_pixels.tolist(),
            "cell_order": "칸 번호 = 행 x cols + 열. 행 0 = 1·2번 꼭짓점(아래) 쪽, 열 0 = 1·4번 꼭짓점(왼쪽) 쪽",
            "linear_gamma": LINEAR_GAMMA,
        }

    def save(self, path=None):
        path = Path(path) if path else regions_path(self.location)
        data = self.to_dict() | {"saved_at": f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}"}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return path

    @classmethod
    def from_dict(cls, d):
        return cls(d["frame_size"], d["roi_points"], d["reference_rect"], d.get("entry_rect"),
                   d["grid"]["rows"], d["grid"]["cols"], d.get("location", ""))

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


# ---------------------------------------------------------------------------
# 영역 지정 화면
# ---------------------------------------------------------------------------

_STEPS = [
    ("roi", ["STEP 1/3  ROI: click 4 floor corners in order",
             "bottom-left -> bottom-right -> top-right -> top-left"],
     "1/3 ROI: 바닥 꼭짓점 4개를 아래 왼쪽 -> 아래 오른쪽 -> 위 오른쪽 -> 위 왼쪽 순서로 클릭하세요."),
    ("reference", ["STEP 2/3  REFERENCE: drag a rectangle on the same floor,",
                   "camera side, where shadows never reach"],
     "2/3 기준영역: 카메라 쪽, ROI와 같은 바닥재이면서 그림자가 안 닿는 곳을 드래그하세요."),
    ("entry", ["STEP 3/3  ENTRY: drag a rectangle along the corner edge",
               "where a person first appears"],
     "3/3 진입 영역: 사람이 처음 화면에 들어오는 모퉁이 가장자리를 세로로 길게 드래그하세요."),
]
_KEYS_LINE = "Enter: next   Backspace/right-click: undo   r: redo step   q: cancel"


class _Editor:
    """마우스·키 입력으로 영역을 정하는 상태. 화면 루프와 분리해 두어 입력만 따로 시험할 수 있다."""

    def __init__(self, frame_size, rows, cols, location, view_scale=1.0):
        self.frame_size = frame_size
        self.rows, self.cols = rows, cols
        self.location = location
        self.scale = view_scale
        self.step = 0
        self.points = []
        self.grid = None  # 꼭짓점 4개가 모이면 칸 미리보기(Regions)
        self.rects = {"reference": None, "entry": None}
        self.drag = None
        self.message = ""

    @property
    def name(self):
        return _STEPS[self.step][0]

    def _set_grid(self):
        w, h = self.frame_size
        try:
            self.grid = Regions(self.frame_size, self.points, (0, 0, min(w, 8), min(h, 8)), None, self.rows, self.cols)
            self.message = ""
        except ValueError as e:
            self.grid = None
            self.message = "Not a convex quad - redo (r)" if "볼록" in str(e) else "ROI too small - redo (r)"
            print("  " + str(e))

    def on_mouse(self, event, x, y, flags, param=None):
        x, y = x / self.scale, y / self.scale
        w, h = self.frame_size
        if self.name == "roi":
            if event == cv2.EVENT_LBUTTONDOWN and len(self.points) < 4:
                self.points.append((x, y))
                if len(self.points) == 4:
                    self._set_grid()
            elif event == cv2.EVENT_RBUTTONDOWN:
                self.undo()
        else:
            if event == cv2.EVENT_LBUTTONDOWN:
                self.drag = [x, y, x, y]
            elif event == cv2.EVENT_MOUSEMOVE and self.drag is not None:
                self.drag[2:] = [x, y]
            elif event == cv2.EVENT_LBUTTONUP and self.drag is not None:
                self.drag[2:] = [x, y]
                self.rects[self.name] = _rect_from(*self.drag, w, h)
                self.drag = None
            elif event == cv2.EVENT_RBUTTONDOWN:
                self.undo()

    def undo(self):
        if self.name == "roi":
            if self.points:
                self.points.pop()
            self.grid = None
        else:
            self.rects[self.name] = None
        self.message = ""

    def step_done(self):
        if self.name == "roi":
            return self.grid is not None
        r = self.rects[self.name]
        return r is not None and r[2] >= 8 and r[3] >= 8

    def on_key(self, key):
        """'done' / 'cancel' / None"""
        if key in (ord("q"), 27):
            return "cancel"
        if key in (8, 127):
            self.undo()
        elif key == ord("r"):
            if self.name == "roi":
                self.points, self.grid = [], None
            else:
                self.rects[self.name] = None
            self.message = ""
        elif key in (13, 10):
            if not self.step_done():
                self.message = "This step is not finished yet"
                return None
            self.step += 1
            if self.step == len(_STEPS):
                self.step -= 1
                return "done"
            print("  " + _STEPS[self.step][2])
        return None

    def result(self):
        return Regions(self.frame_size, self.points, self.rects["reference"], self.rects["entry"],
                       self.rows, self.cols, self.location)

    def render(self, frame):
        s = self.scale
        view = frame.copy() if s == 1.0 else cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        if self.grid is not None:
            self.grid.draw(view, s)
        for i, (px, py) in enumerate(self.points, 1):
            cv2.circle(view, (int(px * s), int(py * s)), 5, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.putText(view, str(i), (int(px * s) + 7, int(py * s) - 7), FONT, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
        for key, color, label in (("reference", (255, 255, 0), "REF"), ("entry", (255, 0, 255), "ENTRY")):
            r = self.rects[key]
            if r:
                x, y, rw, rh = (int(round(v * s)) for v in r)
                cv2.rectangle(view, (x, y), (x + rw, y + rh), color, 2, cv2.LINE_AA)
                cv2.putText(view, label, (x + 3, y + 18), FONT, 0.55, color, 2, cv2.LINE_AA)
        if self.drag is not None:
            x0, y0, x1, y1 = (int(v * s) for v in self.drag)
            cv2.rectangle(view, (x0, y0), (x1, y1), (255, 255, 255), 1, cv2.LINE_AA)
        lines = _STEPS[self.step][1] + [_KEYS_LINE] + ([self.message] if self.message else [])
        # 안내 글자 뒤를 어둡게 깔고 얇은 글자로 쓴다(OpenCV 5는 굵은 테두리 글자와 얇은 글자의 폭이 달라 번져 보인다)
        right = max(cv2.getTextSize(line, FONT, 0.6, 1)[0][0] for line in lines) + 20
        box = view[0:26 * len(lines) + 8, 0:min(right, view.shape[1])]
        box[:] = (box * 0.35).astype(np.uint8)
        y = 26
        for line in lines:
            cv2.putText(view, line, (10, y), FONT, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            y += 26
        return view


def define_regions(get_frame, frame_size, location, rows=4, cols=4, view_scale=1.0, win="roi_tools"):
    """get_frame()이 주는 실시간 화면 위에서 영역 세 가지를 지정한다. 취소하면 None.

    recorder.py의 e 키도 이 함수를 그대로 쓴다(get_frame = 녹화기가 받은 최신 프레임).
    """
    ed = _Editor(frame_size, rows, cols, location, view_scale)
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, ed.on_mouse)
    print("  " + _STEPS[0][2])
    print("  키: Enter 다음 단계, Backspace/오른쪽 클릭 되돌리기, r 이 단계 다시, q 취소")
    result = None
    last = None
    while True:
        frame = get_frame()
        if frame is not None:
            last = frame
        if last is None:
            if cv2.waitKey(15) & 0xFF in (ord("q"), 27):
                break
            continue
        cv2.imshow(win, ed.render(last))
        action = ed.on_key(cv2.waitKey(15) & 0xFF)
        if action == "cancel":
            break
        if action == "done":
            result = ed.result()
            break
    cv2.destroyWindow(win)
    return result


def region_warnings(regions):
    """영역 배치에서 눈여겨볼 점."""
    out = []
    quad = regions.roi_points.reshape(-1, 1, 2)
    x, y, rw, rh = regions.reference_rect
    ref = np.float32([[x, y], [x + rw, y], [x + rw, y + rh], [x, y + rh]]).reshape(-1, 1, 2)
    area, _ = cv2.intersectConvexConvex(quad, ref)
    if area > 0:
        out.append("기준영역이 ROI와 겹칩니다. 그림자가 기준영역에도 닿으면 상쇄가 망가집니다.")
    if regions.entry_rect is None:
        out.append("진입 영역이 없습니다.")
    small = int(regions.cell_pixels.min())
    if small < 200:
        out.append(f"가장 작은 칸이 {small}픽셀입니다. 칸이 작으면 노이즈가 커집니다.")
    return out


# ---------------------------------------------------------------------------
# 명령줄: 영역 지정 / 확인
# ---------------------------------------------------------------------------

def _open_source(args):
    """카메라(probe_camera와 같은 경로, 저장한 수동 값 적용) 또는 동영상 파일. (read 함수, 정리 함수)"""
    if args.source:
        cap = cv2.VideoCapture(args.source)
        if not cap.isOpened():
            sys.exit(f"동영상을 열지 못했습니다: {args.source}")

        def read():
            ok, frame = cap.read()
            if not ok:  # 끝까지 보면 처음부터 다시
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = cap.read()
            return frame if ok else None
        return read, cap.release

    import probe_camera
    saved = probe_camera.load_camera_settings(probe_camera.DEFAULT_CAMERA_SETTINGS)
    args.camera = probe_camera.resolve_camera(args.camera, saved)
    cap, applied = probe_camera.open_configured(args.camera, 1280, 720, 30, args.fourcc, saved)
    if cap is None:
        sys.exit(f"카메라 {args.camera}번을 열지 못했습니다.")
    probe_camera.print_applied(applied)

    def read():
        ok, frame = cap.read()
        return frame if ok else None
    return read, cap.release


def _print_means(regions, cells, ref):
    """칸별 밝기를 격자 모양으로 출력(BT.601 가중 합, 8비트 원본 값)."""
    luma = 0.114 * cells[:, 0] + 0.587 * cells[:, 1] + 0.299 * cells[:, 2]
    print("  칸별 평균 밝기 (위 줄이 화면 위쪽 = 행 번호 큰 쪽):")
    for r in reversed(range(regions.rows)):
        row = luma[r * regions.cols:(r + 1) * regions.cols]
        print("    " + "  ".join(f"[{r * regions.cols + c:2d}] {v:6.2f}" for c, v in enumerate(row)))
    b, g, r_ = ref
    print(f"  기준영역 B/G/R: {b:.2f} / {g:.2f} / {r_:.2f}")


def mode_check(args):
    path = regions_path(args.location)
    if not path.exists():
        sys.exit(f"{path.name}이 없습니다. --check 없이 실행해서 먼저 영역을 지정하세요.")
    regions = Regions.load(path)
    print(f"불러옴: {path}  ({regions.rows}x{regions.cols}칸, 칸 픽셀 {regions.cell_pixels.min()}~{regions.cell_pixels.max()}, "
          f"ROI 전체 {regions.cell_pixels.sum()}픽셀)")
    for w in region_warnings(regions):
        print("  [주의] " + w)
    read, release = _open_source(args)
    win = "roi_tools: check"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    raw_ms, lin_ms = [], []
    last = None
    t_end = time.perf_counter() + args.seconds
    while time.perf_counter() < t_end:
        frame = read()
        if frame is None:
            print("프레임을 받지 못했습니다.")
            break
        t0 = time.perf_counter()
        cells, ref = regions.cell_means(frame)
        t1 = time.perf_counter()
        regions.cell_means(frame, linear=True)
        t2 = time.perf_counter()
        raw_ms.append((t1 - t0) * 1000)
        lin_ms.append((t2 - t1) * 1000)
        last = (cells, ref)
        s = args.view_scale
        view = frame.copy() if s == 1.0 else cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        regions.draw(view, s)
        cv2.putText(view, f"cell_means {raw_ms[-1]:.2f} ms (linear {lin_ms[-1]:.2f} ms)   q: quit", (10, 26),
                    FONT, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow(win, view)
        if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
            break
    release()
    cv2.destroyAllWindows()
    if not raw_ms:
        return
    for name, v in (("원본 평균", raw_ms), ("선형화 평균", lin_ms)):
        a = np.asarray(v)
        print(f"  cell_means {name}: {len(a)}프레임, 중앙값 {np.median(a):.2f} ms, 95% {np.percentile(a, 95):.2f} ms, "
              f"최대 {a.max():.2f} ms")
    _print_means(regions, *last)


def mode_define(args):
    path = regions_path(args.location)
    if path.exists():
        print(f"{path.name}이 이미 있습니다. 끝까지 지정하면 덮어씁니다(취소하면 그대로).")
    read, release = _open_source(args)
    first = None
    for _ in range(60):
        first = read()
        if first is not None:
            break
    if first is None:
        release()
        sys.exit("프레임을 받지 못했습니다.")
    h, w = first.shape[:2]
    regions = define_regions(read, (w, h), args.location, args.rows, args.cols, args.view_scale)
    release()
    cv2.destroyAllWindows()
    if regions is None:
        print("취소했습니다. 저장하지 않았습니다.")
        return
    saved = regions.save(path)
    print(f"저장: {saved}  ({regions.rows}x{regions.cols}칸, 칸 픽셀 {regions.cell_pixels.min()}~{regions.cell_pixels.max()})")
    for warn in region_warnings(regions):
        print("  [주의] " + warn)
    print("확인: 같은 명령에 --check를 붙이면 영역을 겹쳐 보고 처리 시간을 잽니다.")


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")
    p = argparse.ArgumentParser(description="ROI·기준영역·진입 영역 지정과 확인 (2단계)")
    p.add_argument("--location", required=True, help="장소 이름. roi_<장소>.json으로 저장된다")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--camera", default=None, help="카메라 번호나 이름 일부. 생략하면 camera_settings.json의 카메라")
    src.add_argument("--source", default=None, help="카메라 대신 동영상 파일")
    p.add_argument("--fourcc", default="MJPG", help="카메라 형식(C920은 MJPG)")
    p.add_argument("--rows", type=int, default=4)
    p.add_argument("--cols", type=int, default=4)
    p.add_argument("--check", action="store_true", help="저장된 영역을 겹쳐 보고 처리 시간을 잰다")
    p.add_argument("--seconds", type=float, default=10.0, help="--check 측정 시간(초)")
    p.add_argument("--view-scale", type=float, default=1.0, help="화면 표시 배율(클릭 좌표는 원본 기준으로 자동 환산)")
    args = p.parse_args()
    if args.fourcc:
        args.fourcc = args.fourcc.upper()
    (mode_check if args.check else mode_define)(args)


if __name__ == "__main__":
    main()
