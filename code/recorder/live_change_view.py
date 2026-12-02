"""실시간 미리보기: 왼쪽 원본 | 오른쪽 '기준선 대비 밝기 변화율'을 증폭한 영상.

처리는 CLAUDE.md 6-3 순서를 따른다(인과적: 과거·현재 프레임만 사용).
  1) 선형화(역감마 2.2)  2) 축소(640x360, 선택 블러)  3) 기준선 = 최근 τ초 지수이동평균(갱신 정지 가능)
  4) 변화율 = (현재 - 기준선) / 기준선  5) 0.1초 이하 과거 방향 평활화  6) 증폭 후 색으로 표시
계산은 ChangeMap 하나에 모아 두고, recorder.py 화면의 오른쪽 색깔 화면도 같은 ChangeMap을 쓴다.
카메라는 probe_camera.open_configured로 열어 camera_settings.json 값을 복원한다. 설정은 바꾸지 않는다.
보기 전용 도구이며 녹화·감지에는 쓰이지 않는다.

실행(recorder 폴더에서):  python live_change_view.py [--tau 5] [--gain 3000] [--blur 5] [--camera C920]
"""
import os, sys, time, datetime, argparse
from pathlib import Path
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import numpy as np
import cv2
import probe_camera as pc
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
try:
    FONT = ImageFont.truetype(r"C:\Windows\Fonts\malgun.ttf", 15)
except OSError:  # 맑은 고딕이 없으면 기본 글꼴(한글이 깨질 수 있음)
    FONT = ImageFont.load_default()
LUT_LIN = ((np.arange(256) / 255.0) ** 2.2).astype(np.float32)
PW, PH = 640, 360          # 패널 크기
BAR = 54                   # 아래 글자 띠 높이


def diverging_lut():
    """어두워짐 = 파랑, 밝아짐 = 빨강, 변화 없음 = 연한 회색 (BGR)."""
    lut = np.zeros((256, 1, 3), np.uint8)
    neutral = np.array([235, 235, 235], float); blue = np.array([235, 99, 37], float); red = np.array([38, 38, 220], float)
    for i in range(256):
        if i < 128:
            t = (128 - i) / 128.0; c = neutral * (1 - t) + blue * t
        else:
            t = (i - 128) / 127.0; c = neutral * (1 - t) + red * t
        lut[i, 0] = c.astype(np.uint8)
    return lut


LUT_DIV = diverging_lut()
MODES = ["양방향 색(어두움=파랑, 밝음=빨강)", "반전 흑백(어두워진 곳만 밝게)", "회색(128 중심)",
         "흑백(바탕 흰색, 어두워진 곳만 검게)"]


class ChangeMap:
    """기준선(최근 tau초 지수이동평균) 대비 밝기 변화율을 640x360에서 계산한다.

    update()에는 받은 순서대로 프레임과 받은 시각을 넣는다. 지금 프레임과 그 전 기준선만 쓰므로 인과적이다.
    """

    def __init__(self, tau=5.0, gain=3000.0, blur=5, smooth=0.1):
        self.tau, self.gain, self.blur, self.smooth = tau, gain, blur, smooth
        self.reset()

    def reset(self):
        """기준선을 버린다. 다음 프레임이 새 기준선이 된다(카메라를 옮겼거나 조명을 바꾼 뒤)."""
        self.base = self.rel_s = self.small = None
        self.t_prev = self.t_base0 = None

    def update(self, frame, t, frozen=False):
        """프레임 하나를 넣는다. 기준선을 새로 잡은 첫 프레임이면 None, 아니면 직전 프레임과의 간격(초)."""
        self.small = cv2.resize(frame, (PW, PH), interpolation=cv2.INTER_AREA)
        lin = LUT_LIN[cv2.cvtColor(self.small, cv2.COLOR_BGR2GRAY)]
        if self.blur:
            lin = cv2.GaussianBlur(lin, (self.blur, self.blur), 0)
        if self.base is None:
            self.base = lin.copy(); self.rel_s = np.zeros_like(lin); self.t_prev = t; self.t_base0 = t
            return None
        dt = max(t - self.t_prev, 1e-3); self.t_prev = t
        rel = (lin - self.base) / np.maximum(self.base, 1e-3)          # 이전 기준선 대비 변화율(인과적)
        if not frozen:
            self.base += min(1.0, dt / self.tau) * (lin - self.base)    # 기준선 갱신(과거 방향 지수이동평균)
        self.rel_s += min(1.0, dt / self.smooth) * (rel - self.rel_s) if self.smooth > 0 else (rel - self.rel_s)
        return dt

    def warmup_left(self):
        """기준선이 아직 τ초가 안 됐으면 남은 초, 다 됐으면 0."""
        if self.t_base0 is None:
            return self.tau
        return max(0.0, self.tau - (self.t_prev - self.t_base0))

    def darkest(self):
        """가장 많이 어두워진 곳의 변화율과 (x, y) 위치(640x360 기준)."""
        y, x = np.unravel_index(int(np.argmin(self.rel_s)), self.rel_s.shape)
        return float(self.rel_s[y, x]), (int(x), int(y))

    def image(self, mode=0):
        """변화율을 증폭해 색으로 바꾼 640x360 BGR 영상."""
        if mode == 0:
            return cv2.applyColorMap(np.clip(128 + self.rel_s * self.gain, 0, 255).astype(np.uint8), LUT_DIV)
        if mode == 1:
            return cv2.cvtColor(np.clip(-self.rel_s * self.gain, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        if mode == 3:  # 그림자처럼 보이게: 변화 없음·밝아짐 = 흰색, 어두워진 만큼 검게
            return cv2.cvtColor(np.clip(255 + self.rel_s * self.gain, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        return cv2.cvtColor(np.clip(128 + self.rel_s * self.gain, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def bar_image(lines, width):
    img = Image.new("RGB", (width, BAR), (24, 24, 28)); d = ImageDraw.Draw(img)
    for i, line in enumerate(lines):
        d.text((8, 6 + i * 22), line, font=FONT, fill=(235, 235, 235))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def main():
    ap = argparse.ArgumentParser(description="원본 | 변화 증폭 실시간 미리보기")
    ap.add_argument("--tau", type=float, default=5.0, help="기준선 이동평균 시간(초)")
    ap.add_argument("--gain", type=float, default=3000.0, help="증폭 배율 (1%% 변화 = gain/100 단계)")
    ap.add_argument("--blur", type=int, default=5, help="가우시안 블러 커널(0이면 없음, 홀수)")
    ap.add_argument("--smooth", type=float, default=0.1, help="변화율의 과거 방향 평활화 시간(초, 0.2 이하)")
    ap.add_argument("--camera", default=None, help="카메라 번호나 이름 일부. 생략하면 camera_settings.json의 카메라")
    ap.add_argument("--out", default=str(HERE / "probe_out" / "live"), help="s 키로 저장할 화면의 폴더")
    a = ap.parse_args()

    saved = pc.load_camera_settings(str(pc.DEFAULT_CAMERA_SETTINGS))
    if saved is None:
        print("camera_settings.json이 없습니다. probe_camera.py settings로 먼저 저장하세요."); return 2
    idx = pc.resolve_camera(a.camera, saved)
    cap, applied = pc.open_configured(idx, 1280, 720, 30, "MJPG", saved)
    if cap is None:
        print("카메라를 열지 못했습니다."); return 2
    pc.print_applied(applied)
    if not applied or applied.get("ok") is not True:
        print("[주의] 설정 복원이 완전하지 않습니다. 미리보기는 계속합니다.")

    win = "live view: original | amplified change"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL); cv2.resizeWindow(win, PW * 2, PH + BAR)
    cm = ChangeMap(a.tau, a.gain, a.blur, a.smooth)
    mode, frozen, show_help = 0, False, True
    fps = 0.0; proc_ms = 0.0
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    print("창이 떴습니다. q 종료 / +,- 증폭 / [,] 기준선 시간 / b 기준선 초기화 / p 갱신 정지 / m 모드 / n 블러 / s 저장 / h 도움말")

    while True:
        ok, frame = cap.read(); t = time.perf_counter()
        if not ok:
            print("프레임 수신 실패"); break
        t0 = time.perf_counter()
        dt = cm.update(frame, t, frozen)
        if dt is None:
            continue
        fps = 0.9 * fps + 0.1 / dt if fps else 1 / dt
        right = cm.image(mode)
        left = cm.small.copy()
        mn, (x, y) = cm.darkest()
        if mn < -0.01:  # 1% 넘게 어두워진 곳이 있으면 위치 표시
            for img in (left, right):
                cv2.circle(img, (x, y), 18, (0, 215, 255), 2)
        proc_ms = 0.9 * proc_ms + 0.1 * (time.perf_counter() - t0) * 1000 if proc_ms else (time.perf_counter() - t0) * 1000

        wait = cm.warmup_left()
        status = (f"증폭 x{cm.gain:.0f} (1% 변화 = {cm.gain / 100:.0f}단계)   기준선 τ {cm.tau:.1f}s"
                  + ("  [갱신 정지]" if frozen else ("  [준비 중 %.0f/%.0fs]" % (cm.tau - wait, cm.tau) if wait > 0 else ""))
                  + f"   모드: {MODES[mode]}   블러 {cm.blur}   {fps:.1f}fps  처리 {proc_ms:.1f}ms"
                  f"   평균 변화 {cm.rel_s.mean() * 100:+.2f}%   최대 감소 {mn * 100:+.2f}%")
        keys = "q 종료   + / - 증폭   [ / ] 기준선 시간   b 기준선 초기화   p 기준선 갱신 정지/재개   m 모드   n 블러   s 화면 저장   h 도움말 숨김"
        bar = bar_image([status, keys] if show_help else [status], PW * 2)
        view = np.vstack([np.hstack([left, right]), bar])
        cv2.imshow(win, view)

        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        elif k in (ord("+"), ord("=")): cm.gain = min(cm.gain * 1.5, 100000)
        elif k == ord("-"): cm.gain = max(cm.gain / 1.5, 50)
        elif k == ord("["): cm.tau = max(cm.tau / 1.5, 0.5)
        elif k == ord("]"): cm.tau = min(cm.tau * 1.5, 60)
        elif k == ord("b"): cm.reset()
        elif k == ord("p"): frozen = not frozen
        elif k == ord("m"): mode = (mode + 1) % len(MODES)
        elif k == ord("n"): cm.blur = {0: 5, 5: 11, 11: 0}.get(cm.blur, 0)
        elif k == ord("h"): show_help = not show_help
        elif k == ord("s"):
            p = out / f"live_{datetime.datetime.now():%Y%m%d_%H%M%S}.png"
            cv2.imencode(".png", view)[1].tofile(str(p))  # cv2.imwrite는 한글 경로에 저장하지 못한다
            print("저장:", p)
    cap.release(); cv2.destroyAllWindows()
    print("종료")
    return 0


if __name__ == "__main__":
    sys.exit(main())
