"""시뮬레이션 2 영상 추출: ROI·기준영역을 옮긴 채 칸 평균(선형화 밝기 가중합)을 다시 뽑는다.

    python extract.py <세션 이름> [--max-trials N]
결과: cache/<세션>.pkl (scratchpad 안에만 쓴다. 저장소·C:\\shadow_data는 읽기만 한다)

roi_tools.Regions(세션 session.json의 regions = roi_hallA.json과 같은 좌표)로 만든 칸 픽셀 집합을
정수 픽셀만큼 평행이동해서 쓴다(정수 이동이면 다각형을 옮겨 다시 칠한 것과 같은 픽셀 집합: 처음에 확인).
밝기 = cell_means(linear=True)의 B,G,R 평균을 features.LUMA로 합친 값과 같다(합이 선형이라 픽셀마다 합친 뒤 평균해도 같음).
흘림(소수 픽셀)은 양옆 정수 이동 값의 선형 보간 = 영상을 쌍선형 보간으로 옮긴 것과 같다.
"""
import argparse, pickle, sys, time
from pathlib import Path
import numpy as np
import cv2

from common import OUT, PRE, SESSIONS, segments, session_info, take_frames
from roi_tools import Regions, _LINEAR_LUT
from features import LUMA

W, H = 1280, 720
CY0, CY1, CX0, CX1 = 180, 720, 280, 840          # 계산에 쓰는 화면 조각
FIXED = [(0, 0)] + [(d, 0) for d in (-20, -10, -5, -2, 2, 5, 10, 20)] + [(0, d) for d in (-20, -10, -5, -2, 2, 5, 10, 20)] \
        + [(5, 5), (-5, -5), (10, 10), (-10, -10), (20, -20), (-20, 20)]
SPEEDS = [0.5, 1, 2, 5, 10]                       # px/s
STATIC = [(d, 0) for d in (-10, -5, -3, -2, -1, 1, 2, 3, 5, 10)] + [(0, d) for d in (-10, -5, -3, -2, -1, 1, 2, 3, 5, 10)]
QUIET = (16.0, 14.0)                              # 조용한 프레임: 첫 노출 16초 전 ~ 14초 전(출발점에 서 있는 시간)


class Shifter:
    def __init__(self, reg):
        self.reg = reg
        ys, xs = np.divmod(reg._idx, W)
        self.ys, self.xs = ys - CY0, xs - CX0
        self.cell = reg._cell_of
        self.npx = reg.cell_pixels.astype(float)
        self.cw = CX1 - CX0
        x, y, rw, rh = reg.reference_rect
        self.ref = (x - CX0, y - CY0, rw, rh)

    def roi_idx(self, dx, dy):
        yy, xx = self.ys + dy, self.xs + dx
        assert yy.min() >= 0 and yy.max() < CY1 - CY0 and xx.min() >= 0 and xx.max() < self.cw, (dx, dy)
        return yy * self.cw + xx

    def means(self, Y, dx, dy):
        """Y = 조각의 선형 밝기(LUMA 가중합). 칸 16개 + 기준영역 하나."""
        cells = np.bincount(self.cell, weights=Y.ravel()[self.roi_idx(dx, dy)], minlength=16) / self.npx
        x, y, rw, rh = self.ref
        r0, r1 = max(0, y + dy), min(CY1 - CY0, y + dy + rh)      # 화면 밖으로 나간 줄은 버림(아래로 14픽셀 넘게 옮길 때)
        c0, c1 = max(0, x + dx), min(self.cw, x + dx + rw)
        return cells, float(Y[r0:r1, c0:c1].mean()), (r1 - r0)


def check_equivalence(reg, sh, frame):
    """정수 이동 = 다각형·직사각형을 옮겨 Regions를 새로 만든 것과 같은지, 0 이동 = cell_means(linear=True)와 같은지."""
    Y = luma_crop(frame)
    for dx, dy in [(0, 0), (5, -3), (-20, 20), (10, -150)]:
        x, y, rw, rh = reg.reference_rect
        r2 = Regions(reg.frame_size, reg.roi_points + np.float32([dx, dy]), (x + dx, y + dy, rw, min(rh, H - (y + dy))),
                     None, reg.rows, reg.cols)
        lc, lr = r2.cell_means(frame, linear=True)
        a, b, _ = sh.means(Y, dx, dy)
        print(f"  확인 ({dx:4d},{dy:4d}): 칸 픽셀 수 같음 {np.array_equal(r2.cell_pixels, reg.cell_pixels)}, "
              f"칸 최대 상대차 {np.abs(a / (lc @ LUMA) - 1).max():.2e}, 기준 {abs(b / (lr @ LUMA) - 1):.2e}")


def luma_crop(frame):
    c = frame[CY0:CY1, CX0:CX1]
    return _LINEAR_LUT[c[..., 0]] * LUMA[0] + _LINEAR_LUT[c[..., 1]] * LUMA[1] + _LINEAR_LUT[c[..., 2]] * LUMA[2]


def drift_offsets(t, t_zero, v):
    o = v * (t - t_zero)
    n = np.floor(o).astype(int)
    return n, o - n


class VideoReader:
    def __init__(self, s, tk):
        self.s, self.tk = s, tk
        self.cap, self.file, self.pos = None, None, None

    def read(self, frame_no):
        for v in self.tk["videos"]:
            if v["first_frame"] <= frame_no < v["first_frame"] + v["frames"]:
                break
        else:
            raise IndexError(frame_no)
        vf = frame_no - v["first_frame"]
        if self.file != v["file"]:
            if self.cap is not None:
                self.cap.release()
            self.cap = cv2.VideoCapture(str(self.s / v["file"]))
            self.file, self.pos = v["file"], 0
        if self.pos != vf:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, vf)
            self.pos = vf
        ok, fr = self.cap.read()
        if not ok:
            raise IOError(f"{v['file']} {vf}")
        self.pos += 1
        return fr


def main():
    p = argparse.ArgumentParser()
    p.add_argument("session")
    p.add_argument("--max-trials", type=int, default=0)
    a = p.parse_args()
    name = a.session
    s, meta, rows, events, people = session_info(name)
    reg = Regions.from_dict(meta["regions"])
    sh = Shifter(reg)
    segs = segments(name)
    if a.max_trials:
        tr = [x for x in segs if x[0] == "trial"][:a.max_trials]
        segs = tr + [x for x in segs if x[0] == "neg"]
    takes = {str(tk["take"]): tk for tk in meta["takes"]}
    tcols = {k: take_frames(s, tk)["t_perf"] for k, tk in takes.items()}
    readers = {k: VideoReader(s, tk) for k, tk in takes.items()}
    first = readers["2"].read(100)
    check_equivalence(reg, sh, first)

    out = []
    t_start = time.perf_counter()
    nfr = 0
    for kind, take, row, i0, i1 in sorted(segs, key=lambda x: (x[1], x[3])):
        t = tcols[take][i0:i1]
        N = len(t)
        if kind == "trial":
            fe, st = float(row["first_exposure_t"]), float(row["start_t"])
        else:
            fe, st = float(t[0] + PRE), np.nan      # 대기 조각도 같은 흘림 모양(20초 뒤 = 0)
        rec = {"kind": kind, "take": take, "i0": i0, "i1": i1, "t": t, "fe": fe, "start": st,
               "trial_no": row["trial_no"] if row else None, "row": row,
               "roi": {}, "ref": {}, "ref_rows": {}}
        names = [f"F{dx}_{dy}" for dx, dy in FIXED] + [f"DY{v}" for v in SPEEDS] + [f"DX{v}" for v in SPEEDS]
        for nm in names:
            rec["roi"][nm] = np.empty((N, 16), np.float32)
            rec["ref"][nm] = np.empty(N, np.float32)
        rec["ref_rows"]["DY10"] = np.empty(N, np.int16)
        q = np.flatnonzero((t >= fe - QUIET[0]) & (t < fe - QUIET[1])) if kind == "trial" else np.array([], int)
        rec["quiet_idx"] = q
        rec["static_roi"] = {o: np.empty((len(q), 16), np.float32) for o in STATIC + [(0, 0)]}
        rec["static_ref"] = {o: np.empty(len(q), np.float32) for o in STATIC + [(0, 0)]}
        drifts = {v: drift_offsets(t, fe, v) for v in SPEEDS}
        qpos = {int(j): k for k, j in enumerate(q)}
        for j in range(N):
            fr = readers[take].read(i0 + j)
            Y = luma_crop(fr)
            for dx, dy in FIXED:
                c, r, _ = sh.means(Y, dx, dy)
                rec["roi"][f"F{dx}_{dy}"][j], rec["ref"][f"F{dx}_{dy}"][j] = c, r
            for v in SPEEDS:
                n, w = drifts[v][0][j], drifts[v][1][j]
                for axis in ("DY", "DX"):
                    o0 = (0, n) if axis == "DY" else (n, 0)
                    o1 = (0, n + 1) if axis == "DY" else (n + 1, 0)
                    c0, r0, rows0 = sh.means(Y, *o0)
                    c1, r1, _ = sh.means(Y, *o1)
                    rec["roi"][f"{axis}{v}"][j] = (1 - w) * c0 + w * c1
                    rec["ref"][f"{axis}{v}"][j] = (1 - w) * r0 + w * r1
                    if axis == "DY" and v == 10:
                        rec["ref_rows"]["DY10"][j] = rows0
            if j in qpos:
                k = qpos[j]
                for o in STATIC + [(0, 0)]:
                    c, r, _ = sh.means(Y, *o)
                    rec["static_roi"][o][k], rec["static_ref"][o][k] = c, r
        nfr += N
        out.append(rec)
        el = time.perf_counter() - t_start
        print(f"  {kind} take {take} {rec['trial_no'] or i0}: {N} frames, 누적 {nfr} ({1000 * el / nfr:.1f} ms/frame)", flush=True)
    path = OUT / "cache" / f"{name}.pkl"
    path.parent.mkdir(exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"session": name, "cell_pixels": reg.cell_pixels.tolist(), "fixed": FIXED, "speeds": SPEEDS,
                     "static": STATIC, "segs": out}, f)
    print("저장", path, f"{time.perf_counter() - t_start:.0f}초")


if __name__ == "__main__":
    main()
