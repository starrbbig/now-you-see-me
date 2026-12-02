"""Exp1: 카메라(=ROI)가 몇 px 어긋나면 격자 평균 밝기 비율이 몇 % 변하나. 읽기 전용, 결과는 stdout.
빈 장면 90프레임(3초)을 선형화해 평균한 그림을 subpixel 평행이동(cv2.warpAffine)하고, 저장된 ROI·기준영역으로 비율을 다시 잰다.
"""
import csv, json, sys
from pathlib import Path
import numpy as np
import cv2

sys.dont_write_bytecode = True
sys.path.insert(0, r"<local path>")
import roi_tools  # noqa: E402

LUMA = np.array([0.114, 0.587, 0.299], np.float32)
LUT = ((np.arange(256) / 255.0) ** 2.2).astype(np.float32)
ROOT = Path(r"C:\shadow_data")
CASES = [("20261028_1531_hallA_B", "2", 15.0), ("20261029_1025_hallA_B", "2", 30.0), ("20261029_1300_hallA_BL", "2", 15.0)]
SHIFTS = [0.1, 0.25, 0.5, 1, 2, 3, 5, 10]


def frame_index(path):
    files, vf, t = [], [], []
    with open(path, newline="", encoding="utf-8-sig") as f:
        r = csv.reader(f); h = next(r)
        a, b, c = h.index("video_file"), h.index("video_frame"), h.index("t_perf")
        for row in r:
            if row:
                files.append(row[a]); vf.append(int(row[b])); t.append(float(row[c]))
    return files, np.array(vf), np.array(t)


def busy_mask(session, take, n):
    busy = np.zeros(n, bool)
    p = session / "people.csv"
    if p.exists():
        with open(p, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r["take"] == take:
                    busy[int(r["start_frame"]):int(r["end_frame"]) + 1] = True
    return busy


class Masks:
    def __init__(self, reg):
        lab = np.full(reg.frame_size[::-1], -1, np.int32).ravel()
        lab[reg._idx] = reg._cell_of
        self.lab = lab
        self.idx, self.cell = reg._idx, reg._cell_of
        self.px = reg.cell_pixels.astype(float)
        self.ref = reg._ref_slice
        self.n = reg.n_cells

    def ratios(self, Y):
        v = Y.ravel()[self.idx].astype(np.float64)
        cells = np.bincount(self.cell, weights=v, minlength=self.n) / self.px
        grid = (cells * self.px).sum() / self.px.sum()
        ref = float(Y[self.ref].mean())
        return grid / ref, cells / ref


def shift(Y, dx, dy):
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(Y, M, (Y.shape[1], Y.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def main():
    for name, take, t_from in CASES:
        s = ROOT / name
        meta = json.loads((s / "session.json").read_text(encoding="utf-8"))
        tk = next(x for x in meta["takes"] if str(x["take"]) == take)
        files, vf, t = frame_index(s / tk["frames_csv"])
        busy = busy_mask(s, take, len(t))
        i0 = int(np.searchsorted(t, t[0] + t_from))
        idx = [i for i in range(i0, i0 + 400) if not busy[i]][:90]
        reg = roi_tools.Regions.from_dict(meta["regions"])
        m = Masks(reg)
        cap, cur, acc, per = None, None, None, []
        for i in idx:
            if files[i] != cur:
                cap = cv2.VideoCapture(str(s / files[i])); cur = files[i]
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(vf[i]))
            elif int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != int(vf[i]):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(vf[i]))
            ok, img = cap.read()
            Y = (LUT[img] @ LUMA).astype(np.float32)
            acc = Y.astype(np.float64) if acc is None else acc + Y
            per.append(m.ratios(Y)[0])
        Yavg = (acc / len(idx)).astype(np.float32)
        g0, c0 = m.ratios(Yavg)
        per = np.array(per)
        sm = np.convolve(per, np.ones(6) / 6, "valid")
        print(f"\n== {name} take {take}, {len(idx)} frames from {t[idx[0]] - t[0]:.1f}s (MJPG 재압축 영상 기준)")
        print(f"  프레임별 격자비율 상대 표준편차 {100 * per.std() / per.mean():.4f}% , 0.2s 평활 {100 * sm.std() / sm.mean():.4f}%")
        ys = reg.roi_points[:, 1]; xs = reg.roi_points[:, 0]
        print(f"  ROI 화면 크기: 가로 {xs.max() - xs.min():.0f}px x 세로 {ys.max() - ys.min():.0f}px, 칸 픽셀 {m.px.min():.0f}~{m.px.max():.0f}")
        print("  shift(px)   dx: 격자%  칸최대%   |  dy: 격자%  칸최대%   | 대각 격자%")
        for d in SHIFTS:
            out = []
            for (ux, uy) in [(1, 0), (0, 1), (0.7071, 0.7071)]:
                vals_g, vals_c = [], []
                for sg in (1, -1):
                    g, c = m.ratios(shift(Yavg, sg * d * ux, sg * d * uy))
                    vals_g.append(abs(g / g0 - 1)); vals_c.append(np.max(np.abs(c / c0 - 1)))
                out.append((100 * np.mean(vals_g), 100 * np.mean(vals_c)))
            print(f"  {d:6.2f}      {out[0][0]:6.3f}  {out[0][1]:6.3f}   |   {out[1][0]:6.3f}  {out[1][1]:6.3f}   |  {out[2][0]:6.3f}")
        # 320 폭(D-Racer 해상도 근사): 1/4 축소
        Ys = cv2.resize(Yavg, (320, 180), interpolation=cv2.INTER_AREA)
        d = dict(meta["regions"])
        d = {**d, "frame_size": [320, 180], "roi_points": (np.asarray(d["roi_points"], float) / 4).tolist(),
             "reference_rect": [int(round(v / 4)) for v in d["reference_rect"]],
             "entry_rect": [int(round(v / 4)) for v in d["entry_rect"]] if d.get("entry_rect") else None}
        try:
            regs = roi_tools.Regions.from_dict(d)
            ms = Masks(regs)
            gs0, _ = ms.ratios(Ys)
            res = []
            for dd in (0.25, 0.5, 1, 2):
                v = np.mean([abs(ms.ratios(shift(Ys, sg * dd, 0))[0] / gs0 - 1) for sg in (1, -1)] +
                            [abs(ms.ratios(shift(Ys, 0, sg * dd))[0] / gs0 - 1) for sg in (1, -1)])
                res.append(f"{dd}px {100 * v:.3f}%")
            print(f"  [320x180 축소, ROI 칸 픽셀 {ms.px.min():.0f}~{ms.px.max():.0f}] 격자% (dx,dy 평균): " + ", ".join(res))
        except Exception as e:
            print("  320 축소 실패:", e)
        # 시야 아래(가까운 바닥) ~ ROI까지 바닥 밝기 변화: 기준영역 가로 범위의 세로 띠, 행별 평균
        x0, y0, rw, rh = reg.reference_rect
        band = Yavg[:, x0:x0 + rw]
        rows = np.arange(400, 715, 15)
        prof = [band[r:r + 15].mean() for r in rows]
        print("  [바닥 띠 행별 선형 밝기, 기준영역 열] " + " ".join(f"y{r}:{p:.4f}" for r, p in zip(rows, prof)))


if __name__ == "__main__":
    main()
