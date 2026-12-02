"""속도·재현 점검: 영상 프레임에서 cell_means(linear=True)를 다시 뽑아 frames.csv lc 값과 비교."""
import sys, time, json
from pathlib import Path
import numpy as np
import cv2

REC = Path(r"<local path>")
sys.path.insert(0, str(REC))
from roi_tools import Regions
from check_pilot import read_frames

s = Path(r"C:\shadow_data\20261028_1531_hallA_B")
meta = json.loads((s / "session.json").read_text(encoding="utf-8"))
reg = Regions.from_dict(meta["regions"])
cols = read_frames(s / "frames_2.csv")
cap = cv2.VideoCapture(str(s / "video_2_000.avi"))
start = 3000
cap.set(cv2.CAP_PROP_POS_FRAMES, start)
t0 = time.perf_counter()
diffs = []
td = 0; tc = 0
for i in range(start, start + 150):
    a = time.perf_counter()
    ok, fr = cap.read()
    b = time.perf_counter()
    lc, lr = reg.cell_means(fr, linear=True)
    c = time.perf_counter()
    td += b - a; tc += c - b
    orig_c = np.stack([np.array([cols[f"lc{k:02d}_{ch}"][i] for ch in "bgr"]) for k in range(16)])
    orig_r = np.array([cols[f"lref_{ch}"][i] for ch in "bgr"])
    diffs.append((np.abs(lc / orig_c - 1).max(), np.abs(lr / orig_r - 1).max()))
d = np.array(diffs)
print("decode ms/frame", 1000 * td / 150, "cell_means ms", 1000 * tc / 150)
print("max rel diff cells median/max", np.median(d[:, 0]), d[:, 0].max(), "ref", np.median(d[:, 1]), d[:, 1].max())
# 한 프레임 어긋나게 맞추면 더 나빠지는지(프레임 대응 확인)
cap.set(cv2.CAP_PROP_POS_FRAMES, start + 1)
ok, fr = cap.read()
lc, lr = reg.cell_means(fr, linear=True)
for j in (start, start + 1, start + 2):
    orig_c = np.stack([np.array([cols[f"lc{k:02d}_{ch}"][j] for ch in "bgr"]) for k in range(16)])
    print("video frame", start + 1, "vs csv row", j, np.abs(lc / orig_c - 1).mean())
print("video_frame col check", cols["video_frame"][start], cols["frame"][start])
