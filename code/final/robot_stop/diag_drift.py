"""흘림에서 왜 탐지가 사라지나: σ(격자 평균)와 첫 노출 0.5초 전 drop, 3초 안 최대 z. cache/*.pkl의 F0_0·DY·DX 변형."""
import pickle
import numpy as np
from common import OUT, SESSIONS
from features import FeatureExtractor, FEATURES
from analyze import feats_from_luma

VARS = ["F0_0", "DY0.5", "DY1", "DY2", "DY10", "DX0.5", "DX2"]
out = {v: [] for v in VARS}
fa_sign = {v: [] for v in VARS}
for n in SESSIONS:
    d = pickle.load(open(OUT / "cache" / f"{n}.pkl", "rb"))
    for sg in d["segs"]:
        if sg["kind"] != "trial":
            continue
        t, fe = sg["t"], sg["fe"]
        for v in VARS:
            f = feats_from_luma(t, sg["roi"][v], sg["ref"][v], d["cell_pixels"])
            j = int(np.searchsorted(t, fe - 0.5))
            pre = (t >= fe - 3) & (t < fe)
            wait = (t > t[0] + 5) & (t < sg["start"])
            out[v].append((f["sigma_mean"][j], f["drop_mean"][j], np.nanmax(f["z_mean"][pre]),
                           np.nanmedian(f["z_mean"][wait]), np.mean(f["frozen"][wait] == 1)))
for v in VARS:
    a = np.array(out[v])
    print(f"{v:6s} σ중앙 {100 * np.median(a[:, 0]):.3f}%  drop(-0.5s) {100 * np.median(a[:, 1]):+.2f}%  "
          f"최대z(3s) 중앙 {np.median(a[:, 2]):6.1f}  대기 z 중앙 {np.median(a[:, 3]):+6.2f}  대기 중 기준선 멈춤 비율 {100 * np.median(a[:, 4]):.0f}%")
