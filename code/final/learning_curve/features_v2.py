r"""features.py(저장소, 읽기 전용) 복사본 + F4 실험용 추가 출력. 원래 18개 특징은 한 글자도 바꾸지 않는다(같은 값인지 build_feats.py가 확인).

추가 출력(모두 인과적: 과거·현재 프레임만)
  ref_drop   기준영역(REF)이 자기 기준선보다 몇 어두운가(비율, σ로 나누지 않음)
  abs_drop   ROI 격자 평균의 '절대' 어두워짐 근사 = 1 - (1 - drop_mean)(1 - ref_drop)  (REF로 나누기 전 밝기 변화)
  sig_long   지난 120초 σ(격자 평균)의 25% 분위(15프레임마다 갱신, 150개 미만이면 지금 σ)
  lsig       log(σ / sig_long)   (σ가 평소보다 몇 배 부풀었나)
  z_long     drop_mean / sig_long ;  zabs_long = abs_drop / sig_long
"""
import sys
sys.dont_write_bytecode = True
from collections import deque
from pathlib import Path

import numpy as np

REPO = Path(r"<local path>")
sys.path.insert(0, str(REPO))
import features as F0   # noqa: E402

LUMA, DARK_K, WINDOW, RATE, FPS = F0.LUMA, F0.DARK_K, F0.WINDOW, F0.RATE, F0.FPS
EXTRA = ["ref_drop", "abs_drop", "sig_long", "lsig", "z_long", "zabs_long"]
FEATURES = F0.FEATURES + EXTRA
SIG_WIN, SIG_Q, SIG_STEP, SIG_MIN = 120.0, 25, 15, 150


class FeatureExtractorV2(F0.FeatureExtractor):
    def __init__(self, cell_pixels, **kw):
        super().__init__(cell_pixels, **kw)
        self.sig_hist = deque()     # (t, sigma_mean) 최근 SIG_WIN초
        self.sig_long = np.nan
        self.n_upd = 0

    def update(self, t, lref, lcells):
        # ---- 아래는 features.FeatureExtractor.update 그대로(추가 줄은 '# +' 표시) ----
        cells = np.asarray(lcells, float) @ LUMA
        ref = float(np.asarray(lref, float) @ LUMA)
        ratio = np.append(cells, self.w @ cells) / ref
        self.recent.append((t, ratio, ref))
        while self.recent[0][0] <= t - self.smooth:
            self.recent.popleft()
        sm = np.mean([r for _, r, _ in self.recent], 0)
        ref_sm = np.mean([r for _, _, r in self.recent])

        out = dict.fromkeys(FEATURES, np.nan)
        self.z_cells = None
        suspect = False
        if len(self.hist) >= self.min_hist:
            h = np.array(self.hist)
            base = h.mean(0)
            sigma = h.std(0, ddof=1) / base
            drop = 1 - sm / base
            z = drop / np.where(sigma > 0, sigma, np.nan)
            suspect = np.nanmax(np.abs(z)) > self.freeze_k
            zc = self.z_cells = z[:-1]
            out.update({"drop_mean": drop[-1], "drop_max": drop[:-1].max(), "z_mean": z[-1], "z_max": np.nanmax(zc),
                        "sigma_mean": sigma[-1], "sigma_cell": float(np.median(sigma[:-1])),
                        "z_raw": (1 - ratio[-1] / base[-1]) / sigma[-1] if sigma[-1] > 0 else np.nan})
            dark = np.clip(np.nan_to_num(zc), 0, None)
            if dark.sum() > 0:
                out["col_c"], out["row_c"] = dark @ self.col / dark.sum(), dark @ self.row / dark.sum()
            out["n_dark"] = int(np.sum(zc > DARK_K))
            out["spread"] = float(np.nanstd(zc))
            rh = np.array(self.ref_hist)
            rs = rh.std(ddof=1) / rh.mean()
            out["ref_z"] = (1 - ref_sm / rh.mean()) / rs if rs > 0 else np.nan
            self.past.append((t, out["z_mean"], out["z_max"]))
            while self.past[0][0] <= t - WINDOW:
                self.past.popleft()
            old = next(p for p in self.past if p[0] >= t - RATE)
            dt = t - old[0]
            if dt > 0:
                out["rate_mean"], out["rate_max"] = (out["z_mean"] - old[1]) / dt, (out["z_max"] - old[2]) / dt
            zs = np.array([p[1] for p in self.past])
            out["dur_mean"] = np.sum(zs > DARK_K) / FPS
            out["peak_mean"] = np.nanmax(zs)
            # + 추가 출력
            s_now = sigma[-1]
            self.sig_hist.append((t, s_now))                                            # +
            while self.sig_hist[0][0] <= t - SIG_WIN:                                   # +
                self.sig_hist.popleft()                                                 # +
            if self.n_upd % SIG_STEP == 0 or not np.isfinite(self.sig_long):            # +
                if len(self.sig_hist) >= SIG_MIN:                                       # +
                    self.sig_long = float(np.percentile([v for _, v in self.sig_hist], SIG_Q))  # +
                else:                                                                   # +
                    self.sig_long = np.nan                                              # +
            self.n_upd += 1                                                             # +
            sl = self.sig_long if np.isfinite(self.sig_long) else s_now                 # +
            rd = 1 - ref_sm / rh.mean()                                                 # +
            ad = 1 - (1 - drop[-1]) * (1 - rd)                                          # +
            out.update({"ref_drop": rd, "abs_drop": ad, "sig_long": sl,                # +
                        "lsig": np.log(s_now / sl) if (s_now > 0 and sl > 0) else 0.0,  # +
                        "z_long": drop[-1] / sl if sl > 0 else np.nan,                  # +
                        "zabs_long": ad / sl if sl > 0 else np.nan})                    # +

        frozen = False
        if not suspect:
            self.suspect_since = None
        elif self.suspect_since is None:
            self.suspect_since, frozen = t, True
        elif t - self.suspect_since <= self.max_freeze:
            frozen = True
        elif not self.forcing:
            self.forced += 1
        self.forcing = suspect and not frozen
        if not frozen:
            self.hist.append(sm)
            self.ref_hist.append(ref_sm)
        out["frozen"] = frozen
        out["frozen_s"] = t - self.suspect_since if self.suspect_since is not None else 0.0
        return out


def rows_to_arrays(rows):
    return {k: np.array([r[k] for r in rows], np.float32) for k in FEATURES}


def run(t, lref, lcells, cell_pixels):
    fx = FeatureExtractorV2(cell_pixels)
    rows = [fx.update(t[i], lref[i], lcells[i]) for i in range(len(t))]
    return rows_to_arrays(rows), fx
