r"""인과적 특징 추출 (CLAUDE.md 6-3). 프레임 하나를 받아 특징 몇 개를 낸다.

녹화 파일(frames.csv)과 카메라에서 같은 코드를 쓴다.
  카메라:  lcells, lref = regions.cell_means(frame, linear=True); f = fx.update(t, lref, lcells)
  녹화:    t, lref, lcells = from_frames(read_frames(path), n_cells); 프레임마다 fx.update(...)

처리 순서(과거·현재 프레임만 쓴다)
  1) 선형화: 녹화기가 이미 역감마 2.2로 선형화한 칸 평균(lc, lref)을 쓴다. B/G/R은 밝기 가중으로 합친다.
  2) 칸 밝기 / 기준영역 밝기: 전체 조명 변화를 지운다. 격자 평균은 칸 픽셀 수 가중.
  3) 평활화: 과거 0.2초 이동평균.
  4) 기준선: 의심 아닌 최근 프레임 5초어치(30 fps면 150개)의 평균. 노이즈 σ = 그 값들의 상대 표준편차.
     의심 = 격자 평균이나 어느 칸이든 기준선과 FREEZE_K σ 넘게 다름(어두워지든 밝아지든) -> 기준선·σ 갱신을 멈춘다.
     천천히 다가오는 그림자를 기준선이 따라가 삼키지 않게 하려는 것이다. 밝아지는 쪽도 멈추는 이유:
     사람이 화면에 들어오면 옷 때문에 칸이 밝아지기도 하는데, 그 값이 기준선에 섞이면 사람이 나간 뒤 바닥이
     "어두워진 것"처럼 보인다(1단계 점검에서 발견).
     의심이 MAX_FREEZE초 넘게 이어지면(조명이 바뀐 경우 등) 다시 갱신해서 새 밝기를 기준선으로 받아들인다.
  5) 특징: drop = 기준선보다 몇 어두운가(비율, 0.01 = 1%; 격자 평균, 가장 많이 떨어진 칸), z = drop / σ.
  6) M1용 특징(6-3, 지금까지 낸 값의 최근 1초만 쓴다):
     rate      격자 평균·가장 어두운 칸 z가 최근 RATE초 동안 초당 얼마나 올랐나
     dur       최근 1초 중 격자 평균 z가 DARK_K를 넘은 시간(초), peak = 최근 1초 격자 평균 z의 최대
     location  어두워진 칸의 무게중심(열 0 = 왼쪽 = 모퉁이 쪽, 행 0 = 카메라 쪽), DARK_K를 넘은 칸 수
     국소성    칸 z의 표준편차(칸 사이 편차), 기준영역 자체가 자기 기준선보다 몇 어두운가(ref_z, 조명이 통째로 바뀌면 커짐)
     frozen_s  기준선 갱신을 멈춘 지 몇 초
기준선이 WARMUP초어치 쌓이기 전(녹화 시작 직후)에는 특징이 NaN이다.
"""
from collections import deque

import numpy as np

SMOOTH = 0.2        # 과거 이동평균(초), 6-3: 0.2초 이하
BASE = 5.0          # 기준선 창(초)
FREEZE_K = 3.0      # 이만큼(σ) 어두우면 의심 -> 기준선 갱신 정지 [Claude 판단]
MAX_FREEZE = 10.0   # 의심이 이보다 오래 가면 다시 갱신(초) [Claude 판단]
WARMUP = 2.0        # 기준선이 이만큼 쌓여야 특징을 낸다(초)
FPS = 30            # 기준선 창을 프레임 수로 바꿀 때만 쓴다
WINDOW = 1.0        # 6-3: M1 특징의 최근 창(초)
RATE = 0.3          # 6-3: 기울기를 재는 시간(초)
DARK_K = 3.0        # dur·칸 수를 셀 때 "어두워짐" 기준(σ) [Claude 판단: 기준선 멈춤 기준과 같게]
LUMA = np.array([0.114, 0.587, 0.299])  # B, G, R (check_pilot.luma와 같음)

FEATURES = ["drop_mean", "drop_max", "z_mean", "z_max", "sigma_mean", "sigma_cell", "frozen",
            "rate_mean", "rate_max", "dur_mean", "peak_mean", "n_dark", "col_c", "row_c", "spread", "ref_z", "frozen_s",
            "z_raw"]   # z_raw = 평활 전 격자 평균 z(경보 지연 Y를 잴 때 "원신호"로만 쓴다, 6-6)


def from_frames(cols, n_cells):
    """read_frames 결과 -> (t, lref (N,3), lcells (N,n_cells,3)). 열 순서는 B, G, R."""
    lref = np.stack([cols[f"lref_{ch}"] for ch in "bgr"], 1)
    lcells = np.stack([np.stack([cols[f"lc{c:02d}_{ch}"] for ch in "bgr"], 1) for c in range(n_cells)], 1)
    return cols["t_perf"], lref, lcells


class FeatureExtractor:
    """녹화(take) 하나마다 새로 만든다. update()를 프레임 순서대로 부른다."""

    def __init__(self, cell_pixels, smooth=SMOOTH, base=BASE, freeze_k=FREEZE_K,
                 max_freeze=MAX_FREEZE, warmup=WARMUP, fps=FPS, cols=4):
        self.w = np.asarray(cell_pixels, float) / np.sum(cell_pixels)
        self.smooth, self.freeze_k, self.max_freeze = smooth, freeze_k, max_freeze
        self.min_hist = round(warmup * fps)
        n = len(cell_pixels)
        self.col, self.row = np.arange(n) % cols, np.arange(n) // cols   # roi_tools: 칸 번호 = 행 x cols + 열
        self.recent = deque()                       # (t, 비율 벡터, 기준영역 밝기) 최근 SMOOTH초
        self.hist = deque(maxlen=round(base * fps))  # 평활 비율 벡터, 의심 아닌 프레임만
        self.ref_hist = deque(maxlen=round(base * fps))  # 평활 기준영역 밝기(같은 프레임만)
        self.past = deque()                         # (t, 격자 평균 z, 가장 어두운 칸 z) 최근 WINDOW초
        self.suspect_since = None
        self.forcing = False
        self.forced = 0                             # MAX_FREEZE로 다시 갱신한 횟수

    def update(self, t, lref, lcells):
        cells = np.asarray(lcells, float) @ LUMA
        ref = float(np.asarray(lref, float) @ LUMA)
        ratio = np.append(cells, self.w @ cells) / ref   # 칸들 + 격자 평균(마지막)
        self.recent.append((t, ratio, ref))
        while self.recent[0][0] <= t - self.smooth:
            self.recent.popleft()
        sm = np.mean([r for _, r, _ in self.recent], 0)
        ref_sm = np.mean([r for _, _, r in self.recent])

        out = dict.fromkeys(FEATURES, np.nan)
        self.z_cells = None                         # 칸별 z(화면 표시용)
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
            old = next(p for p in self.past if p[0] >= t - RATE)   # 최근 RATE초 안에서 가장 오래된 값
            dt = t - old[0]
            if dt > 0:
                out["rate_mean"], out["rate_max"] = (out["z_mean"] - old[1]) / dt, (out["z_max"] - old[2]) / dt
            zs = np.array([p[1] for p in self.past])
            out["dur_mean"] = np.sum(zs > DARK_K) / FPS
            out["peak_mean"] = np.nanmax(zs)

        frozen = False
        if not suspect:
            self.suspect_since = None
        elif self.suspect_since is None:
            self.suspect_since, frozen = t, True
        elif t - self.suspect_since <= self.max_freeze:
            frozen = True
        elif not self.forcing:                      # 의심이 MAX_FREEZE를 넘김 -> 지금 밝기를 받아들이기 시작
            self.forced += 1
        self.forcing = suspect and not frozen
        if not frozen:
            self.hist.append(sm)
            self.ref_hist.append(ref_sm)
        out["frozen"] = frozen
        out["frozen_s"] = t - self.suspect_since if self.suspect_since is not None else 0.0
        return out


RUN = 3             # 6-4: 점수가 3프레임 연속 기준을 넘으면 경보
REFRACTORY = 3.0    # 6-4: 경보 뒤 3초 동안 재경보 금지


class Alarm:
    """경보 규칙(세 방법 공통, CLAUDE.md 6-4). update()는 경보가 울리는 프레임에서만 True.
    M0 = 이 규칙을 z(기준선보다 어두운 정도 ÷ 최근 노이즈)와 k에 쓴 것."""

    def __init__(self, k, run=RUN, refractory=REFRACTORY):
        self.k, self.run, self.refractory = k, run, refractory
        self.count, self.last = 0, -np.inf

    def update(self, t, score):
        self.count = self.count + 1 if score > self.k else 0   # NaN(기준선 쌓는 중)은 넘지 않은 것으로
        if self.count >= self.run and t - self.last >= self.refractory:
            self.last = t
            return True
        return False


def alarm_indices(t, score, k, run=RUN, refractory=REFRACTORY):
    """Alarm을 녹화 하나에 통째로 쓴 것과 같은 결과(경보가 울린 프레임 번호)를 빠르게 낸다. 평가에서 k를 여러 개 볼 때 쓴다."""
    above = np.asarray(score) > k
    idx = np.flatnonzero(above)
    if len(idx) == 0:
        return idx
    # 연속 구간마다 run번째 프레임부터 경보 후보
    starts = np.r_[True, np.diff(idx) > 1]
    seg = np.cumsum(starts) - 1
    pos = np.arange(len(idx)) - np.flatnonzero(starts)[seg]
    cand = idx[pos >= run - 1]
    tc = np.asarray(t)[cand]
    out, i = [], 0
    while i < len(cand):                            # 다음 경보 = 재경보 금지가 끝난 뒤 첫 후보
        out.append(cand[i])
        i = int(np.searchsorted(tc, tc[i] + refractory, side="left"))
    return np.array(out, int)


def run(t, lref, lcells, cell_pixels, **params):
    """녹화 하나를 처음부터 재생하며 특징을 낸다. 반환: 특징 이름 -> 배열(프레임 수), 그리고 extractor."""
    fx = FeatureExtractor(cell_pixels, **params)
    rows = [fx.update(t[i], lref[i], lcells[i]) for i in range(len(t))]
    return {k: np.array([r[k] for r in rows], float) for k in FEATURES}, fx
