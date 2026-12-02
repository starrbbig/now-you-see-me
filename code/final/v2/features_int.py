r"""통합 특징 추출기 v2 (11/21). 저장소 recorder/features.py의 FeatureExtractor를 복사해 F1·F2·F3에서 효과가 확인된 것만 합쳤다.
저장소 파일은 고치지 않는다. 옵션을 다 끄면 저장소 features.run과 같은 값을 낸다(check_int.py로 확인).

refhold  (F2 b8)  기준영역(REF)이 자기 5초 기준(중앙값·MAD)에서 REF_K σ 넘게 벗어났는데 화면 전체 밝기(선형화)의 로그 변화가
                  REF 로그 변화의 1/ALONE 미만이면 'REF만 변함'(보이는 쪽 사람 그림자 등) -> 그동안 마지막 정상 REF 기준값으로 나눈다.
                  놓음: REF가 EXIT_K σ 안으로 돌아옴, 또는 화면 전체가 REF 변화의 EXIT_ALONE배 넘게 변함, 또는 MAX_HOLD초.
                  update(..., glob=화면 전체 평균 밝기를 (b/255)^2.2로 선형화한 값)이 필요하다(없으면 이 옵션은 꺼진 것과 같다).
hold     (F3 a2)  의심이 MAX_FREEZE를 넘었을 때 '숨은 사람 그림자처럼 보이는 변화'면 강제 갱신 대신 기준선을 붙잡는다(최대 MAX_LOCAL초).
                  조건: 조명 아님(|REF 변화| <= GLOB_REF), 격자 평균이 어두워짐, 가장 어두운 칸 >= SMALL_ABS, 3σ 넘게 밝아진 칸 <= NNEG_MAX,
                  가장 크게 바뀐 칸 < CAP, 어두운 무게중심 열 < COL_MAX(모퉁이 쪽). 조건이 BAD_T초 넘게 깨지면 지금처럼 강제 갱신.
                  붙잡는 동안 출력 hold = 1(경보 규칙 M2+H가 씀).
revert   (F1 bB)  강제 갱신이 시작될 때, 멈춘 동안 칸 최대 |drop|가 ARM_BIG 이상이었으면(큰 일시 변화) 멈추기 직전의 깨끗한 기준선 창을
                  저장해 둔다(무장). 무장 중 현재 프레임이 저장본과 맞으면(격자 평균 |d| < REV_DM, 모든 칸 |d| < REV_DC가 REV_N프레임 연속)
                  기준선 창을 저장본으로 되돌린다(지나간 사람이 섞인 기준선·부푼 σ를 버림). 강제 갱신이 끝나고 BASE초 안에 안 맞으면 무장 해제.
모두 과거·현재 프레임만 쓴다(인과적, CLAUDE.md 6-3).
"""
from collections import deque
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2] / "recorder"   # 저장소 recorder/ (final/v2/에서 두 단계 위)
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
import features as F   # noqa: E402

FEATURES = F.FEATURES + ["hold", "held", "armed"]
# F2 b8
REF_K, ALONE, EXIT_K, EXIT_ALONE, MAX_HOLD = 3.0, 3.0, 1.5, 0.7, 30.0
# F3 a2
GLOB_REF, SMALL_ABS, CAP, COL_MAX, NNEG_MAX, BAD_T, MAX_LOCAL = 0.02, 0.003, 0.10, 1.6, 2, 0.5, 60.0
# F1 bB
ARM_BIG, REV_DM, REV_DC, REV_N = 0.05, 0.0025, 0.006, 6


class FeatureExtractorInt:
    def __init__(self, cell_pixels, refhold=False, hold=False, revert=False,
                 ref_k=REF_K, alone=ALONE, exit_k=EXIT_K, exit_alone=EXIT_ALONE, max_hold=MAX_HOLD,
                 glob_ref=GLOB_REF, small_abs=SMALL_ABS, cap=CAP, col_max=COL_MAX, nneg_max=NNEG_MAX, bad_t=BAD_T, max_local=MAX_LOCAL,
                 arm_big=ARM_BIG, rev_dm=REV_DM, rev_dc=REV_DC, rev_n=REV_N,
                 smooth=F.SMOOTH, base=F.BASE, freeze_k=F.FREEZE_K, max_freeze=F.MAX_FREEZE, warmup=F.WARMUP, fps=F.FPS, cols=4):
        self.w = np.asarray(cell_pixels, float) / np.sum(cell_pixels)
        self.smooth, self.freeze_k, self.max_freeze, self.base_s = smooth, freeze_k, max_freeze, base
        self.min_hist = round(warmup * fps)
        n = len(cell_pixels)
        self.col, self.row = np.arange(n) % cols, np.arange(n) // cols
        self.maxlen = round(base * fps)
        self.recent = deque()
        self.hist = deque(maxlen=self.maxlen)
        self.ref_hist = deque(maxlen=self.maxlen)
        self.past = deque()
        self.suspect_since = None
        self.forcing = False
        self.forced = 0
        self._dirty, self._stats = True, None
        # 옵션
        self.o_refhold, self.o_hold, self.o_revert = refhold, hold, revert
        # b8
        self.ref_k, self.alone, self.exit_k, self.exit_alone, self.max_hold = ref_k, alone, exit_k, exit_alone, max_hold
        self.rrec = deque()
        self.rh = deque(maxlen=self.maxlen)
        self.gh = deque(maxlen=self.maxlen)
        self.ref_hold_since = None
        self.n_held = 0
        # a2
        self.glob_ref, self.small_abs, self.cap, self.col_max = glob_ref, small_abs, cap, col_max
        self.nneg_max, self.bad_t, self.max_local = nneg_max, bad_t, max_local
        self._forced_started = False
        self._holding = False
        self._bad_since = None
        self.holds = 0
        # bB
        self.arm_big, self.rev_dm, self.rev_dc, self.rev_n = arm_big, rev_dm, rev_dc, rev_n
        self.peak = 0.0
        self.armed = False
        self.armed_until = np.inf
        self.saved = None
        self.rev_cnt = 0
        self.n_revert = 0

    # ---------------- F2 b8: 나누는 기준 ----------------
    def _ref(self, t, r, g):
        self.rrec.append((t, r, g))
        while self.rrec[0][0] <= t - self.smooth:
            self.rrec.popleft()
        r_sm = sum(x[1] for x in self.rrec) / len(self.rrec)
        g_sm = sum(x[2] for x in self.rrec) / len(self.rrec)
        if len(self.rh) >= self.min_hist:
            rh = np.fromiter(self.rh, float, len(self.rh))
            rb = float(np.median(rh))
            sr = max(1.4826 * float(np.median(np.abs(rh - rb))) / rb, 1e-5)
            gb = float(np.median(np.fromiter(self.gh, float, len(self.gh))))
            dr, dg = np.log(rb / r_sm), np.log(gb / g_sm)
            if self.ref_hold_since is None:
                alone = abs(dr) > self.ref_k * sr and abs(dg) * self.alone < abs(dr)
            else:
                alone = abs(dr) > self.exit_k * sr and abs(dg) <= self.exit_alone * abs(dr)
            hold = False
            if alone:
                if self.ref_hold_since is None:
                    self.ref_hold_since = t
                hold = t - self.ref_hold_since <= self.max_hold
            else:
                self.ref_hold_since = None
            if hold:
                self.n_held += 1
                return rb, True
        self.rh.append(r_sm)
        self.gh.append(g_sm)
        return r, False

    def _base_stats(self):
        if self._dirty:
            h = np.array(self.hist)
            b = h.mean(0)
            s = h.std(0, ddof=1) / b
            rh = np.array(self.ref_hist)
            rm = rh.mean()
            self._stats = (b, s, rm, rh.std(ddof=1) / rm)
            self._dirty = False
        return self._stats

    def update(self, t, lref, lcells, glob=None):
        cells = np.asarray(lcells, float) @ F.LUMA
        r = float(np.asarray(lref, float) @ F.LUMA)
        held = False
        if self.o_refhold and glob is not None:
            ref, held = self._ref(t, r, float(glob))
        else:
            ref = r
        ratio = np.append(cells, self.w @ cells) / ref
        self.recent.append((t, ratio, ref))
        while self.recent[0][0] <= t - self.smooth:
            self.recent.popleft()
        sm = np.mean([x for _, x, _ in self.recent], 0)
        ref_sm = np.mean([x for _, _, x in self.recent])

        out = dict.fromkeys(FEATURES, np.nan)
        self.z_cells = None
        suspect = False
        shadow_like = False
        do_revert = False
        if len(self.hist) >= self.min_hist:
            base, sigma, rmean, rs = self._base_stats()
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
            out["n_dark"] = int(np.sum(zc > F.DARK_K))
            out["spread"] = float(np.nanstd(zc))
            out["ref_z"] = (1 - ref_sm / rmean) / rs if rs > 0 else np.nan
            self.past.append((t, out["z_mean"], out["z_max"]))
            while self.past[0][0] <= t - F.WINDOW:
                self.past.popleft()
            old = next(p for p in self.past if p[0] >= t - F.RATE)
            dt = t - old[0]
            if dt > 0:
                out["rate_mean"], out["rate_max"] = (out["z_mean"] - old[1]) / dt, (out["z_max"] - old[2]) / dt
            zs = np.array([p[1] for p in self.past])
            out["dur_mean"] = np.sum(zs > F.DARK_K) / F.FPS
            out["peak_mean"] = np.nanmax(zs)
            maxabs = float(np.max(np.abs(drop[:-1])))
            # F1: 멈춘 동안 가장 큰 칸 변화
            if self.o_revert and (suspect or self.suspect_since is not None):
                self.peak = max(self.peak, maxabs)
            # F1: 무장 중이면 저장한 깨끗한 기준선과 비교
            if self.o_revert and self.armed:
                d_s = 1 - sm / self.saved[2]
                ok = abs(d_s[-1]) < self.rev_dm and np.abs(d_s[:-1]).max() < self.rev_dc
                self.rev_cnt = self.rev_cnt + 1 if ok else 0
                do_revert = self.rev_cnt >= self.rev_n
            # F3 a2: 서 있는 그림자처럼 보이는가
            if self.o_hold:
                ref_dev = 1 - ref_sm / rmean
                n_neg = int(np.sum(zc < -self.freeze_k))
                cc = out["col_c"]
                ok = (abs(ref_dev) <= self.glob_ref and drop[-1] > 0 and out["drop_max"] >= self.small_abs
                      and n_neg <= self.nneg_max and maxabs < self.cap and np.isfinite(cc) and cc < self.col_max)
                if ok:
                    self._bad_since = None
                elif self._bad_since is None:
                    self._bad_since = t
                shadow_like = ok or t - self._bad_since < self.bad_t

        frozen = hold_now = False
        was_forcing = self.forcing
        if not suspect:
            self.suspect_since = None
            self.peak = 0.0
        elif self.suspect_since is None:
            self.suspect_since, frozen = t, True
        elif t - self.suspect_since <= self.max_freeze:
            frozen = True
        elif self.o_hold and shadow_like and t - self.suspect_since <= self.max_local and not self._forced_started:
            frozen = hold_now = True
            if not self._holding:
                self.holds += 1
        elif not self._forced_started:
            self._forced_started = True
            self.forced += 1
            if self.o_revert and not self.armed and self.peak >= self.arm_big:
                b, s, rm, rs_ = self._base_stats()     # 멈춘 동안 기준선 창은 안 바뀜 = 멈추기 직전의 깨끗한 창
                self.saved = (list(self.hist), list(self.ref_hist), b.copy())
                self.armed, self.armed_until, self.rev_cnt = True, np.inf, 0
        self._holding = hold_now
        if not suspect:
            self._forced_started = False
        self.forcing = suspect and not frozen
        if was_forcing and not self.forcing and self.armed:
            self.armed_until = t + self.base_s
        if not frozen:
            self.hist.append(sm)
            self.ref_hist.append(ref_sm)
            self._dirty = True
        out["frozen"] = frozen
        out["frozen_s"] = t - self.suspect_since if self.suspect_since is not None else 0.0
        out["hold"] = float(hold_now)
        out["held"] = float(held)
        out["armed"] = float(self.armed)
        if do_revert:
            self.hist = deque(self.saved[0], maxlen=self.maxlen)
            self.ref_hist = deque(self.saved[1], maxlen=self.maxlen)
            self._dirty = True
            self.n_revert += 1
            self.armed, self.saved, self.rev_cnt = False, None, 0
            self.suspect_since, self.forcing, self._forced_started = None, False, False
            self._holding = False          # peak는 F1처럼 그대로 둔다(다음 프레임이 의심 아니면 0으로)
        elif self.armed and not self.forcing and t > self.armed_until:
            self.armed, self.saved = False, None
        return out


def run(t, lref, lcells, cell_pixels, glob=None, **params):
    fx = FeatureExtractorInt(cell_pixels, **params)
    rows = [fx.update(t[i], lref[i], lcells[i], None if glob is None else glob[i]) for i in range(len(t))]
    return {k: np.array([r[k] for r in rows], float) for k in FEATURES}, fx
