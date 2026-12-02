r"""v2dir = 잠근 v2(v2nb8) + 방향 특징 3개(12/2, 영재 요청, 사후: hallD 오경보를 본 뒤 정함). N1·N2(오경보 촬영) 결과를 보기 전에 이 파일을 커밋한다.
    python run_v2dir.py      (결과: out\v2dir\, 특징 캐시 cache\feat_v2dir.pkl)

왜: CLAUDE.md 6-3의 특징 목록에 "어느 쪽 칸이 먼저 떨어졌나"가 있었지만 11/1 구현(features.py)에서 지금 어두운 곳의 무게중심(col_c, row_c)으로
단순화되어 시간에 따른 방향이 빠졌다. 다가오는 그림자(모퉁이 쪽에서 시작해 번짐)와 멀어지는·남은 그림자를 가르는 정보라 더한다.

더하는 특징(모두 인과적, 과거·현재 프레임만. 0번 열 = 모퉁이 쪽, 격자를 모퉁이 쪽부터 찍는 규칙 5-1 덕분에 장소와 무관):
  dir_dcol     어두운 곳 무게중심 열(col_c)의 최근 1초 변화(지금 − 1초 전). 어두운 칸이 없으면 col_c 대신 가운데 1.5.
  dir_rate_cf  최근 0.3초(F.RATE) 동안 모퉁이 쪽 열(0번) 칸 평균 z의 증가율 − 반대쪽 끝 열 칸 평균 z의 증가율(초당).
  dir_first    최근 2초 안에 z가 F.DARK_K(3)를 넘기 시작한 칸들 중 가장 먼저 넘은 칸의 열(0~3). 그런 칸이 없으면 1.5.
나머지는 v2와 한 줄도 다르지 않다: 특징 추출기 설정(hold, revert), 랜덤포레스트, 라벨, 기준 고르는 규칙(중첩 교차검증, 평상시 12/h),
M2H 쌍 고르기, 합성 시험. 잠근 features_int.py·run_int.py·m1.py는 고치지 않고, 소스를 읽어 바꾼 사본을 메모리에서 쓴다(run_v4.py와 같은 방식).
처음 보는 데이터는 이 스크립트에서 읽지 않는다.
"""
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIR_INPUTS = ["dir_dcol", "dir_rate_cf", "dir_first"]

fsrc = (HERE / "features_int.py").read_text(encoding="utf-8")
DIR_CODE = '''            out["peak_mean"] = np.nanmax(zs)
            # ---- run_v2dir: 방향 특징(인과적) ----
            if not hasattr(self, "_dirq"):
                self._dirq = deque()
                self._above = np.full(len(zc), np.nan)
            _cc = out["col_c"] if out["col_c"] == out["col_c"] else 1.5
            _z0 = float(np.nan_to_num(np.nanmean(np.where(self.col == 0, zc, np.nan))))
            _zf = float(np.nan_to_num(np.nanmean(np.where(self.col == self.col.max(), zc, np.nan))))
            self._dirq.append((t, _cc, _z0, _zf))
            while self._dirq[0][0] < t - 1.0:
                self._dirq.popleft()
            out["dir_dcol"] = _cc - self._dirq[0][1]
            _o = next(p for p in self._dirq if p[0] >= t - F.RATE)
            _dt = t - _o[0]
            out["dir_rate_cf"] = ((_z0 - _o[2]) - (_zf - _o[3])) / _dt if _dt > 0 else 0.0
            _up = np.nan_to_num(zc, nan=-np.inf) > F.DARK_K
            self._above = np.where(_up, np.where(np.isnan(self._above), t, self._above), np.nan)
            _rec = _up & (self._above >= t - 2.0)
            out["dir_first"] = float(self.col[_rec][np.argmin(self._above[_rec])]) if _rec.any() else 1.5
'''
FREP = [
    ('FEATURES = F.FEATURES + ["hold", "held", "armed"]',
     'FEATURES = F.FEATURES + ["hold", "held", "armed"] + ' + repr(DIR_INPUTS) + '   # run_v2dir'),
    ('            out["peak_mean"] = np.nanmax(zs)\n', DIR_CODE),
]
for old, new in FREP:
    assert fsrc.count(old) == 1, f"features_int.py에서 못 찾음: {old.splitlines()[0][:60]}"
    fsrc = fsrc.replace(old, new)
sys.path.insert(0, str(HERE.parents[1] / "recorder"))
sys.path.insert(0, str(HERE))
mod = types.ModuleType("features_int")
mod.__file__ = str(HERE / "features_int.py")
exec(compile(fsrc, f"{HERE / 'features_int.py'} [v2dir]", "exec"), mod.__dict__)
sys.modules["features_int"] = mod

import m1  # noqa: E402  (run_int.py가 같은 모듈을 쓴다)
for k in DIR_INPUTS:
    if k not in m1.INPUTS:
        m1.INPUTS.append(k)

if __name__ == "__main__":
    src = (HERE / "run_int.py").read_text(encoding="utf-8")
    REPLACE = [
        ('OUT = HERE / "out" / TAG', 'OUT = HERE / "out" / "v2dir"'),
        ('fp = CACHE / f"feat_{NAME}.pkl"', 'fp = CACHE / "feat_v2dir.pkl"'),
        ('say(f"변형 {TAG} {CFG}")', 'say(f"변형 {TAG} {CFG} / v2dir: v2 + 방향 특징 {DIR_INPUTS}, run_v2dir.py (입력 {len(m1.INPUTS)}개)")'),
        ('summary = {"variant": TAG,', 'summary = {"model": "v2dir = v2nb8 + 방향 특징 3개", "variant": TAG,'),
        ('joblib.dump({"rf": rf_all,', 'joblib.dump({"model_kind": "v2dir (v2nb8 + 방향 특징 3개)", "rf": rf_all,'),
    ]
    for old, new in REPLACE:
        assert src.count(old) == 1, f"run_int.py에서 못 찾음: {old[:50]}"
        src = src.replace(old, new)
    sys.argv = [str(HERE / "run_int.py"), "v2nb8"]
    exec(compile(src, f"{HERE / 'run_int.py'} [v2dir]", "exec"),
         {"__name__": "__main__", "__file__": str(HERE / "run_int.py"), "DIR_INPUTS": DIR_INPUTS})
