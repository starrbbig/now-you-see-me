r"""v2dirS = v2dir(방향 특징 3개) + 정지 스윕 끝의 멀어지는 그림자를 라벨 0으로 학습(12/2, 영재 요청, 사후).
    python run_v2dirS.py      (결과: out\v2dirS\, 특징 캐시는 v2dir와 같은 cache\feat_v2dir.pkl)

왜: sweep_recede.py(우주, 12/2)에서 7세션의 정지 스윕 마지막 자리(모퉁이에 가장 가까움)에서 돌아가는 순간에 "진한데 멀어지는" 그림자가 있음을 확인했다
(떠난 뒤 2초 z_mean 중앙값 S1 87.8, S2 48.3, S1L 24.0). 이 구간은 프레임 분류 '스윕'이라 학습에서 빠져 있었다.
바꾸는 것(이것만):
  - 떠난 시각 = 마지막 p + 3초(sweep_recede.py와 같음. 10/28 B는 실수로 더 누른 p를 빼고 8번째까지).
  - [떠난 시각, 마지막 p + 8초)(= '스윕' 구간 끝, eval_m0.py SWEEP_PAD) 5초를 라벨 0으로.
  - 10/29 B(20261029_1025_hallA_B)는 늦게 떠나(서 있는 장면이 섞임, sweep_recede.py '늦게 떠남') 넣지 않는다.
  - 서 있는 동안(마지막 p + 3초까지)은 지금처럼 학습에서 뺀다(잡아야 할 수도 있는 숨은 사람, 실패 ③).
나머지(특징 = v2dir, 랜덤포레스트, 라벨 1 = 첫 노출 직전 1초, 기준 고르는 규칙 = 중첩 교차검증·평상시 12/h, M2H 쌍, 합성 시험)는 v2dir와 같다.
N1·N2·hallD는 이미 결과를 봤으므로 이 판의 그 결과는 사후다.
"""
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("run_v2dir", HERE / "run_v2dir.py")
rv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rv)          # features_int·m1.INPUTS를 v2dir로 바꾼다(이 프로세스만)

N_MARKS = {"20261028_1531_hallA_B": 8}
SKIP = {"20261029_1025_hallA_B"}

NEW_LABELS = '''def labels_y(tk, X):
    t = tk["t"]
    y = np.full(len(t), -1)
    y[np.isin(tk["cls"], E.NEGATIVE)] = 0
    # run_v2dirS: 정지 스윕 마지막 자리에서 떠난 뒤 [마지막 p + 3, 마지막 p + 8) = 0(멀어지는 그림자)
    marks = sorted(float(e["t_perf"]) for e in tk["events"] if e["event"] == "sweep")
    tk["_sweep0"] = 0
    if marks and tk["session"] not in ''' + repr(SKIP) + ''':
        marks = marks[:''' + repr(N_MARKS) + '''.get(tk["session"], len(marks))]
        m = (t >= marks[-1] + 3.0) & (t < marks[-1] + 8.0) & (y == -1)
        y[m] = 0
        tk["_sweep0"] = int(m.sum())
    for r in tk["trials"]:
        fe = float(r["first_exposure_t"])
        y[(t >= fe - m1.POS) & (t < fe)] = 1
    y[np.isnan(X).any(1)] = -1
    return y'''

if __name__ == "__main__":
    src = (HERE / "run_int.py").read_text(encoding="utf-8")
    start = src.index("def labels_y(tk, X):")
    end = src.index("\n\n\n", start)
    REPLACE = [
        (src[start:end], NEW_LABELS),
        ('OUT = HERE / "out" / TAG', 'OUT = HERE / "out" / "v2dirS"'),
        ('fp = CACHE / f"feat_{NAME}.pkl"', 'fp = CACHE / "feat_v2dir.pkl"'),
        ('say(f"변형 {TAG} {CFG}")', 'say(f"변형 {TAG} {CFG} / v2dirS: v2dir + 정지 스윕 끝 멀어짐 라벨 0, run_v2dirS.py (입력 {len(m1.INPUTS)}개)")'),
        ('summary = {"variant": TAG,', 'summary = {"model": "v2dirS = v2dir + 정지 스윕 끝 멀어짐 라벨 0", "variant": TAG,'),
        ('joblib.dump({"rf": rf_all,', 'joblib.dump({"model_kind": "v2dirS (v2dir + 정지 스윕 끝 멀어짐 라벨 0)", "rf": rf_all,'),
    ]
    for old, new in REPLACE:
        assert src.count(old) == 1, f"run_int.py에서 못 찾음: {old[:50]}"
        src = src.replace(old, new)
    anchor = 'say(f"특징 끝 {el()}'
    assert src.count(anchor) == 1
    src = src.replace(anchor, 'say(f"v2dirS: 정지 스윕 끝 라벨 0 " + ", ".join(f"{tk[\'session\'][9:]} {tk.get(\'_sweep0\', 0)}" '
                              'for tk in takes if tk.get("_sweep0")) + f" 프레임(합 {sum(tk.get(\'_sweep0\', 0) for tk in takes)})")\n' + anchor)
    sys.argv = [str(HERE / "run_int.py"), "v2nb8"]
    exec(compile(src, f"{HERE / 'run_int.py'} [v2dirS]", "exec"),
         {"__name__": "__main__", "__file__": str(HERE / "run_int.py"), "DIR_INPUTS": rv.DIR_INPUTS})
