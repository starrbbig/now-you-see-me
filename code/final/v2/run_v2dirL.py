r"""v2dirL = v2dir(방향 특징 3개) + 라벨 고침: 걷는 사람이 화면에서 사라진 뒤 0.5~10초를 라벨 0(멀어지는 그림자)으로 학습에 넣는다.
(12/2, 영재 요청, 사후: v2dir에서 방향 특징 중요도가 0.004~0.009로 무시된 것을 본 뒤 정함.)
    python run_v2dirL.py      (결과: out\v2dirL\, 특징 캐시는 v2dir와 같은 cache\feat_v2dir.pkl)

왜: CLAUDE.md 6-2는 "복귀 구간 = 라벨 0(그림자는 있는데 멀어지는 사람)"인데, 구현(run_int.labels_y)은 라벨 0을 대기·빈 장면·교란으로만 줘서
첫 노출 뒤 구간이 학습에서 통째로 빠졌다. 그래서 모델이 다가오는 그림자와 멀어지는 그림자를 비교할 예시가 없었다.
고침(이것만 바꾼다):
  - 시행마다 첫 노출 시각 fe를 포함하거나 fe-1~fe+2초에 시작한 '사람 보임' 구간(build_raw의 people, label_tool.py --people)의 끝 = 사라진 시각 e.
  - [e + 0.5, e + 10) 중 아직 라벨이 없는(-1) 프레임을 0으로. 다음 시행의 [fe' - 6, fe' + 10)과 겹치는 프레임, 다른 사람이 보이는 프레임은 넣지 않는다.
  - 사람이 화면에 보이는 동안은 지금처럼 학습에서 뺀다(몸이 격자 밝기를 직접 바꾸므로).
나머지(특징 = v2dir, 랜덤포레스트, 기준 고르는 규칙 = 중첩 교차검증·평상시 12/h, M2H 쌍, 합성 시험)는 v2dir와 같다.
평가(오경보를 세는 구간)는 바꾸지 않는다: '보임·복귀'(첫 노출 ~ 10초 뒤)는 지금처럼 세지 않는다.
"""
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("run_v2dir", HERE / "run_v2dir.py")
rv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rv)          # features_int·m1.INPUTS를 v2dir로 바꾼다(이 프로세스만). __main__이 아니라 학습은 돌지 않는다.

NEW_LABELS = '''def labels_y(tk, X):
    t = tk["t"]
    y = np.full(len(t), -1)
    y[np.isin(tk["cls"], E.NEGATIVE)] = 0
    # run_v2dirL: 걷는 사람이 사라진 뒤 0.5~10초 = 0(멀어지는 그림자)
    fes = [float(r["first_exposure_t"]) for r in tk["trials"]]
    ppl = [(float(a), float(b)) for a, b, *_ in (tk.get("people") or [])]
    busy = [(f - 6.0, f + 10.0) for f in fes]
    added = 0
    for fe in fes:
        own = [(a, b) for a, b in ppl if a - 1.0 <= fe < b or fe - 1.0 <= a < fe + 2.0]
        if not own:
            continue
        e = max(b for a, b in own)
        m = (t >= e + 0.5) & (t < e + 10.0) & (y == -1)
        for a, b in busy:
            if not (a <= fe < b):
                m &= ~((t >= a) & (t < b))
        for a, b in ppl:
            if (a, b) not in own:
                m &= ~((t >= a) & (t < b))
        y[m] = 0
        added += int(m.sum())
    tk["_recede0"] = added
    for r in tk["trials"]:
        fe = float(r["first_exposure_t"])
        y[(t >= fe - m1.POS) & (t < fe)] = 1
    y[np.isnan(X).any(1)] = -1
    return y
'''

if __name__ == "__main__":
    src = (HERE / "run_int.py").read_text(encoding="utf-8")
    start = src.index("def labels_y(tk, X):")
    end = src.index("\n\n\n", start)
    old_labels = src[start:end]
    REPLACE = [
        (old_labels, NEW_LABELS.rstrip("\n")),
        ('OUT = HERE / "out" / TAG', 'OUT = HERE / "out" / "v2dirL"'),
        ('fp = CACHE / f"feat_{NAME}.pkl"', 'fp = CACHE / "feat_v2dir.pkl"'),
        ('say(f"변형 {TAG} {CFG}")', 'say(f"변형 {TAG} {CFG} / v2dirL: v2dir + 사라진 뒤 0.5~10초 라벨 0, run_v2dirL.py (입력 {len(m1.INPUTS)}개)")'),
        ('summary = {"variant": TAG,', 'summary = {"model": "v2dirL = v2dir + 멀어지는 그림자 라벨 0", "variant": TAG,'),
        ('joblib.dump({"rf": rf_all,', 'joblib.dump({"model_kind": "v2dirL (v2dir + 사라진 뒤 0.5~10초 라벨 0)", "rf": rf_all,'),
    ]
    for old, new in REPLACE:
        assert src.count(old) == 1, f"run_int.py에서 못 찾음: {old[:50]}"
        src = src.replace(old, new)
    # 라벨 0으로 더한 프레임 수를 기록
    anchor = 'say(f"특징 끝 {el()}'
    assert src.count(anchor) == 1
    src = src.replace(anchor, 'say(f"v2dirL: 사라진 뒤 라벨 0으로 더한 프레임 {sum(tk.get(\'_recede0\', 0) for tk in takes)} '
                              '(약 {sum(tk.get(\'_recede0\', 0) for tk in takes) / 30 / 60:.1f}분)")\n' + anchor)
    sys.argv = [str(HERE / "run_int.py"), "v2nb8"]
    exec(compile(src, f"{HERE / 'run_int.py'} [v2dirL]", "exec"),
         {"__name__": "__main__", "__file__": str(HERE / "run_int.py"), "DIR_INPUTS": rv.DIR_INPUTS})
