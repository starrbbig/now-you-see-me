"""sweep_recede.py (12/2, 사후 분석) 학습 데이터 7세션의 정지 스윕 끝: 숨은 사람이 모퉁이 가까이 서 있다가 멀어질 때 격자가 얼마나 어두운가.

dir_auc.py(3-9)의 '멀어짐'은 걷는 사람이 화면에서 사라진 뒤만 본다. 정지 스윕은 출발점에서 모퉁이 쪽으로 다가가며 자리마다 3초씩 서고,
마지막 자리(모퉁이에 가장 가까움)에서 출발점으로 돌아간다. 이 돌아가는 순간이 "진한 그림자가 멀어지는" 장면인지 본다.
- 원신호 깊이(%): m1.sweep_marks와 같은 계산(격자 평균 / 기준영역, 첫 p 8~1초 전 중앙값 대비 어두운 정도).
- z_mean: 잠근 v2 특징 추출기(features_int, 기준선 복원 + 기준선 갱신 중지)를 녹화 처음부터 돌린 값(dir_auc.py와 같음).
- 떠난 시각 = 마지막 p + 3초(계획상 자리마다 3초). 10/28 B는 p를 실수로 한 번 더 눌러 9번이 찍혔으므로(CLAUDE.md 10번 10/28) 8번째까지 쓴다.
- 학습 라벨에서 정지 스윕은 첫 p 5초 전 ~ 마지막 p + 8초를 통째로 안 쓴다(eval_m0.py SWEEP_PAD, 프레임 분류 '스윕').
C:\\shadow_data의 7세션을 읽기만 한다(build_raw.load_raw). N1·N2·hallD는 읽지 않는다.
출력: python sweep_recede.py > out/sweep_recede_log.txt
"""
import sys
from pathlib import Path

import numpy as np

V2 = Path(__file__).resolve().parent
sys.path.insert(0, str(V2.parents[1] / "recorder"))
sys.path.insert(0, str(V2))
sys.dont_write_bytecode = True
import m1  # noqa: E402
import build_raw  # noqa: E402
import features_int as FI  # noqa: E402

N_MARKS = {"20261028_1531_hallA_B": 8}   # 실수로 더 누른 p 빼기
OFFS = [0, 1, 2, 3, 5]                     # 떠난 시각 기준 몇 초 뒤(0.5초 평균)
LATE = 0.8                                 # +5초에도 마지막 자리 깊이의 80% 넘게 남으면 '늦게 떠남'(계획보다 오래 서 있음)으로 요약에서 뺌

print(__doc__.strip().splitlines()[0])
print(f"떠난 시각 기준 {OFFS}초 뒤 0.5초 평균. 칸: 원신호 깊이(%) / z_mean\n")
summ = []
for tk in build_raw.load_raw():
    marks = sorted(float(e["t_perf"]) for e in tk["events"] if e["event"] == "sweep")
    if not marks:
        continue
    marks = marks[:N_MARKS.get(tk["session"], len(marks))]
    t = tk["t"]
    ratio = (tk["lc"] @ m1.LUMA) @ (np.asarray(tk["px"], float) / np.sum(tk["px"])) / (tk["lref"] @ m1.LUMA)
    base = np.median(ratio[(t >= marks[0] - 8) & (t < marks[0] - 1)])
    depth = 100 * (1 - ratio / base)
    leave = marks[-1] + 3.0
    fx = FI.FeatureExtractorInt(tk["px"], hold=True, revert=True)
    n = int(np.searchsorted(t, leave + max(OFFS) + 1))
    z = np.array([fx.update(t[i], tk["lref"][i], tk["lc"][i], tk["glob"][i])["z_mean"] for i in range(n)], float)
    tt = t[:n]
    stand = (tt >= marks[-1] + 0.5) & (tt <= leave)
    d_stand, z_stand = depth[:n][stand].mean(), np.nanmean(z[stand])
    cells = []
    for o in OFFS:
        m = (tt >= leave + o) & (tt < leave + o + 0.5)
        cells.append((depth[:n][m].mean(), np.nanmean(z[m])))
    late = cells[-1][0] > LATE * d_stand
    win = (tt >= leave) & (tt < leave + 2)
    cls = sorted(set(tk["cls"][:n][win]))
    print(f"{tk['session']} 녹화 {tk['take']}: 스윕 {len(marks)}자리, 자리별 깊이 " + " ".join(f"{x:.2f}" for x in
          [depth[(t >= tp + 0.5) & (t <= (min(tp + 3, marks[i + 1]) if i + 1 < len(marks) else tp + 3))].mean() for i, tp in enumerate(marks)]))
    print(f"  마지막 자리 {d_stand:.2f}% / z {z_stand:.1f} | 떠난 뒤 " + "  ".join(f"+{o}s {d:.2f}/{zz:.1f}" for o, (d, zz) in zip(OFFS, cells))
          + f" | 떠난 뒤 2초 프레임 분류 {cls}" + (" | 늦게 떠남(요약에서 뺌)" if late else ""))
    if not late:
        summ.append((tk["session"], np.nanmedian(z[win]), depth[:n][win].mean()))

print(f"\n요약(늦게 떠난 녹화 뺌, {len(summ)}개): 떠난 뒤 2초 z_mean 중앙값 " + ", ".join(f"{s[9:]} {zz:.1f}" for s, zz, _ in summ))
print(f"  전체 중앙값 z {np.median([s[1] for s in summ]):.1f}, 원신호 깊이 평균 {np.mean([s[2] for s in summ]):.2f}%")
print("  참고(dir_auc_log.txt): 다가옴(첫 노출 직전 1초) z 중앙값 49.8, 멀어짐(화면에서 사라진 뒤 0.5~5초) -0.7")
