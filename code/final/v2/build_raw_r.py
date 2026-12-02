r"""v3 학습용: 11/24 hallA 교란·동시 상황 녹화(R1~R6)를 v2와 같은 원자료 형식으로 읽고 학습 라벨 규칙을 붙인다.
    python build_raw_r.py      -> cache/raw_r.pkl (녹화 11개)

CLAUDE.md 10번 "v2를 잠갔다"(11/27)의 v3 계획 그대로다. 이 데이터는 **학습에만** 쓰고 v3 성능 평가(7세션 120회)에는 넣지 않는다.
읽는 곳: 저장소 live_tests/<세션>/(frames.csv, session.json), R6 첫 노출은 labels/<세션>/labels_영재.csv. 읽기만 한다.

라벨(프레임마다 1 / 0 / -1 = 학습에서 뺌)
  공통   녹화 처음·끝 30초는 -1(11/24 세는 규칙과 같음). 나머지는 0(교란: 보이는 사람·조명·문이 있어도 사람이 다가오지 않음).
  뺄 구간  계획에 없던 사람: 처음 보이기 3초 전 ~ 마지막으로 보인 뒤 0.5초(11/24 notes.txt). 정확한 구간이 안 적힌 것은 메모 시각 앞뒤로 넉넉히 잡았다.
           R5a 3:58 '모름 1건'(숨은 사람이 다가왔는지 모름)도 뺀다(라벨이 애매하면 뺀다, 6-2).
  R6 접근 첫 노출 직전 1초 = 1, 그 앞 5초(출발 키가 없어 6초 접근 창, free_eval과 같음)와 첫 노출 뒤 10초(보임·복귀) = -1.
R6 처음 찍은 판(211421 R6b, 212114 R6c)은 보이는 사람이 움직여서 다시 찍었으므로 넣지 않는다(11/27 영재).
"""
import sys
sys.dont_write_bytecode = True
import csv
import json
import pickle
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "recorder"))
import features as F                 # noqa: E402
from check_pilot import read_frames  # noqa: E402
from build_raw import glob_lin       # noqa: E402

CACHE = HERE / "cache" / "raw_r.pkl"
TRIM = 30.0          # 처음·끝 30초
APPROACH = 6.0       # 첫 노출 전 접근 창(초)
POS = 1.0            # 라벨 1 = 첫 노출 직전 1초(6-2)
VISIBLE = 10.0       # 첫 노출 뒤 뺄 시간(eval_m0 VISIBLE과 같음)

# 세션: (종류, 뺄 구간 [(녹화 시작 뒤 초부터, 까지, 이유)])
SESSIONS = {
    "20261124_194716_hallA_live_R1": ("R1 형광등 끄고 켜기", []),
    "20261124_195433_hallA_live_R2a": ("R2a 화면 안 카메라 쪽 걷기", [
        (51.1 - 3, 53.2 + 0.5, "0:50 숨은 복도에서 뛰어나온 행인(실제 접근)"),
        (134.0 - 3, 143.7 + 0.5, "2:20 격자를 밟고 지나간 사람"),
        (257.7 - 3, 293.4 + 0.5, "4:33 들어온 사람")]),
    "20261124_200721_hallA_live_R2b": ("R2b 1부 화면 안 카메라 쪽 걷기", [
        (63.0, 70.0, "1:06~1:09 지나간 사람")]),
    "20261124_201313_hallA_live_R2b": ("R2b 2부 화면 안 카메라 쪽 걷기", []),
    "20261124_202146_hallA_live_R3a": ("R3a 카메라 옆 화면 밖", []),
    "20261124_202800_hallA_live_R4a": ("R4a 유리문 여닫기", [
        (226.0, 238.0, "약 3:51 나간 사람(구간 넉넉히)"),
        (243.0, 253.0, "약 4:08 스친 그림자(메모의 4:03~4:13)")]),
    "20261124_203427_hallA_live_R5a": ("R5a 숨은 복도 출발점 뒤 서성이기", [
        (50.0, 64.0, "약 0:56 지나간 사람(구간 넉넉히)"),
        (235.0, 250.0, "3:58 '모름 1건'(숨은 사람 위치 모름)")]),
    "20261124_210109_hallA_live_R6a": ("R6a 보이는 쪽 아무도 없음 + 접근 6", []),
    "20261124_213213_hallA_live_R6b": ("R6b 먼 곳에 가만히 + 접근 6", [
        (93.0 - 3, 95.0 + 0.5, "1:33~1:35 지나간 사람")]),
    "20261124_214007_hallA_live_R6c": ("R6c 격자 옆 가만히 + 접근 6", [
        (75.0, 87.0, "약 1:20 지나간 사람(구간 넉넉히, 접근과 안 겹침)"),
        (135.0, 147.0, "약 2:20 지나간 두 사람(구간 넉넉히, 접근과 안 겹침)")]),
    "20261124_215124_hallA_live_R6d": ("R6d 격자 옆 왔다 갔다 + 접근 6", []),
}


def label_rule(t, excl, fes):
    """프레임마다 1/0/-1. t = 시각(초, perf), excl = [(녹화 시작 뒤 a, b)], fes = 첫 노출 시각(perf)."""
    rel = t - t[0]
    y = np.full(len(t), -1, int)
    y[(rel >= TRIM) & (rel < rel[-1] - TRIM)] = 0
    for a, b, _ in excl:
        y[(rel >= a) & (rel < b)] = -1
    for fe in fes:
        y[(t >= fe - APPROACH) & (t < fe - POS)] = -1
        y[(t >= fe + 0) & (t < fe + VISIBLE)] = -1
        y[(t >= fe - POS) & (t < fe) & (rel >= TRIM)] = 1
    return y


def build():
    takes = []
    for name, (kind, excl) in SESSIONS.items():
        s = ROOT / "live_tests" / name
        meta = json.loads((s / "session.json").read_text(encoding="utf-8"))
        px = meta["regions"]["cell_pixels"]
        assert len(meta["takes"]) == 1, name
        cols = read_frames(s / meta["takes"][0]["frames_csv"])
        t, lref, lc = F.from_frames(cols, len(px))
        lab = ROOT / "labels" / name / "labels_영재.csv"
        fes = [float(r["first_exposure_t"]) for r in csv.DictReader(open(lab, encoding="utf-8-sig"))] if lab.exists() else []
        if "R6" in name:
            assert len(fes) == 6, f"{name}: R6 첫 노출 라벨이 6개가 아님({len(fes)})"
        y = label_rule(t, excl, fes)
        takes.append(dict(session=name, kind=kind, t=t, lref=lref, lc=lc, px=px, glob=glob_lin(cols["brightness"]),
                          fes=fes, excl=excl, y_rule=y))
        dt = np.diff(t, append=t[-1])
        print(f"  {name:<32} {kind:<26} {(t[-1] - t[0]) / 60:4.1f}분  라벨0 {dt[y == 0].sum() / 60:4.1f}분  "
              f"라벨1 {dt[y == 1].sum():4.1f}초(접근 {len(fes)})  뺌 {dt[y == -1].sum() / 60:4.1f}분", flush=True)
    CACHE.parent.mkdir(exist_ok=True)
    with open(CACHE, "wb") as fh:
        pickle.dump(takes, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return takes


def load_raw_r():
    if CACHE.exists():
        with open(CACHE, "rb") as fh:
            return pickle.load(fh)
    return build()


if __name__ == "__main__":
    tks = build()
    print(f"녹화 {len(tks)}개, R6 접근 {sum(len(tk['fes']) for tk in tks)}번 -> {CACHE}")
