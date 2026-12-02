"""모은 데이터 양: 녹화 시간(frames.csv의 처음~끝 시각 합)과 녹화 폴더 수. 읽기만 한다.
hallA 조건 7세션과 빈 복도 E·EL은 C:\\shadow_data에서, 나머지는 저장소 live_tests/에서 읽는다.
E·EL 폴더가 없는 노트북이면 그 줄은 0으로 나온다(빈 복도 시간은 unseen_eval_log.txt의 90.2분을 쓴다).
    python final/v2/data_volume.py
"""
import csv
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(r"C:\shadow_data")
REPO = Path(__file__).resolve().parents[2]   # 저장소 맨 위(final/v2/에서 두 단계 위)


def span(fp):
    with open(fp, encoding="utf-8-sig", newline="") as fh:
        r = csv.DictReader(fh)
        first = last = None
        n = 0
        for row in r:
            t = float(row["t_perf"])
            first = t if first is None else first
            last = t
            n += 1
    return (last - first) if n > 1 else 0.0, n


def session_minutes(folder):
    meta = json.loads((folder / "session.json").read_text(encoding="utf-8"))
    tot, frames = 0.0, 0
    for tk in meta.get("takes", []):
        fp = folder / tk["frames_csv"]
        if fp.exists():
            s, n = span(fp)
            tot += s
            frames += n
    return tot / 60, len(meta.get("takes", [])), frames


groups = {
    "hallA 조건 7세션(10/28~29)": [ROOT / n for n in ["20261028_1531_hallA_B", "20261029_1025_hallA_B", "20261029_1300_hallA_BL",
                                                 "20261029_1502_hallA_S1L", "20261029_1527_hallA_S2L", "20261029_1638_hallA_S1", "20261029_1655_hallA_S2"]],
    "빈 복도 E·EL(11/1~2)": [ROOT / "20261101_2315_hallA_E", ROOT / "20261102_0015_hallA_EL"],
}
lt = sorted((REPO / "live_tests").iterdir())
groups["hallA 실시간 11/3"] = [d for d in lt if d.name.startswith("202611")and d.name[:8] in ("20261102", "20261103")]
groups["hallB 11/21"] = [d for d in lt if d.name.startswith("20261121")]
groups["hallA 교란·동시 상황 11/24"] = [d for d in lt if d.name.startswith("20261124")]
groups["hallC 11/27"] = [d for d in lt if d.name.startswith("20261127")]
groups["hallB 스트레스 11/29"] = [d for d in lt if d.name.startswith("20261129") and "_3m_" not in d.name]
groups["hallB 거리 3·5 m 11/29~30"] = [d for d in lt if ("_3m_" in d.name or "_5m_" in d.name)]
groups["hallD 12/2(평소 접근 2, 지나가기 N1, 멀어지기 N2)"] = [d for d in lt if d.name.startswith("20261202") and "hallD" in d.name]
groups["hallB 멀어지기 N2b 12/2"] = [d for d in lt if d.name.startswith("20261202") and "hallB" in d.name]

total = 0.0
nrec = 0
for g, folders in groups.items():
    m = 0.0
    k = 0
    for f in folders:
        if not (f / "session.json").exists():
            print("  없음", f)
            continue
        mm, nt, nf = session_minutes(f)
        m += mm
        k += 1
    total += m
    nrec += k
    print(f"{g}: 폴더 {k}개, {m:.1f}분")
print(f"합계: 폴더 {nrec}개, {total:.1f}분 = {total / 60:.2f}시간")
