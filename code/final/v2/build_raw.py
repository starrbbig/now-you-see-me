r"""v2 평가의 원자료 만들기: C:\shadow_data의 7세션 19녹화를 한 번 읽어 cache/raw.pkl로 저장한다(run_int.py가 부름).
녹화마다 저장하는 것: 시각 t, 선형화한 REF·칸 밝기(lref, lc), 칸 픽셀 수(px), 화면 전체 밝기 선형화(glob),
프레임 구간(cls: 대기·빈 장면·교란·접근·보임·복귀·스윕 등, eval_m0.frame_classes), 유효 시행(라벨), 사람 구간(people.csv), 키 기록(events.csv).
저장소 파일과 C:\shadow_data는 읽기만 한다. 라벨은 m1.SESSIONS에 적힌 라벨 파일을 쓴다(중간발표·v1과 같음).
11/21 진석 노트북의 임시 폴더(final_busy/common_busy.build + f2_ref/common_f2.load_raw)에서 옮겼다.
그쪽은 v1 점수·모델까지 같이 저장했는데, run_int.py가 그 값을 버리므로 여기서는 뺐다(남은 값은 같다).
    python build_raw.py          캐시가 없으면 만든다(약 몇 분)
"""
import sys
sys.dont_write_bytecode = True
import json
import pickle
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = Path(__file__).resolve().parents[2] / "recorder"   # 저장소 recorder/ (final/v2/에서 두 단계 위)
sys.path.insert(0, str(REPO))
import eval_m0 as E          # noqa: E402
import features as F         # noqa: E402
import m1                    # noqa: E402
from analyze_b import check_pilot_rows   # noqa: E402
from check_pilot import read_frames      # noqa: E402

for s in (sys.stdout, sys.stderr):
    s.reconfigure(errors="replace")

CACHE = HERE / "cache" / "raw.pkl"


def glob_lin(b):
    """화면 전체 평균 밝기(0~255)를 선형화((b/255)^2.2). 조명 변화와 REF만 변한 것을 가르는 데 쓴다."""
    return (np.asarray(b, float) / 255.0) ** 2.2


def build(root=m1.DATA_ROOT):
    takes = []
    t0 = time.perf_counter()
    for name, labs in m1.SESSIONS.items():
        s = Path(root) / name
        meta = json.loads((s / "session.json").read_text(encoding="utf-8"))
        px = meta["regions"]["cell_pixels"]
        rows = check_pilot_rows(E.labels_for(s, labs))
        events = check_pilot_rows(s / "events.csv")
        people = check_pilot_rows(s / "people.csv") if (s / "people.csv").exists() else []
        for tk in meta["takes"]:
            tkn = str(tk["take"])
            cols = read_frames(s / tk["frames_csv"])
            t, lref, lc = F.from_frames(cols, len(px))
            cls = E.frame_classes(s, tkn, t, events, rows, people)
            trials = [r for r in rows if r["take"] == tkn and r["invalid"] != "1" and r["status"] == "ok"]
            ppl = [(float(p["start_t"]), float(p["end_t"]), p["kind"]) for p in people if p["take"] == tkn]
            ev = [e for e in events if e["take"] == tkn]
            takes.append(dict(session=name, condition=meta["condition"], take=tkn, t=t, lref=lref, lc=lc, px=px,
                              cls=cls, trials=trials, people=ppl, events=ev, glob=glob_lin(cols["brightness"])))
        print(f"  {name} 읽음 ({time.perf_counter() - t0:.0f}s)", flush=True)
    CACHE.parent.mkdir(exist_ok=True)
    with open(CACHE, "wb") as fh:
        pickle.dump(takes, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return takes


def load_raw():
    if CACHE.exists():
        with open(CACHE, "rb") as fh:
            return pickle.load(fh)
    return build()


if __name__ == "__main__":
    tks = load_raw()
    print(f"녹화 {len(tks)}개, 유효 시행 {sum(len(tk['trials']) for tk in tks)}회 -> {CACHE}")
