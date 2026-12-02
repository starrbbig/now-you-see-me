"""공통: 세션 정보, 시행 창, 대기 조각 찾기. 저장소 코드는 import만 한다(읽기 전용)."""
import sys, json
from pathlib import Path
import numpy as np

REC = Path(r"<local path>")
sys.path.insert(0, str(REC))
import eval_m0 as E                      # noqa: E402  (frame_classes, labels_for: 파일 안 씀)
from analyze_b import check_pilot_rows   # noqa: E402
from check_pilot import read_frames      # noqa: E402

ROOT = Path(r"C:\shadow_data")
OUT = Path(__file__).resolve().parent
SESSIONS = {"20261028_1531_hallA_B": ["진석_재검"], "20261029_1025_hallA_B": ["진석"], "20261029_1300_hallA_BL": ["진석"]}
PRE, POST = 20.0, 2.0     # 시행 창: 첫 노출 20초 전 ~ 2초 후
SEG = PRE + POST


def session_info(name):
    s = ROOT / name
    meta = json.loads((s / "session.json").read_text(encoding="utf-8"))
    rows = check_pilot_rows(E.labels_for(s, SESSIONS[name]))
    events = check_pilot_rows(s / "events.csv")
    people = check_pilot_rows(s / "people.csv") if (s / "people.csv").exists() else []
    return s, meta, rows, events, people


def take_frames(s, tk):
    cols = read_frames(s / tk["frames_csv"])
    return cols


def segments(name):
    """[(kind, take, trial_row or None, i0, i1)]: 시행 창과 대기 조각(라벨 0, 사람·조명 없음, 시행 창과 안 겹침)."""
    s, meta, rows, events, people = session_info(name)
    out = []
    for tk in meta["takes"]:
        take = str(tk["take"])
        cols = take_frames(s, tk)
        t = cols["t_perf"]
        cls = E.frame_classes(s, take, t, events, rows, people)
        valid = [r for r in rows if r["take"] == take and r["invalid"] != "1" and r["status"] == "ok"]
        used = np.zeros(len(t), bool)
        for r in sorted(valid, key=lambda r: int(r["trial_no"])):
            fe = float(r["first_exposure_t"])
            i0, i1 = np.searchsorted(t, fe - PRE), np.searchsorted(t, fe + POST)
            out.append(("trial", take, r, int(i0), int(i1)))
            used[i0:i1] = True
        ok = np.isin(cls, ["대기", "빈 장면"]) & ~used
        # 22초 넘게 이어진 구간을 22초 조각으로
        i = 0
        while i < len(t):
            if not ok[i]:
                i += 1
                continue
            j = i
            while j < len(t) and ok[j]:
                j += 1
            a = i
            while a < j and t[j - 1] - t[a] >= SEG:
                b = int(np.searchsorted(t, t[a] + SEG))
                out.append(("neg", take, None, int(a), b))
                a = b
            i = j
    return out


if __name__ == "__main__":
    for name in SESSIONS:
        seg = segments(name)
        tr = [x for x in seg if x[0] == "trial"]
        ng = [x for x in seg if x[0] == "neg"]
        print(name, "trials", len(tr), "neg", len(ng), [(x[1], x[3]) for x in ng])
