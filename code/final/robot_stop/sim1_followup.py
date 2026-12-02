r"""시뮬레이션 1 보충: T가 길 때(앞 시행 사람이 보이거나 돌아가는 중에 켬) 탐지가 왜 떨어지나, 출발 전 경보는 어느 구간인가."""
import sys
sys.dont_write_bytecode = True
import json
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(r"<local path>")
sys.path.insert(0, str(REPO))
import eval_m0 as E          # noqa: E402
import features as F         # noqa: E402
import m1                    # noqa: E402
import m2                    # noqa: E402
from analyze_b import check_pilot_rows   # noqa: E402
from check_pilot import read_frames      # noqa: E402

for s in (sys.stdout, sys.stderr):
    s.reconfigure(errors="replace")
ROOT = Path(r"C:\shadow_data")
THR = {"M0": 18.5, "M1": 4.2, "M2": 1.9}
m1m, m2m = m1.M1Model.load(), m2.M2Model.load()

takes = []
for name, labs in m1.SESSIONS.items():
    s = ROOT / name
    meta = json.loads((s / "session.json").read_text(encoding="utf-8"))
    px = meta["regions"]["cell_pixels"]
    rows = check_pilot_rows(E.labels_for(s, labs))
    events = check_pilot_rows(s / "events.csv")
    people = check_pilot_rows(s / "people.csv") if (s / "people.csv").exists() else []
    for tk in meta["takes"]:
        tkn = str(tk["take"])
        t, lref, lc = F.from_frames(read_frames(s / tk["frames_csv"]), len(px))
        cls = E.frame_classes(s, tkn, t, events, rows, people)
        trials = [r for r in rows if r["take"] == tkn and r["invalid"] != "1" and r["status"] == "ok"]
        takes.append(dict(session=name, t=t, lref=lref, lc=lc, px=px, cls=cls, trials=trials))
print("읽기 끝", flush=True)

settings = {"T=8": lambda r: float(r["first_exposure_t"]) - 8, "T=10": lambda r: float(r["first_exposure_t"]) - 10,
            "T=15": lambda r: float(r["first_exposure_t"]) - 15, "출발20s전": lambda r: float(r["start_t"]) - 20}
for label, fn in settings.items():
    groups = {}          # 켠 뒤 2초(기준선 쌓는 동안)에 보임·복귀가 있었나 -> [(det per method)]
    pre_cls = {m: Counter() for m in THR}
    for tk in takes:
        t = tk["t"]
        for r in tk["trials"]:
            s_t, fe = float(r["start_t"]), float(r["first_exposure_t"])
            t_on = fn(r)
            i0, i1 = int(np.searchsorted(t, t_on)), int(np.searchsorted(t, fe))
            iw = int(np.searchsorted(t, t_on + F.WARMUP))
            dirty = bool(np.any(tk["cls"][i0:iw] == "보임·복귀"))
            feats, _ = F.run(t[i0:i1], tk["lref"][i0:i1], tk["lc"][i0:i1], tk["px"])
            sc = {"M0": feats["z_mean"], "M1": m1m.score(feats), "M2": m2m.score(feats)}
            ts = t[i0:i1]
            det = {}
            for m, k in THR.items():
                idx = F.alarm_indices(ts, sc[m], k)
                ta = ts[idx]
                det[m] = bool(np.any((ta >= fe - 3) & (ta < fe)))
                for j in idx:
                    if ts[j] < s_t:
                        pre_cls[m][tk["cls"][i0 + j]] += 1
            groups.setdefault(dirty, []).append(det)
    print(f"\n[{label}]")
    for dirty, ds in sorted(groups.items()):
        print(f"  기준선 쌓는 2초에 앞 시행 보임·복귀 {'있음' if dirty else '없음'}: n={len(ds)} "
              + " ".join(f"{m} {sum(d[m] for d in ds)}" for m in THR))
    for m in THR:
        print(f"  {m} 출발 전 경보의 구간: {dict(pre_cls[m])}")
