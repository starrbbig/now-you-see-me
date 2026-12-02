"""extract2 결과 표: 더 느린 흘림, 멈춘 뒤 Δ초."""
import pickle
import numpy as np
from common import OUT, SESSIONS

R = [r for n in SESSIONS for r in pickle.load(open(OUT / "res" / f"{n}_2.pkl", "rb"))]
tr = [r for r in R if r["kind"] == "trial"]
ng = [r for r in R if r["kind"] == "neg"]
MS = ["M0", "M1", "M2", "M2L"]
print(f"시행 {len(tr)}, 라벨 0 {(sum(r['secs_wait'] for r in tr) + sum(r['secs_wait'] for r in ng)) / 60:.1f}분")
for v in tr[0]["var"]:
    s = f"  {v:<8}"
    for m in MS:
        det = sum(r["var"][v][m]["det"] for r in tr)
        lead = np.nanmedian([r["var"][v][m]["lead"] for r in tr])
        fa = sum(r["var"][v][m]["fa"] for r in tr + ng)
        s += f"  {m} {det:2d}/72 {lead:4.2f}s FA{fa:2d}"
    dg = np.array([[r["diag"][v]["sigma_at"], r["diag"][v]["drop_at"], r["diag"][v]["zmax_pre"]] for r in tr])
    s += f"   σ {100 * np.median(dg[:, 0]):.3f}% drop {100 * np.median(dg[:, 1]):+.2f}% 최대z {np.median(dg[:, 2]):.1f}"
    print(s)
