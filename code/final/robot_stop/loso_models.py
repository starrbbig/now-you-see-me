"""정직한 비교용 M2: 시험 세션을 뺀 6세션으로 학습(m2.fit 그대로, 씨앗 0) + 그 겹의 기준(m2_results/m2_loso.csv 평상시 12/h).
저장 모델(m2_model.joblib)은 이 3세션을 학습에 넣었으므로 0 px 결과가 낙관적이다. 결과: res/loso_<세션>.joblib (scratchpad만)."""
import csv, time
import joblib
from common import OUT, SESSIONS
import m1, m2

t0 = time.perf_counter()
takes = m1.load(m1.SESSIONS, m1.DATA_ROOT)
thr = {r["test"]: float(r["thr"]) for r in csv.DictReader(open(r"C:\shadow_data\m2_results\m2_loso.csv", encoding="utf-8-sig"))
       if r["kind"] == "평상시" and r["target"] == "12"}
(OUT / "res").mkdir(exist_ok=True)
for name in SESSIONS:
    idx = [i for i, tk in enumerate(takes) if tk["session"] != name]
    rf = m2.fit(*m1.stack(takes, idx))
    joblib.dump({"rf": rf, "thr": thr[name], "inputs": m1.INPUTS}, OUT / "res" / f"loso_{name}.joblib", compress=3)
    print(name, "기준", thr[name], f"{time.perf_counter() - t0:.0f}s", flush=True)
