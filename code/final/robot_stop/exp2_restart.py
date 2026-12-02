"""Exp2: 정지 후 판단(stop-and-look) 모의. 검출기를 '멈춘 순간'에 새로 켰을 때
 (a) 사람 없는 조용한 구간에서 켜면 처음 15초 안에 헛경보가 나나
 (b) 첫 노출 L초 전에 켜면(사람이 이미 걷는 중일 수 있음) 그래도 잡나 - 계속 켜 둔 경우(평가와 같은 방식)와 비교
고정 모델·기준: M0 z_mean>18.5, M1>4.2, M2>1.9. 저장소·데이터는 읽기만 한다(-B로 pyc도 안 씀).
주의: M1·M2 모델과 M0 k는 이 7세션 전체로 만든 것이라 절대값은 낙관적(학습 데이터 재사용). 계속 켜 둠 vs 새로 켬 '차이'를 본다.
"""
import sys, time, json
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, r"<local path>")
import eval_m0 as E  # noqa
import m1  # noqa
from m2 import M2Model  # noqa
from analyze_b import check_pilot_rows  # noqa
from check_pilot import read_frames  # noqa
from features import FeatureExtractor, alarm_indices, from_frames, run  # noqa

K = {"M0": 18.5, "M1": 4.2, "M2": 1.9}
LS = [2.5, 3, 4, 5, 6, 8, 10, 15]
QUIET = ("대기", "빈 장면")
m1m, m2m = m1.M1Model.load(), M2Model.load()


def scores(f):
    X = m1.inputs(f)
    return {"M0": np.asarray(f["z_mean"], float), "M1": m1m.score_x(X), "M2": m2m.score_x(X)}


def run_slice(t, lref, lcells, px, a, b):
    fx = FeatureExtractor(px)
    rows = [fx.update(t[i], lref[i], lcells[i]) for i in range(a, b)]
    f = {k: np.array([r[k] for r in rows], float) for k in m1.INPUTS + ["z_mean"]}
    return scores(f)


quiet_res = {m: [] for m in K}   # (any alarm 2-5s, any 5-15s, first alarm t)
pre_res = []                     # dicts
cont_res = []
t_start = time.perf_counter()
for name, labels in m1.SESSIONS.items():
    s = m1.DATA_ROOT / name
    meta = json.loads((s / "session.json").read_text(encoding="utf-8"))
    px = meta["regions"]["cell_pixels"]
    rows = check_pilot_rows(E.labels_for(s, labels))
    events = check_pilot_rows(s / "events.csv")
    people = check_pilot_rows(s / "people.csv") if (s / "people.csv").exists() else []
    for tkm in meta["takes"]:
        tk = str(tkm["take"])
        t, lref, lcells = from_frames(read_frames(s / tkm["frames_csv"]), len(px))
        cls = E.frame_classes(s, tk, t, events, rows, people)
        trials = sorted([r for r in rows if r["take"] == tk and r["invalid"] != "1" and r["status"] == "ok"],
                        key=lambda r: float(r["first_exposure_t"]))
        # 계속 켜 둔 경우(평가와 같은 방식)
        feats, _ = run(t, lref, lcells, px)
        sc_full = scores(feats)
        al_full = {m: t[alarm_indices(t, sc_full[m], K[m])] for m in K}
        prev_end = t[0]
        for r in trials:
            fe, st = float(r["first_exposure_t"]), float(r["start_t"])
            cont_res.append({m: bool(np.any((al_full[m] >= fe - 3) & (al_full[m] < fe))) for m in K}
                            | {"session": name, "approach_s": fe - st})
            for L in LS:
                ton = fe - L
                if ton < prev_end:
                    continue
                a, b = int(np.searchsorted(t, ton)), int(np.searchsorted(t, fe))
                sc = run_slice(t, lref, lcells, px, a, b)
                tt = t[a:b]
                d = {"session": name, "L": L, "walking_at_on": ton > st, "approach_s": fe - st}
                for m in K:
                    al = tt[alarm_indices(tt, sc[m], K[m])]
                    d[m + "_det3"] = bool(np.any(al >= fe - 3))
                    d[m + "_any"] = len(al) > 0
                pre_res.append(d)
            prev_end = fe + E.VISIBLE
        # (a) 조용한 구간 켜기: 10초 간격, 켠 뒤 15초가 모두 대기/빈 장면
        okq = np.isin(cls, QUIET)
        for t0 in np.arange(t[0] + 1, t[-1] - 16, 10.0):
            a, b = int(np.searchsorted(t, t0)), int(np.searchsorted(t, t0 + 15))
            if b - a < 400 or not okq[a:b].all():
                continue
            sc = run_slice(t, lref, lcells, px, a, b)
            tt = t[a:b] - t[a]
            for m in K:
                al = tt[alarm_indices(tt, sc[m], K[m])]
                quiet_res[m].append((bool(np.any((al >= 2) & (al < 5))), bool(np.any(al >= 5)), al[0] if len(al) else np.nan))
    print(f"{name} done ({time.perf_counter() - t_start:.0f}s)", flush=True)

print("\n[계속 켜 둔 경우] 첫 노출 전 3초 안 탐지(모델 학습 데이터 재사용, 낙관적)")
n = len(cont_res)
print("  " + ", ".join(f"{m} {sum(r[m] for r in cont_res)}/{n}" for m in K))
ap = np.array([r["approach_s"] for r in cont_res])
print(f"  출발(s)~첫 노출 시간: 중앙값 {np.median(ap):.2f}s, 범위 {ap.min():.2f}~{ap.max():.2f}s")

print("\n[(b) 첫 노출 L초 전에 새로 켬] 탐지(첫 노출 전 3초 안) / 아무 경보(켠 뒤~첫 노출)")
for L in LS:
    rs = [r for r in pre_res if r["L"] == L]
    if not rs:
        continue
    w = sum(r["walking_at_on"] for r in rs)
    print(f"  L={L:4.1f}s n={len(rs):3d} (켤 때 이미 걷는 중 {w:3d}) " +
          "  ".join(f"{m} {sum(r[m + '_det3'] for r in rs):3d}/{sum(r[m + '_any'] for r in rs):3d}" for m in K))

print("\n[(a) 사람 없는 조용한 구간에서 새로 켬, 15초씩] 헛경보가 난 창 비율")
for m in K:
    q = quiet_res[m]
    if not q:
        continue
    a25 = sum(x[0] for x in q); a515 = sum(x[1] for x in q)
    firsts = [x[2] for x in q if x[2] == x[2]]
    print(f"  {m}: 창 {len(q)}개 ({len(q) * 15 / 60:.0f}분), 켠 뒤 2~5초 경보 {a25}개, 5~15초 경보 {a515}개, "
          f"첫 경보 시각 {np.round(sorted(firsts)[:10], 2).tolist()}")
