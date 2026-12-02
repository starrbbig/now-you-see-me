"""시뮬레이션 2 결과 표. python summarize.py  (res/*.pkl을 읽어 화면에 표, summary.txt에도 씀)"""
import pickle, sys, io
import numpy as np
from common import OUT, SESSIONS

buf = io.StringIO()


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    buf.write(s + "\n")


R = {n: pickle.load(open(OUT / "res" / f"{n}.pkl", "rb")) for n in SESSIONS}
allr = [r for n in SESSIONS for r in R[n]]
tr = [r for r in allr if r["kind"] == "trial"]
ng = [r for r in allr if r["kind"] == "neg"]
MS = ["M0", "M1", "M2"] + (["M2L"] if "M2L" in tr[0]["csv_win"] else [])
neg_min = (sum(r["secs_wait"] for r in tr) + sum(r["secs_neg"] for r in ng)) / 60
P(f"시행 {len(tr)}회, 라벨 0 시간 {neg_min:.1f}분 (시행 창 안 대기 {sum(r['secs_wait'] for r in tr) / 60:.1f}분 + 대기 조각 {len(ng)}개 {sum(r['secs_neg'] for r in ng) / 60:.1f}분)")


def agg(get):
    """get(r) -> {m: dict}. 탐지 수, 리드 중앙값, 오경보 수."""
    out = {}
    for m in MS:
        det = sum(get(r)[m]["det"] for r in tr)
        leads = [get(r)[m]["lead"] for r in tr if not np.isnan(get(r)[m]["lead"])]
        fa = sum(get(r)[m]["fa"] for r in tr) + sum(get(r)[m]["fa"] for r in ng)
        out[m] = (det, np.median(leads) if leads else np.nan, fa)
    return out


def row(label, a, extra=""):
    P(f"  {label:<26}" + "".join(f"  {a[m][0]:3d}/{len(tr)} {a[m][1]:4.2f}s FA{a[m][2]:3d}" for m in MS) + extra)


P("\n[재현] 0 px: 탐지(첫 노출 전 3초)/리드 중앙값/오경보(창 안 대기+대기 조각)")
P("  " + " " * 26 + "".join(f"  {m:^20}" for m in MS))
a_full = {m: (sum(r["csv_full"][m]["det"] for r in tr),
              np.nanmedian([r["csv_full"][m]["lead"] for r in tr]), -1) for m in MS}
row("frames.csv 녹화 전체(평가식)", a_full, "  (FA는 이 표에선 안 셈)")
row("frames.csv 창만(20s 전~2s 후)", agg(lambda r: r["csv_win"]))
row("영상 다시 뽑음 0 px", agg(lambda r: r["var"]["F0_0"]))
for m in MS:
    same = sum(r["csv_win"][m]["det"] == r["var"]["F0_0"][m]["det"] for r in tr)
    dl = [r["var"]["F0_0"][m]["lead"] - r["csv_win"][m]["lead"] for r in tr]
    dl = [x for x in dl if not np.isnan(x)]
    samef = sum(r["csv_full"][m]["det"] == r["csv_win"][m]["det"] for r in tr)
    P(f"  {m}: 시행별 탐지 일치 csv창 vs 영상 {same}/{len(tr)}, csv전체 vs csv창 {samef}/{len(tr)}; "
      f"리드 차(영상-csv창) 중앙값 {np.median(dl):+.3f}s, 절대 최대 {np.max(np.abs(dl)):.2f}s")
lags = [max(r["lagcorr"], key=r["lagcorr"].get) for r in tr]
P(f"  프레임 대응: 프레임 간 차이 상관이 가장 큰 어긋남 = {dict(zip(*np.unique(lags, return_counts=True)))}, "
  f"0 어긋남 상관 중앙값 {np.median([r['lagcorr'][0] for r in tr]):.3f}")
P(f"  격자/기준 비: 영상÷csv 치우침 중앙값 {100 * np.median([r['bias'] for r in tr]):+.2f}%, 창 안 흔들림 SD 중앙값 {100 * np.median([r['resid_sd'] for r in tr]):.3f}%")
P(f"  σ(격자 평균, 대기) 중앙값: csv {100 * np.median([r['sigma_csv'] for r in tr]):.3f}%, 영상 {100 * np.median([r['sigma_video'] for r in tr]):.3f}%;"
  f" 그림자 깊이(첫 노출 0.5초 전 drop) 중앙값 csv {100 * np.median([r['depth_csv'] for r in tr]):.2f}%, 영상 {100 * np.median([r['depth_video'] for r in tr]):.2f}%")

P("\n세션별 0 px (영상) / csv창")
for n in SESSIONS:
    t2 = [r for r in R[n] if r["kind"] == "trial"]
    n2 = [r for r in R[n] if r["kind"] == "neg"]
    s = f"  {n:<24}"
    for m in MS:
        dv = sum(r["var"]["F0_0"][m]["det"] for r in t2)
        dc = sum(r["csv_win"][m]["det"] for r in t2)
        fav = sum(r["var"]["F0_0"][m]["fa"] for r in t2 + n2)
        s += f"  {m} {dv}/{len(t2)} (csv {dc}) FA{fav}"
    P(s)

# 환산: ROI 다각형(1.3 m x 1.3 m) 크기로
pts = np.array([[498, 480], [798, 482], [763, 412], [538, 404]], float)
bottom, top = np.linalg.norm(pts[1] - pts[0]), np.linalg.norm(pts[2] - pts[3])
height = ((pts[0, 1] - pts[3, 1]) + (pts[1, 1] - pts[2, 1])) / 2
cm_x = 130 / ((bottom + top) / 2)
cm_y = 130 / height
P(f"\n환산: 가로 1 px = {130 / bottom:.2f}(가까운 변)~{130 / top:.2f}(먼 변) cm, 평균 {cm_x:.2f} cm; 세로 1 px = 평균 {cm_y:.2f} cm (깊이 방향)")

P("\n[가] 고정 어긋남 (ROI+기준영역 같이 이동) 탐지/리드/오경보")
P("  " + " " * 26 + "".join(f"  {m:^20}" for m in MS))
fixed = pickle.load(open(OUT / "cache" / f"{list(SESSIONS)[0]}.pkl", "rb"))["fixed"] if False else None
names = list(tr[0]["var"].keys())
for nm in [x for x in names if x.startswith("F")]:
    dx, dy = (int(v) for v in nm[1:].split("_"))
    lab = f"dx{dx:+d} dy{dy:+d} ({dx * cm_x:+.0f},{dy * cm_y:+.0f}cm)"
    row(lab, agg(lambda r, nm=nm: r["var"][nm]))

P("\n[나] 저속 흘림 (창 동안 v px/s, 첫 노출 순간 0 px를 지나게) 탐지/리드/오경보")
P("  " + " " * 26 + "".join(f"  {m:^20}" for m in MS))
for nm in [x for x in names if x.startswith("D")]:
    v = float(nm[2:])
    lab = f"{'세로 y+' if nm.startswith('DY') else '가로 x+'} {v:g} px/s ({v * (cm_y if nm.startswith('DY') else cm_x):.1f}cm/s)"
    row(lab, agg(lambda r, nm=nm: r["var"][nm]))

P("\n세션별 흘림 세로 (M0 / M2 탐지, FA)")
for nm in [x for x in names if x.startswith("DY")] + ["F0_0"]:
    s = f"  {nm:<6}"
    for n in SESSIONS:
        t2 = [r for r in R[n] if r["kind"] == "trial"]
        n2 = [r for r in R[n] if r["kind"] == "neg"]
        s += f"  {n[9:]}: " + " ".join(f"{m} {sum(r['var'][nm][m]['det'] for r in t2)}/{len(t2)} FA{sum(r['var'][nm][m]['fa'] for r in t2 + n2)}" for m in ("M0", "M2"))
    P(s)

P("\n[1px/3px 주장 확인] 조용한 프레임(첫 노출 16~14초 전, 60프레임 평균)에서 ROI를 옮기기만 했을 때 밝기 변화 |%|, 시행 72 x 부호 2의 중앙값 [90% 분위]")
noise = np.median([r["static"]["noise_sd"] for r in tr])
P(f"  같은 구간 프레임 간 흔들림 SD(0 이동) 중앙값 {100 * noise:.3f}%")
for axis in ("x", "y"):
    for d in (1, 2, 3, 5, 10):
        keys = [(d, 0), (-d, 0)] if axis == "x" else [(0, d), (0, -d)]
        gb = np.array([abs(r["static"][k]["grid_both"]) for r in tr for k in keys]) * 100
        gr = np.array([abs(r["static"][k]["grid_roi"]) for r in tr for k in keys]) * 100
        cb = np.array([np.median(np.abs(r["static"][k]["cells_both"])) for r in tr for k in keys]) * 100
        cm = np.array([np.max(np.abs(r["static"][k]["cells_both"])) for r in tr for k in keys]) * 100
        P(f"  {axis} {d:2d}px: 격자(ROI+기준) {np.median(gb):.3f}% [{np.percentile(gb, 90):.3f}]  격자(ROI만) {np.median(gr):.3f}% "
          f"[{np.percentile(gr, 90):.3f}]  칸 중앙값 {np.median(cb):.3f}%  가장 많이 변한 칸 {np.median(cm):.3f}% [{np.percentile(cm, 90):.3f}]")
    for n in SESSIONS:
        t2 = [r for r in R[n] if r["kind"] == "trial"]
        keys = [(1, 0), (-1, 0)] if axis == "x" else [(0, 1), (0, -1)]
        k3 = [(3, 0), (-3, 0)] if axis == "x" else [(0, 3), (0, -3)]
        g1 = np.median([abs(r["static"][k]["grid_both"]) for r in t2 for k in keys]) * 100
        g3 = np.median([abs(r["static"][k]["grid_both"]) for r in t2 for k in k3]) * 100
        P(f"     {n}: {axis} 1px {g1:.3f}%, 3px {g3:.3f}%")
(OUT / "summary.txt").write_text(buf.getvalue(), encoding="utf-8")
