r"""B 분석: 스탠드 위치 결정 규칙 (CLAUDE.md 5-2).

규칙: B 시행 중, 첫 노출 전에 ROI 감소가 조용한 구간 노이즈의 5배를 넘은 비율.
  80% 이상 -> 스탠드를 카메라 쪽(그림자를 흐리게), 80% 미만 -> 숨은 쪽(그림자를 진하게).

계산(인과적: 그 시점까지의 프레임만 쓴다)
  바닥 신호 = ROI 밝기 / 기준영역 밝기 (선형화 값, ROI는 칸 픽셀 수 가중 평균) -> 0.2초 과거 이동평균
  조용한 구간 = 그 시행의 출발(s) 8초 전 ~ 0.5초 전 (걷는 사람이 출발점에 서 있는 시간)
                기준 = 그 구간의 중앙값, 노이즈 σ = 그 구간 변화율의 표준편차
  감지 = 출발부터 첫 노출 전까지 변화율이 -5σ 아래로 3프레임 연속(경보 규칙과 같게)
  리드 = 첫 노출 시각 - 감지된 시각(초)
  가장 어두운 칸 기준(함께 보고): 칸마다 칸/기준영역 비를 같은 방법으로 보고, 칸마다 자기 노이즈 σ로 나눈 값 중
    가장 낮은 칸이 -5σ 아래로 3프레임 연속이면 감지. 그림자가 격자 일부에만 떨어질 때 평균이 묽어지는 것을 피한다.
    (CLAUDE.md 6-3 특징 "drop: 최대 칸"과 같은 생각. 결론 규칙은 CLAUDE.md 5-2대로 격자 평균 기준을 쓴다)
  헛감지 점검: 출발 전 가만히 서 있는 시간을 나눠 앞(8~4.5초 전)으로 기준·σ, 뒤(4~0.5초 전)에서 감지가 나는지 센다.
첫 노출은 label_tool.py로 확정한 labels_<이름>.csv를 쓴다. 무효(x) 시행과 '사람이 안 나옴'은 뺀다.

    python analyze_b.py                                              가장 최근 B 세션
    python analyze_b.py --session C:\shadow_data\20261028_1530_hallA_B --labels 진석
결과: 세션 폴더의 b_analysis.csv, b_analysis.png(matplotlib이 있으면)
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from check_pilot import luma, plt, read_frames

DATA_ROOT = r"C:\shadow_data"
K = 5.0             # 노이즈의 몇 배
RULE = 0.8          # 이 비율 이상이면 카메라 쪽
PRE = (8.0, 0.5)    # 조용한 구간: 출발 8초 전 ~ 0.5초 전
SMOOTH = 0.2        # 과거 방향 이동평균(초)
RUN = 3             # 연속 프레임


def find_b_session(root):
    found = []
    for p in Path(root).glob("*/session.json"):
        try:
            if json.loads(p.read_text(encoding="utf-8")).get("condition") == "B":
                found.append(p.parent)
        except (OSError, ValueError):
            pass
    if not found:
        sys.exit(f"{root} 아래에 B 세션이 없습니다.")
    return max(found, key=lambda p: p.stat().st_mtime)


def pick_labels(session, name):
    if name:
        path = session / f"labels_{name}.csv"
        if not path.exists():
            sys.exit(f"{path.name}이 없습니다.")
        return path
    files = sorted(session.glob("labels_*.csv"))
    if not files:
        sys.exit(f"{session.name}에 라벨 파일이 없습니다. label_tool.py로 첫 노출을 먼저 확정하세요.")
    best = max(files, key=lambda f: sum(r["status"] == "ok" for r in check_pilot_rows(f)))
    if len(files) > 1:
        print(f"라벨 파일이 {len(files)}개라 확정한 시행이 가장 많은 {best.name}을 씁니다(--labels로 고를 수 있음).")
    return best


def check_pilot_rows(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def floor_signal(session, meta, take):
    """프레임마다 (받은 시각, ROI/기준영역 비의 0.2초 과거 이동평균)."""
    cols = read_frames(session / take["frames_csv"])
    px = np.asarray(meta["regions"]["cell_pixels"], float)
    cells = np.stack([luma(cols, f"lc{c:02d}") for c in range(len(px))], 1)
    ratio = (cells * px).sum(1) / px.sum() / luma(cols, "lref")
    n = max(1, round(SMOOTH * meta["args"]["fps"]))
    cs = np.concatenate([[0.0], np.cumsum(ratio)])
    i = np.arange(len(ratio))
    lo = np.maximum(0, i + 1 - n)
    return cols["t_perf"], (cs[i + 1] - cs[lo]) / (i + 1 - lo)


def cell_signals(session, meta, take):
    """프레임마다 칸별 (칸 밝기 / 기준영역 밝기)의 0.2초 과거 이동평균. 모양 (프레임 수, 칸 수)."""
    cols = read_frames(session / take["frames_csv"])
    n_cells = len(meta["regions"]["cell_pixels"])
    ratio = np.stack([luma(cols, f"lc{c:02d}") for c in range(n_cells)], 1) / luma(cols, "lref")[:, None]
    n = max(1, round(SMOOTH * meta["args"]["fps"]))
    cs = np.concatenate([np.zeros((1, n_cells)), np.cumsum(ratio, 0)])
    i = np.arange(len(ratio))
    lo = np.maximum(0, i + 1 - n)
    return (cs[i + 1] - cs[lo]) / (i + 1 - lo)[:, None]


def first_run(below, idx):
    """below가 RUN 프레임 연속 참이 된 첫 위치(idx 안의 프레임 번호), 없으면 None."""
    run = 0
    for j, b in enumerate(below):
        run = run + 1 if b else 0
        if run == RUN:
            return idx[j]
    return None


def zscores(sig, ref_sel):
    """ref_sel 구간의 중앙값을 기준, 그 구간 변화율의 표준편차를 σ로 삼아 변화율을 σ 단위로. 평균(1차원)·칸(2차원) 모두."""
    base = np.median(sig[ref_sel], 0)
    rel = sig / base - 1
    sigma = rel[ref_sel].std(0, ddof=1)
    return rel, sigma, rel / np.where(sigma > 0, sigma, np.nan)


def analyze_trial(t, sm, smc, row):
    s_t, fe_t = float(row["start_t"]), float(row["first_exposure_t"])
    pre = (t >= s_t - PRE[0]) & (t <= s_t - PRE[1])
    if pre.sum() < 90:
        return {"note": "출발 전 정지 시간이 3초 미만"}
    rel, sigma, z = zscores(sm, pre)
    win = np.where((t >= s_t) & (t < fe_t))[0]
    if len(win) < RUN:
        return {"note": "출발과 첫 노출 사이가 너무 짧음"}
    cross = first_run(z[win] < -K, win)
    out = {"sigma_pct": 100 * float(sigma), "max_drop_pct": 100 * float(rel[win].min()),
           "max_drop_sigma": float(z[win].min()),
           "detected": cross is not None, "lead_s": float(fe_t - t[cross]) if cross is not None else None,
           "walk_s": fe_t - s_t}
    # 가장 어두운 칸 기준
    _, csig, cz = zscores(smc, pre)
    zmin = np.nanmin(cz, 1)
    ccross = first_run(zmin[win] < -K, win)
    k = int(np.nanargmin(cz[win].min(0)))
    out |= {"cell_detected": ccross is not None,
            "cell_lead_s": float(fe_t - t[ccross]) if ccross is not None else None,
            "cell_best": k, "cell_max_drop_sigma": float(cz[win, k].min()),
            "cell_sigma_pct": 100 * float(np.median(csig))}
    # 헛감지 점검: 가만히 서 있는 동안(앞부분으로 기준, 뒷부분에서 감지가 나나)
    a = (t >= s_t - PRE[0]) & (t <= s_t - 4.5)
    b = np.where((t >= s_t - 4.0) & (t <= s_t - PRE[1]))[0]
    if a.sum() >= 60 and len(b) >= RUN:
        out["false_avg"] = first_run(zscores(sm, a)[2][b] < -K, b) is not None
        out["false_cell"] = first_run(np.nanmin(zscores(smc, a)[2][b], 1) < -K, b) is not None
    seg = (t >= fe_t - 6) & (t <= fe_t + 1)
    out["curve"] = (t[seg] - fe_t, z[seg])
    out["cell_curve"] = (t[seg] - fe_t, zmin[seg])
    return out


def save_plot(path, results):
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.4), gridspec_kw={"width_ratios": [2, 2, 1.2]})
    for i, (key, det, title) in enumerate([("curve", "detected", "격자 평균"),
                                           ("cell_curve", "cell_detected", "가장 어두운 칸")]):
        for r in results:
            if key in r:
                x, y = r[key]
                ax[i].plot(x, np.clip(y, -60, 20), lw=1, alpha=0.8, color="#1f6fd1" if r[det] else "#c0392b")
        ax[i].axhline(-K, color="#555", ls="--", lw=0.9, label=f"-{K:g}σ")
        ax[i].axvline(0, color="#555", lw=0.9)
        ax[i].set_xlabel("첫 노출 기준 시간(초, 0 = 사람이 처음 보인 프레임)")
        ax[i].set_ylabel("변화 (조용한 구간 노이즈 σ의 몇 배, -60에서 자름)")
        ax[i].set_title(f"{title} (파랑 = 첫 노출 전에 감지, 빨강 = 못 함)")
        ax[i].grid(alpha=0.3); ax[i].legend(fontsize=8, loc="lower left")
    for key, det, color, name in [("lead_s", "detected", "#1f6fd1", "격자 평균"),
                                  ("cell_lead_s", "cell_detected", "#e67e22", "가장 어두운 칸")]:
        leads = [r[key] for r in results if r.get(det)]
        if leads:
            ax[2].hist(leads, bins=np.arange(0, 6.01, 0.25), color=color, alpha=0.6, label=f"{name} ({len(leads)}개)")
    ax[2].set_xlabel("리드(초): 첫 노출보다 몇 초 먼저 감지")
    ax[2].set_title("리드 분포")
    ax[2].legend(fontsize=8)
    ax[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")
    p = argparse.ArgumentParser(description="B 분석: 스탠드 위치 결정")
    p.add_argument("--session", nargs="+", default=None, help="B 세션 폴더(여러 개면 합쳐서). 생략하면 가장 최근 B 세션")
    p.add_argument("--data-root", default=DATA_ROOT)
    p.add_argument("--labels", default=None, help="라벨 파일의 이름 부분(labels_<이름>.csv)")
    a = p.parse_args()
    sessions = [Path(s) for s in a.session] if a.session else [find_b_session(a.data_root)]

    results, out_rows = [], []
    for session in sessions:
        meta = json.loads((session / "session.json").read_text(encoding="utf-8"))
        labels_path = pick_labels(session, a.labels)
        rows = check_pilot_rows(labels_path)
        print(f"세션: {session.name}  조건 {meta['condition']}  라벨 {labels_path.name}")
        signals = {str(tk["take"]): floor_signal(session, meta, tk) + (cell_signals(session, meta, tk),)
                   for tk in meta["takes"]}
        for row in sorted(rows, key=lambda r: int(r["trial_no"])):
            base = {"session": session.name, "trial_no": row["trial_no"], "walker": row["walker"],
                    "speed": row["speed"], "path": row["path"]}
            if row["invalid"] == "1" or row["status"] != "ok":
                out_rows.append(base | {"note": "무효" if row["invalid"] == "1" else "사람이 안 나옴"})
                continue
            t, sm, smc = signals[row["take"]]
            r = analyze_trial(t, sm, smc, row) | {"path": row["path"]}
            results.append(r)
            out_rows.append(base | {k: v for k, v in r.items() if k not in ("curve", "cell_curve")})

    print("\n                                  [격자 평균]                                 [가장 어두운 칸]")
    print("  시행  걷는 사람  속도   경로    노이즈σ   첫 노출 전 최대 감소   감지  리드(초)    칸  최대 감소   감지  리드(초)")
    for o in out_rows:
        if "detected" not in o:
            print(f"  {o['trial_no']:>4}  {o['walker']:<6} {o['speed']:<5} {o['path']:<5}   ({o.get('note', '')})")
            continue
        print(f"  {o['trial_no']:>4}  {o['walker']:<6} {o['speed']:<5} {o['path']:<5}  {o['sigma_pct']:6.3f}%  "
              f"{o['max_drop_pct']:+7.2f}% ({o['max_drop_sigma']:+6.1f}σ)   {'O' if o['detected'] else 'X'}  "
              + (f"{o['lead_s']:5.2f}" if o["detected"] else "  -  ")
              + f"     {o['cell_best']:2d}  {o['cell_max_drop_sigma']:+7.1f}σ   {'O' if o['cell_detected'] else 'X'}  "
              + (f"{o['cell_lead_s']:5.2f}" if o["cell_detected"] else "  -"))

    used = [r for r in results if "detected" in r]
    if not used:
        sys.exit("\n계산할 수 있는 시행이 없습니다.")
    hit = [r for r in used if r["detected"]]
    rate = len(hit) / len(used)
    leads = np.array([r["lead_s"] for r in hit])
    print(f"\n첫 노출 전에 바닥이 노이즈의 {K:g}배 넘게 어두워진 시행: {len(hit)}/{len(used)} = {rate * 100:.0f}%")
    if len(hit):
        print(f"리드(첫 노출보다 먼저): 중앙값 {np.median(leads):.2f}초, 최소 {leads.min():.2f}초, 최대 {leads.max():.2f}초")
    if len(used) < 10:
        print(f"[주의] 계산한 시행이 {len(used)}개뿐이라 비율이 불안정합니다.")
    chit = [r for r in used if r["cell_detected"]]
    cleads = np.array([r["cell_lead_s"] for r in chit])
    print(f"[가장 어두운 칸 기준] 감지: {len(chit)}/{len(used)} = {100 * len(chit) / len(used):.0f}%"
          + (f", 리드 중앙값 {np.median(cleads):.2f}초 (최소 {cleads.min():.2f}, 최대 {cleads.max():.2f})" if len(chit) else ""))
    paths = sorted({r["path"] for r in used})
    if len(paths) > 1:
        print("경로별:")
        for pth in paths:
            g = [r for r in used if r["path"] == pth]
            gl = [r["lead_s"] for r in g if r["detected"]]
            print(f"  {pth:<5} {len(g):2d}회   격자 평균 감지 {sum(r['detected'] for r in g):2d}회"
                  + (f"(리드 중앙값 {np.median(gl):.2f}초)" if gl else "")
                  + f"   가장 어두운 칸 감지 {sum(r['cell_detected'] for r in g):2d}회")
    fc = [r for r in used if "false_avg" in r]
    if fc:
        print(f"헛감지 점검(출발 전 가만히 서 있는 동안, {len(fc)}회): 격자 평균 {sum(r['false_avg'] for r in fc)}회, "
              f"가장 어두운 칸 {sum(r['false_cell'] for r in fc)}회")
    print("\n결론(CLAUDE.md 5-2 규칙):")
    crate = len(chit) / len(used)
    if (rate >= RULE) != (crate >= RULE):
        print(f"  [주의] 가장 어두운 칸 기준({crate * 100:.0f}%)으로는 결론이 반대입니다. 어느 기준으로 정할지 팀이 정해야 합니다.")
    if rate >= RULE:
        print(f"  {rate * 100:.0f}% >= 80% -> S1·S2 스탠드는 [카메라 쪽]. 그림자가 이미 진하니 빛을 더해 흐리게 만든다(조명은 화면 밖).")
    else:
        print(f"  {rate * 100:.0f}% < 80% -> S1·S2 스탠드는 [숨은 쪽]. 출발점에서 1.5 m 이상 앞, 책상 위 최대 높이로 그림자를 진하게.")
    if any(r.get("note") for r in results):
        print("  계산에서 빠진 시행: " + ", ".join(o["trial_no"] + " " + o["note"] for o in out_rows if o.get("note") and "detected" not in o))

    out_dir = sessions[0]
    fields = ["session", "trial_no", "walker", "speed", "path", "sigma_pct", "max_drop_pct", "max_drop_sigma",
              "detected", "lead_s", "walk_s", "cell_best", "cell_sigma_pct", "cell_max_drop_sigma", "cell_detected",
              "cell_lead_s", "false_avg", "false_cell", "note"]
    with open(out_dir / "b_analysis.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(out_rows)
    print(f"\n표: {out_dir / 'b_analysis.csv'}")
    if plt is not None:
        save_plot(out_dir / "b_analysis.png", used)
        print(f"그래프: {out_dir / 'b_analysis.png'}")


if __name__ == "__main__":
    main()
