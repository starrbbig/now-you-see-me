r"""녹화 검사: 저장이 제대로 됐는지, ROI에 드리운 그림자가 노이즈보다 확실히 크게 잡혔는지 숫자로 본다.

  - 프레임: 줄 수, 실측 fps, 50ms 넘는 간격, 빠진 프레임 추정, 처리 시간
  - 영상: video*.avi 실제 프레임 수와 frames*.csv 줄 수 비교
  - 원본 밝기(0~255): 칸별·기준영역 값. 밝은 매트를 깐 뒤 230 밑인지 본다(넘으면 그림자가 잘림)
  - 밝기: 선형화 값(lc*, lref*)으로 ROI(칸 픽셀 수 가중 평균, recorder.py와 같게)와 기준영역의 변화율.
    기준 = 그 녹화의 90% 분위(그림자 없는 밝은 상태), 노이즈 σ = 프레임 간 차이의 MAD로 추정.
    k·σ(기본 5배, 실험계획서의 "조용한 구간 노이즈의 5배") 넘게 어두워진 구간과, 그때 다른 영역의 변화를 보여 준다.
    ROI와 기준영역이 같이 떨어지면 그림자가 아니라 전체 조명 변화다.
  - 정지 스윕(p를 누른 녹화): 눈금마다 바닥 변화(기준영역으로 나눈 비, 빈 장면 대비 %)와 출발점 후보
점검용이며 라벨링·학습과는 무관하다. matplotlib이 깔려 있으면 세션 폴더에 check_<녹화>.png 그래프도 저장한다.

실행(recorder 폴더에서):
    python check_pilot.py                                            C:\shadow_data 아래 가장 최근 세션
    python check_pilot.py --session C:\shadow_data\pilot\20261028_1530_hallA_B
"""
import os, sys, csv, json, argparse
from pathlib import Path
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import numpy as np
import cv2
import probe_camera

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
except ImportError:  # 그래프만 건너뛴다
    plt = None


def read_frames(path):
    """frames.csv를 열 이름 -> float 배열로 읽는다(문자열 열은 건너뜀)."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = csv.reader(f)
        header = next(rows)
        data = [r for r in rows if r]
    skip = {"video_file", "wall_time"}
    return {h: np.array([float(r[i]) for r in data]) for i, h in enumerate(header) if h not in skip}


def luma(cols, prefix):
    return 0.114 * cols[prefix + "_b"] + 0.587 * cols[prefix + "_g"] + 0.299 * cols[prefix + "_r"]


def count_video_frames(path):
    cap = cv2.VideoCapture(str(path))
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    return n


def pct(x):
    """그 녹화의 밝은 쪽(90% 분위, 그림자 없는 상태) 대비 변화율(%)."""
    return 100 * (x / np.percentile(x, 90, axis=0) - 1)


def noise_sigma(p):
    """프레임 간 차이로 잰 노이즈 σ(%). 느린 그림자 변화의 영향을 덜 받는다."""
    d = np.diff(p)
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2))


def dark_segments(p, limit, t, min_s=0.2):
    """p가 limit보다 낮은 구간 중 min_s초 이상인 것의 (시작, 끝) 인덱스."""
    out, start = [], None
    for i, below in enumerate(np.append(p < limit, False)):
        if below and start is None:
            start = i
        elif not below and start is not None:
            if t[i - 1] - t[start] >= min_s:
                out.append((start, i - 1))
            start = None
    return out


def read_events(session):
    path = session / "events.csv"
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def sweep_table(t_abs, roi, ref, cells, events, take_no, quiet=3.0):
    """정지 스윕(p): 눈금마다 p를 누른 뒤 0.5~3초 동안 바닥이 빈 장면보다 몇 % 변했는지와 출발점 후보.

    ROI와 칸은 기준영역으로 나눈 비로 본다(전체 조명 변화 상쇄). 기준 = 첫 p 전 빈 장면의 중앙값,
    노이즈 = 빈 장면을 2.5초 조각으로 나눈 평균들의 표준편차(눈금 하나의 평균과 같은 길이).
    """
    marks = [(float(e["t_perf"]), e["value"]) for e in events
             if e["event"] == "sweep" and e["take"] == str(take_no)]
    if not marks:
        return
    print("  [정지 스윕] 위치 1 = 처음 p를 누른 눈금(가장 먼 눈금), 번호가 하나 늘 때마다 모퉁이로 한 칸"
          "(계획 50 cm, hallA는 45 cm)")
    base_sel = (t_abs >= t_abs[0] + 2) & (t_abs <= marks[0][0] - 2)
    if base_sel.sum() < 150:
        print("      첫 p 전 빈 장면이 5초가 안 돼서 기준을 잡지 못했습니다(녹화 시작 후 빈 장면 60초를 먼저).")
        return
    ratio = roi / ref
    cell_ratio = cells / ref[:, None]
    base = np.median(ratio[base_sel])
    base_cells = np.median(cell_ratio[base_sel], 0)
    tb = t_abs[base_sel]
    chunks = [base_sel & (t_abs >= a) & (t_abs < a + 2.5) for a in np.arange(tb[0], tb[-1] - 2.5, 2.5)]
    means = np.array([ratio[c].mean() for c in chunks if c.sum() > 30])
    cmeans = np.array([cell_ratio[c].mean(0) for c in chunks if c.sum() > 30])
    if len(means) < 4:
        print("      빈 장면이 짧아 노이즈를 재지 못했습니다.")
        return
    sigma = 100 * np.std(means / base, ddof=1)
    csigma = 100 * np.std(cmeans / base_cells, axis=0, ddof=1)
    print(f"      빈 장면 노이즈(2.5초 평균) σ: ROI {sigma:.3f}%, 칸 중앙값 {np.median(csigma):.3f}%")
    print("      위치    ROI 변화   (노이즈의 몇 배)   가장 많이 어두워진 칸")
    start, run_quiet = None, True
    for i, (tp, pos) in enumerate(marks):
        end = min(tp + 3.0, marks[i + 1][0]) if i + 1 < len(marks) else tp + 3.0
        sel = (t_abs >= tp + 0.5) & (t_abs <= end)
        if sel.sum() < 10:
            print(f"      {pos:>4}    서 있던 시간이 너무 짧음")
            run_quiet = False
            continue
        ch = 100 * (ratio[sel].mean() / base - 1)
        cch = 100 * (cell_ratio[sel].mean(0) / base_cells - 1)
        c = int(np.argmin(cch / csigma))
        # 그림자는 바닥을 어둡게만 한다. 밝아진 것(조명·햇빛 흔들림, 밝은 옷의 반사)은 "그대로"로 본다
        ok = ch > -quiet * sigma and cch[c] > -quiet * csigma[c]
        if run_quiet and ok:
            start = pos
        run_quiet = run_quiet and ok
        print(f"      {pos:>4}    {ch:+7.2f}%   ({ch / sigma:+6.1f})          칸 {c:2d} {cch[c]:+6.2f}%"
              + ("" if ok else "   <- 바닥이 변함"))
    if start is None:
        print("      출발점 후보 없음: 가장 먼 눈금에서도 바닥이 변했습니다. 더 먼 곳에서 출발하거나 바닥 영역을 다시 보세요.")
    else:
        print(f"      출발점 후보: 위치 {start} (여기까지는 사람이 서 있어도 바닥이 노이즈의 {quiet:g}배보다 어두워지지 않음)")


def check_take(session, take, px, grid_rc, fps, k):
    cols = read_frames(session / take["frames_csv"])
    n = len(cols["frame"])
    t = cols["t_perf"] - cols["t_perf"][0]
    dt = cols["dt_ms"][1:]
    gaps = int((dt > 1.5 * 1000 / fps).sum())
    # 녹화기와 같은 기준(probe_camera.interval_stats). '길이 x 30 - 받은 장수'로 세면 C920 실제 속도(29.93fps)
    # 때문에 빠진 게 없어도 1분에 약 5장씩 빠진 것으로 나온다(2026-10-27 확인)
    lost = probe_camera.interval_stats(cols["t_perf"], fps)["dropped_est"]
    nv = sum(count_video_frames(session / v["file"]) for v in take["videos"])

    cells = np.stack([luma(cols, f"lc{c:02d}") for c in range(len(px))], 1)
    roi_p = pct((cells * px).sum(1) / px.sum())
    ref_p = pct(luma(cols, "lref"))
    cell_p = pct(cells)

    print(f"\n== 녹화 {take['take']}: {take['frames_csv']} / " + ", ".join(v["file"] for v in take["videos"]))
    print(f"  프레임 {n}줄, 길이 {t[-1]:.2f}초, 실측 {(n - 1) / t[-1]:.2f}fps, 빠진 프레임 추정 {lost}장")
    print(f"  프레임 간격 중앙값 {np.median(dt):.1f}ms, 최대 {dt.max():.1f}ms, 50ms 넘는 간격 {gaps}회")
    print(f"  처리 시간 중앙값 {np.median(cols['proc_ms']):.1f}ms, 95% {np.percentile(cols['proc_ms'], 95):.1f}ms, "
          f"최대 {cols['proc_ms'].max():.1f}ms")
    print(f"  영상 프레임 {nv}장 vs frames.csv {n}줄 -> {'일치' if nv == n else '불일치'}")
    # 원본 값(0~255, 가공 전): 바닥이 너무 밝으면 255에 막혀 그림자가 잘린다(CLAUDE.md 5-1: 230 밑).
    # 사람·그림자가 지나가는 녹화도 있으니 시간 중앙값(바닥 그 자체)으로 보고, 색 성분 하나라도 넘으면 주의
    raw = np.array([[np.median(cols[f"c{c:02d}_{ch}"]) for ch in "bgr"] for c in range(len(px))])
    raw_ref = np.array([np.median(cols[f"ref_{ch}"]) for ch in "bgr"])
    top = max(raw.max(), raw_ref.max())
    print(f"  [원본 밝기 0~255, 중앙값] 기준영역 {raw_ref @ [0.114, 0.587, 0.299]:.0f}, "
          f"가장 밝은 색 성분 {top:.0f} (230 밑이어야 그림자가 안 잘림)"
          + (" -> 통과" if top < 230 else "   <- [주의] 너무 밝음"))
    if top >= 230:
        print("      매트가 너무 밝습니다. 덜 밝은 매트로 바꾸고 10초 녹화로 다시 보세요. 카메라 설정은 바꾸지 말고 팀에 먼저 알립니다.")
    print("      칸별(첫 줄이 카메라 쪽 행, 한 칸만 확 어두우면 매트가 그 칸을 다 못 덮은 것):")
    for row in (raw @ [0.114, 0.587, 0.299]).reshape(grid_rc):
        print("    " + "  ".join(f"{v:7.0f}" for v in row))
    sigma = {}
    for name, p, other_name, other in (("ROI", roi_p, "기준영역", ref_p), ("기준영역", ref_p, "ROI", roi_p)):
        s = sigma[name] = noise_sigma(p)
        print(f"  [{name}] 최대 감소 {p.min():.2f}%, 노이즈 σ {s:.3f}% -> 노이즈의 {abs(p.min()) / s:.0f}배 (기준 {k:g}배)")
        segs = dark_segments(p, -k * s, t)
        for a, b in segs:
            m = int(np.argmin(p[a:b + 1])) + a
            print(f"      {t[a]:6.2f}~{t[b]:6.2f}초 어두워짐, 최대 {p[m]:6.2f}% ({t[m]:.2f}초), 그때 {other_name} {other[m]:+.2f}%")
        if not segs:
            print(f"      {k:g}σ 넘게 어두워진 구간 없음")
    sweep_table(cols["t_perf"], (cells * px).sum(1) / px.sum(), luma(cols, "lref"), cells,
                read_events(session), take["take"])
    grid = cell_p.min(0).reshape(grid_rc)
    print("  칸별 최대 감소(%), 첫 줄이 카메라 쪽(아래) 행:")
    for r in range(grid_rc[0]):
        print("    " + "  ".join(f"{v:7.2f}" for v in grid[r]))
    return dict(take=take["take"], t=t, roi=roi_p, ref=ref_p, sigma=sigma["ROI"], grid=grid)


def save_plot(session, res, k):
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw={"width_ratios": [3.2, 1]})
    ax[0].plot(res["t"], res["roi"], color="#d08700", lw=1.4, label="ROI")
    ax[0].plot(res["t"], res["ref"], color="#1f9bd1", lw=1.0, label="기준영역")
    ax[0].axhline(-k * res["sigma"], color="#c0392b", ls="--", lw=0.9, label=f"ROI {k:g}σ 기준")
    ax[0].set_title(f"녹화 {res['take']}: 밝기 변화(%), ROI 노이즈 σ {res['sigma']:.3f}%")
    ax[0].set_xlabel("녹화 시작 후 시간(초)"); ax[0].set_ylabel("%"); ax[0].grid(alpha=0.3)
    ax[0].legend(fontsize=8, loc="lower left")
    im = ax[1].imshow(res["grid"], cmap="Blues_r", origin="lower")
    for (r, c), v in np.ndenumerate(res["grid"]):
        ax[1].text(c, r, f"{v:.1f}", ha="center", va="center", fontsize=8)
    ax[1].set_title("칸별 최대 감소(%)\n아래 = 카메라 쪽"); ax[1].set_xticks([]); ax[1].set_yticks([])
    fig.colorbar(im, ax=ax[1], fraction=0.046)
    fig.tight_layout()
    path = session / f"check_{res['take']}.png"
    fig.savefig(path, dpi=110); plt.close(fig)
    return path


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")
    p = argparse.ArgumentParser(description="녹화 검사: 프레임·영상 일치, ROI 감소 대 노이즈")
    p.add_argument("--session", default=None, help="세션 폴더. 생략하면 --data-root 아래(pilot 포함) 가장 최근 세션")
    p.add_argument("--data-root", default=r"C:\shadow_data", help="녹화 저장 위치(recorder.py와 같게)")
    p.add_argument("--k", type=float, default=5.0, help="어두워짐 판정 기준: 노이즈 σ의 몇 배")
    a = p.parse_args()

    if a.session:
        session = Path(a.session)
    else:
        root = Path(a.data_root)
        found = list(root.glob("*/session.json")) + list(root.glob("pilot/*/session.json"))
        if not found:
            sys.exit(f"{root} 아래에 세션이 없습니다.")
        session = max(found, key=lambda f: f.stat().st_mtime).parent
    meta = json.loads((session / "session.json").read_text(encoding="utf-8"))
    if not meta.get("takes"):
        sys.exit(f"{session}에 녹화(r)한 기록이 없습니다.")
    px = np.asarray(meta["regions"]["cell_pixels"], float)
    grid_rc = (meta["regions"]["grid"]["rows"], meta["regions"]["grid"]["cols"])
    print(f"세션: {session}")
    print(f"장소 {meta['location']}, 조건 {meta['condition']}, 녹화 {len(meta['takes'])}개, "
          f"ROI 칸 픽셀 {int(px.min())}~{int(px.max())} (전체 {int(px.sum())})")

    for take in meta["takes"]:
        res = check_take(session, take, px, grid_rc, meta["args"]["fps"], a.k)
        if plt is not None:
            print(f"  그래프: {save_plot(session, res, a.k)}")
    if plt is None:
        print("\nmatplotlib이 없어 그래프는 건너뛰었습니다(python -m pip install matplotlib).")


if __name__ == "__main__":
    main()
