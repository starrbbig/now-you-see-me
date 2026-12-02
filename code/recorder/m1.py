r"""M1(로지스틱 회귀) 학습·평가와 조건 지도 첫 버전 (CLAUDE.md 6-2~6-5, 8번).

학습 라벨(6-2)
  1 = 첫 노출 직전 POS초
  0 = 대기·빈 장면·교란(eval_m0.py의 구간)
  안 씀 = 출발 ~ 첫 노출 POS초 전, 보임·복귀, 스윕, 무효, 사람 보임, 조명 바꿈, 기준선을 쌓는 녹화 첫 2초
입력: features.py 특징 중 INPUTS. 꼬리가 아주 긴 값(z, 기울기, 칸 사이 편차, 기준영역 z)은 부호를 살린 로그
  slog(x) = sign(x)·log(1+|x|)로 줄인다(스탠드·사람 때문에 z가 1000을 넘는 프레임이 학습을 휘두르지 않게).
모델: 표준화 + 로지스틱 회귀(양성이 적어서 class_weight="balanced"). 점수 = 로그 오즈.
경보 규칙은 M0와 같다(features.Alarm: 3프레임 연속 > 기준, 3초 재경보 금지). 평가 구간·탐지·오경보 세기도 eval_m0.py와 같다.

평가
  세션 하나씩 빼기(7겹): 6세션으로 학습하고, 경보 기준도 그 6세션에서 목표 오경보율에 맞춰 정한 뒤 뺀 세션에 쓴다.
    M0의 k도 같은 방법으로 정한다(테스트 데이터로 기준을 고르지 않는다, 6-5). 세션 = 조건이라 "조건 빼기"에 가깝다(B만 두 세션).
  시행 단위 5겹: 시행 하나(그 앞 대기 포함)와 나머지 시간 30초 조각을 묶음으로 나눈다. 모든 프레임의 겹 밖 점수로
    오경보-탐지 곡선을 그린다(곡선 위 점마다 기준이 하나라 기준 고르기와 상관없는 비교).
  목표 오경보율 = 평상시(대기·빈 장면) 시간당 TARGETS회. 교란 오경보는 따로 센다(보고 방식 미정, 진행상황 "아직 안 정한 것").
조건 지도: 세션(조건)마다 그림자 깊이(가로) x 탐지율·리드(세로). 모든 세션에 같은 기준을 쓴다
  (M0 k 12·20, M1 = 세션 하나씩 빼기 겹 밖 점수와 겹마다 고른 기준의 중앙값). 그림자 깊이는 두 가지로 잰다.
  정지 스윕 위치 8(5-3 "정지 그림자 깊이". 위치 번호가 계획과 다른 세션은 SWEEP_POS로 맞춤, 확인 필요)
  시행 깊이 = 첫 노출 0.5초 전 격자 평균 drop의 시행 중앙값(걷는 사람의 그림자 그대로)

    python m1.py                    7세션 전부, 결과는 --out(기본 C:\shadow_data\m1_results)
    python m1.py --save-model       전체 7세션으로 학습한 모델을 recorder/m1_model.json에도 저장(실시간 시연용)
학습에는 scikit-learn이 필요하다(python -m pip install scikit-learn). 저장한 모델로 점수만 낼 때는 numpy만 있으면 된다(M1Model).
"""
import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

import eval_m0 as E
from analyze_b import check_pilot_rows
from check_pilot import plt, read_frames
from features import LUMA, from_frames

DATA_ROOT = Path(r"C:\shadow_data")
MODEL_PATH = Path(__file__).with_name("m1_model.json")
# 세션 -> 라벨 파일 이름(앞에서부터 있는 것). 10/28 B는 재검 라벨(CLAUDE.md 10번 10/30)
SESSIONS = {"20261028_1531_hallA_B": ["진석_재검"], "20261029_1025_hallA_B": ["진석"], "20261029_1300_hallA_BL": ["진석"],
            "20261029_1502_hallA_S1L": ["영재"], "20261029_1527_hallA_S2L": ["영재"],
            "20261029_1638_hallA_S1": ["영재"], "20261029_1655_hallA_S2": ["영재"]}
POS = 1.0               # 6-2: 라벨 1 = 첫 노출 직전 1초
INPUTS = ["z_mean", "z_max", "peak_mean", "rate_mean", "rate_max", "dur_mean", "n_dark", "col_c", "row_c",
          "spread", "ref_z", "frozen_s"]
SLOG = {"z_mean", "z_max", "peak_mean", "rate_mean", "rate_max", "spread", "ref_z"}
CENTER = 1.5            # 어두워진 칸이 없을 때 무게중심 자리(4x4 격자 가운데)
TARGETS = [3, 6, 12]    # 평상시 오경보 시간당 목표(6 = 네거티브 10분당 1회, 6-5의 예)
MAIN_TARGET = 12        # 기준을 고르는 평상시 오경보 목표(2026-11-01 결정. E·EL은 시험 전용이라 기준을 다시 고르지 않는다)
EMPTY = ("E", "EL")     # 긴 빈 장면(사람 없이 45분). 시행이 없어 라벨 파일도 없다
EMPTY_TRIM = 30.0       # E·EL 녹화 처음·끝 이 시간(초)은 세지 않는다: r을 누르고 떠나거나 돌아오는 사람(2026-11-01 결정)
TRIAL_PAD = 20.0        # 시행 묶음: 출발 20초 전(그 앞 대기)부터 첫 노출 + VISIBLE까지
CHUNK = 30.0            # 시행 밖 시간을 나누는 조각(초)
_Z = np.r_[np.arange(2, 30, 0.5), np.arange(30, 100, 2), np.arange(100, 1000, 25), np.arange(1000, 5001, 250)]
GRID = {"z_mean": _Z, "z_max": _Z, "m1": np.round(np.arange(-5, 30.01, 0.1), 2)}
NAMES = {"z_mean": "M0 격자 평균", "z_max": "M0 가장 어두운 칸", "m1": "M1 로지스틱"}
# 정지 스윕 위치 8에 해당하는 p 순번(1부터). 진행상황 10/29 표: S1은 p1~8 = 위치 2~9, S2L은 p 10번(7·8 중복), S2는 p 10번(8·9 중복 추정)
SWEEP_POS = {"20261029_1638_hallA_S1": [7], "20261029_1527_hallA_S2L": [9, 10], "20261029_1655_hallA_S2": [8, 9]}


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def inputs(f):
    """특징 dict(녹화 전체 배열이든 한 프레임 값이든) -> 입력 (N, len(INPUTS)) 또는 (len(INPUTS),). NaN 행 = 기준선을 쌓는 중."""
    cols = []
    for k in INPUTS:
        v = np.asarray(f[k], float)
        if k in ("col_c", "row_c"):
            v = np.where(np.isnan(v), CENTER, v)
        cols.append(slog(v) if k in SLOG else v)
    return np.stack(cols, -1)


class M1Model:
    """학습한 M1으로 점수(로그 오즈)를 낸다. numpy만 쓴다(실시간 시연에서 features.FeatureExtractor 출력에 바로 쓴다)."""

    def __init__(self, d):
        if d["inputs"] != INPUTS:
            raise ValueError("모델의 입력 목록이 m1.py INPUTS와 다릅니다. 다시 학습하세요.")
        self.d = d
        self.mean, self.scale, self.coef = (np.array(d[k]) for k in ("mean", "scale", "coef"))
        self.intercept = d["intercept"]

    @classmethod
    def load(cls, path=MODEL_PATH):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def score(self, f):
        return self.score_x(inputs(f))

    def score_x(self, X):
        return ((X - self.mean) / self.scale) @ self.coef + self.intercept   # NaN 입력이면 NaN(경보 안 울림)


def fit(X, y):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit(sc.transform(X), y)
    return {"inputs": INPUTS, "slog": sorted(SLOG), "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
            "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])}


def groups(name, tk, t, trials):
    """프레임마다 교차검증 묶음 이름. 시행 하나 = 출발 TRIAL_PAD초 전 ~ 첫 노출 + VISIBLE, 나머지는 CHUNK초 조각."""
    g = np.full(len(t), "", dtype=object)
    prev = -np.inf
    for r in sorted(trials, key=lambda r: float(r["start_t"])):
        s_t, fe = float(r["start_t"]), float(r["first_exposure_t"])
        g[(t >= max(prev, s_t - TRIAL_PAD)) & (t < fe + E.VISIBLE)] = f"{name}/{tk}/시행{r['trial_no']}"
        prev = fe + E.VISIBLE
    rest = g == ""
    g[rest] = [f"{name}/{tk}/조각{int(x)}" for x in (t[rest] - t[0]) // CHUNK]
    return g


def load(sessions=SESSIONS, root=DATA_ROOT):
    takes = []
    for key, labels in sessions.items():
        s = root / key          # key가 전체 경로여도 된다(m2.py --test)
        name = s.name
        t0 = time.perf_counter()
        meta, data = E.load_session(s)
        rows = [] if meta["condition"] in EMPTY else check_pilot_rows(E.labels_for(s, labels))
        events = check_pilot_rows(s / "events.csv")
        people = check_pilot_rows(s / "people.csv") if (s / "people.csv").exists() else []
        if not people:
            print(f"  {name}: people.csv가 없어 다른 사람이 보인 시간을 빼지 못합니다.")
        for tk, (t, f, _, ms) in data.items():
            cls = E.frame_classes(s, tk, t, events, rows, people)
            if meta["condition"] in EMPTY:
                cls[(t - t[0] < EMPTY_TRIM) | (t[-1] - t < EMPTY_TRIM)] = "제외"
            trials = [r for r in rows if r["take"] == tk and r["invalid"] != "1" and r["status"] == "ok"]
            y = np.full(len(t), -1)
            y[np.isin(cls, E.NEGATIVE)] = 0
            for r in trials:
                fe = float(r["first_exposure_t"])
                y[(t >= fe - POS) & (t < fe)] = 1
            X = inputs(f)
            y[np.isnan(X).any(1)] = -1
            takes.append({"session": name, "condition": meta["condition"], "take": tk, "t": t, "f": f, "cls": cls,
                          "trials": trials, "y": y, "X": X, "group": groups(name, tk, t, trials), "ms": ms,
                          "events": [e for e in events if e["take"] == tk]})
        n = [tk for tk in takes if tk["session"] == name]
        print(f"  {name} ({meta['condition']}): 녹화 {len(n)}개, 시행 {sum(len(tk['trials']) for tk in n)}회, "
              f"라벨 1 {sum((tk['y'] == 1).sum() for tk in n)}프레임, 라벨 0 {sum((tk['y'] == 0).sum() for tk in n)}프레임, "
              f"{time.perf_counter() - t0:.0f}초")
    return takes


def stack(takes, idx):
    X = np.concatenate([takes[i]["X"][takes[i]["y"] >= 0] for i in idx])
    y = np.concatenate([takes[i]["y"][takes[i]["y"] >= 0] for i in idx])
    return X, y


def as_data(takes, extra=None):
    """eval_m0.evaluate 입력. extra = {점수 이름: 녹화마다 점수 배열 목록}."""
    data = []
    for i, tk in enumerate(takes):
        f = {"z_mean": tk["f"]["z_mean"], "z_max": tk["f"]["z_max"]}
        for k, v in (extra or {}).items():
            f[k] = v[i]
        data.append((tk["session"], tk["t"], f, tk["cls"], tk["trials"]))
    return data


def fa_rate(r, kind):
    """시간당 오경보. kind = 평상시(대기·빈 장면) / 교란 / 전체."""
    cs = {"평상시": ["대기", "빈 장면"], "교란": ["교란"], "전체": E.NEGATIVE}[kind]
    h = sum(r[f"h_{c}"] for c in cs)
    return sum(r[f"fa_{c}"] for c in cs) / h if h else np.nan


def pick(res, target, kind):
    """기준 목록 결과 중 오경보율(kind)이 target 이하인 가장 낮은 기준."""
    ok = [r["k"] for r in res if fa_rate(r, kind) <= target]
    return min(ok) if ok else res[-1]["k"]


def pool(rows):
    """여러 겹(세션)의 결과를 합친다."""
    out = {k: sum(r[k] for r in rows) for k in ("trials", "approach_alarm", "detected_3s", "early_alarm", "alarm_seen", "alarm_lamp")}
    for c in E.NEGATIVE:
        out[f"fa_{c}"] = sum(r[f"fa_{c}"] for r in rows)
        out[f"h_{c}"] = sum(r[f"h_{c}"] for r in rows)
    leads = [x for r in rows for x in r["leads"]]
    out["lead_median"] = float(np.median(leads)) if leads else np.nan
    out["leads"] = leads
    return out


def loso(takes, targets=TARGETS):
    """세션 하나씩 빼기. 반환: 결과 행 목록, 녹화마다 겹 밖 M1 점수, 겹마다 모델."""
    names = list(dict.fromkeys(tk["session"] for tk in takes))
    rows, oof, models = [], [None] * len(takes), {}
    for test in names:
        tr = [i for i, tk in enumerate(takes) if tk["session"] != test]
        te = [i for i, tk in enumerate(takes) if tk["session"] == test]
        d = fit(*stack(takes, tr))
        models[test] = d
        m = M1Model(d)
        sc = [m.score(tk["f"]) for tk in takes]
        for i in te:
            oof[i] = sc[i]
        train = as_data([takes[i] for i in tr], {"m1": [sc[i] for i in tr]})
        test_data = as_data([takes[i] for i in te], {"m1": [sc[i] for i in te]})
        for key in NAMES:
            res = E.evaluate(train, ks=GRID[key], scores={key: key})
            for kind in ("평상시", "전체"):
                for target in targets:
                    thr = pick(res, target, kind)
                    out = E.evaluate(test_data, ks=[thr], scores={key: key}, keep_leads=True)[0]
                    rows.append({"test": test, "key": key, "kind": kind, "target": target, "thr": thr,
                                 "train_fa": fa_rate(next(r for r in res if r["k"] == thr), kind)} | out)
        print(f"  {test} 뺌: 학습 {len(stack(takes, tr)[1])}프레임")
    return rows, oof, models


def trial_cv(takes, n_splits=5, seed=0):
    """시행 단위 n겹. 반환: 녹화마다 겹 밖 M1 점수."""
    from sklearn.model_selection import StratifiedKFold
    allg = np.concatenate([tk["group"] for tk in takes])
    ally = np.concatenate([tk["y"] for tk in takes])
    ug, inv = np.unique(allg, return_inverse=True)
    gpos = np.zeros(len(ug), int)
    np.maximum.at(gpos, inv, (ally == 1).astype(int))
    fold_g = np.zeros(len(ug), int)
    for fi, (_, te) in enumerate(StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(ug, gpos)):
        fold_g[te] = fi
    fold = fold_g[inv]
    allX = np.concatenate([tk["X"] for tk in takes])
    score = np.full(len(ally), np.nan)
    for fi in range(n_splits):
        trm = (fold != fi) & (ally >= 0)
        m = M1Model(fit(allX[trm], ally[trm]))
        te = fold == fi
        score[te] = m.score_x(allX[te])
    cut = np.cumsum([0] + [len(tk["t"]) for tk in takes])
    return [score[cut[i]:cut[i + 1]] for i in range(len(takes))]


def curves(takes, scores):
    """점수마다 기준을 훑어 오경보율-탐지 곡선. scores = {이름: (점수 키, 녹화마다 점수 목록 또는 None)}."""
    out = {}
    for label, (key, sc) in scores.items():
        data = as_data(takes, {key: sc} if sc is not None else None)
        res = E.evaluate(data, ks=GRID[key], scores={key: key})
        out[label] = [{"label": label, "k": r["k"], "detect": r["detected_3s"] / r["trials"],
                       "lead": r["lead_median"] if r["lead_median"] is not None else np.nan,
                       "fa_normal": fa_rate(r, "평상시"), "fa_disturb": fa_rate(r, "교란"), "fa_all": fa_rate(r, "전체"),
                       "early": r["early_alarm"]} for r in res]
    return out


def sweep_marks(name, root=DATA_ROOT):
    """정지 스윕 p마다 격자 평균이 첫 p 8~1초 전(빈 장면) 중앙값보다 몇 % 어두운가(어두우면 +). 기준선 갱신과 상관없이 원신호로 잰다."""
    s = root / name
    meta = json.loads((s / "session.json").read_text(encoding="utf-8"))
    events = check_pilot_rows(s / "events.csv")
    px = np.asarray(meta["regions"]["cell_pixels"], float)
    for tk in meta["takes"]:
        marks = sorted(float(e["t_perf"]) for e in events if e["event"] == "sweep" and e["take"] == str(tk["take"]))
        if not marks:
            continue
        t, lref, lc = from_frames(read_frames(s / tk["frames_csv"]), len(px))
        ratio = (lc @ LUMA) @ (px / px.sum()) / (lref @ LUMA)
        base = np.median(ratio[(t >= marks[0] - 8) & (t < marks[0] - 1)])
        depth = []
        for i, tp in enumerate(marks):
            end = min(tp + 3.0, marks[i + 1]) if i + 1 < len(marks) else tp + 3.0
            depth.append(100 * (1 - ratio[(t >= tp + 0.5) & (t <= end)].mean() / base))
        return depth
    return []


def trial_depth(takes, name):
    """시행마다 첫 노출 0.5초 전 격자 평균 drop(%)의 중앙값."""
    v = []
    for tk in takes:
        if tk["session"] != name:
            continue
        for r in tk["trials"]:
            i = int(np.searchsorted(tk["t"], float(r["first_exposure_t"]) - 0.5))
            v.append(100 * tk["f"]["drop_mean"][min(i, len(tk["t"]) - 1)])
    return float(np.nanmedian(v)) if v else np.nan


def write_csv(path, rows, fields=None):
    rows = [{k: v for k, v in r.items() if k != "leads"} for r in rows]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0].keys()), extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def fmt_lead(x):
    return f"{x:4.2f}초" if x == x else "  -  "


def report_loso(rows, out_dir):
    print("\n[세션 하나씩 빼기] 기준은 학습 6세션에서 목표 오경보율에 맞춰 정하고, 뺀 세션에 그대로 썼다. 7세션을 합친 값")
    print("  맞춘 것             목표   방법                 탐지(첫 노출 전 3초)   리드 중앙값   3초보다 이른 경보   "
          "오경보 평상시(시간당)   교란(시간당)")
    summary = []
    for kind in ("평상시", "전체"):
        for target in TARGETS:
            for key, name in NAMES.items():
                p = pool([r for r in rows if r["kind"] == kind and r["target"] == target and r["key"] == key])
                normal = p["fa_대기"] + p["fa_빈 장면"]
                hn = p["h_대기"] + p["h_빈 장면"]
                summary.append({"kind": kind, "target": target, "key": key, "method": name, **p,
                                "fa_normal": normal, "fa_normal_per_h": normal / hn if hn else np.nan,
                                "fa_disturb_per_h": p["fa_교란"] / p["h_교란"] if p["h_교란"] else np.nan})
                s = summary[-1]
                print(f"  {kind + ' 오경보':<16} {target:4d}/h   {name:<14} {p['detected_3s']:4d}/{p['trials']} "
                      f"({100 * p['detected_3s'] / p['trials']:5.1f}%)      {fmt_lead(p['lead_median'])}        {p['early_alarm']:4d}"
                      f"             {normal:4d} ({s['fa_normal_per_h']:5.1f})        {p['fa_교란']:4d} ({s['fa_disturb_per_h']:6.1f})")
            print()
    write_csv(out_dir / "m1_loso_summary.csv", summary)
    write_csv(out_dir / "m1_loso.csv", rows)
    return summary


MAP_METHODS = {"m0_k12": ("z_mean", 12.0, "M0 격자 평균 k 12"), "m0_k20": ("z_mean", 20.0, "M0 격자 평균 k 20")}


def report_sessions(takes, rows, oof_loso, out_dir, kind="평상시", target=MAIN_TARGET):
    """조건 지도용: 모든 세션에 같은 기준을 쓴다(세션마다 기준이 다르면 조건끼리 비교가 안 된다).
    M0는 k 12·20, M1은 세션 하나씩 빼기 겹 밖 점수 + 겹마다 학습 세션에서 고른 기준(kind target/h)의 중앙값."""
    m1_thr = float(np.median([r["thr"] for r in rows if r["key"] == "m1" and r["kind"] == kind and r["target"] == target]))
    methods = MAP_METHODS | {"m1": ("m1", m1_thr, f"M1 로지스틱 {m1_thr:.2f}")}
    print(f"[조건별] 모든 세션에 같은 기준: {', '.join(v[2] for v in methods.values())} "
          f"(M1은 겹 밖 점수, 기준 = 겹마다 {kind} {target}/h로 고른 값의 중앙값)")
    print("  세션                      조건   정지 스윕 위치 8   시행 깊이   " + "   ".join(f"{v[2]:<22}" for v in methods.values()))
    out = []
    for name in dict.fromkeys(tk["session"] for tk in takes):
        idx = [i for i, tk in enumerate(takes) if tk["session"] == name]
        cond = takes[idx[0]]["condition"]
        marks = sweep_marks(name)
        use = SWEEP_POS.get(name, [8])
        sweep8 = float(np.mean([marks[m - 1] for m in use if m <= len(marks)])) if marks else np.nan
        row = {"session": name, "condition": cond, "sweep8_pct": sweep8, "sweep_marks": " ".join(f"{x:.2f}" for x in marks),
               "trial_depth_pct": trial_depth(takes, name)}
        data = as_data([takes[i] for i in idx], {"m1": [oof_loso[i] for i in idx]})
        cells = []
        for mk, (key, thr, label) in methods.items():
            r = E.evaluate(data, ks=[thr], scores={key: key})[0]
            row[f"{mk}_detect"] = r["detected_3s"] / r["trials"]
            row[f"{mk}_lead"] = r["lead_median"] if r["lead_median"] is not None else np.nan
            row[f"{mk}_fa_normal"] = r["fa_대기"] + r["fa_빈 장면"]
            row[f"{mk}_fa_disturb"] = r["fa_교란"]
            row["trials"] = r["trials"]
            cells.append(f"{r['detected_3s']:2d}/{r['trials']:2d} {fmt_lead(row[f'{mk}_lead'])} 오{row[f'{mk}_fa_normal']}/{row[f'{mk}_fa_disturb']}")
        out.append(row)
        print(f"  {name:<25} {cond:<5} {sweep8:7.2f}%          {row['trial_depth_pct']:6.2f}%    " + "   ".join(f"{c:<22}" for c in cells))
    print("  (칸: 탐지/시행, 리드 중앙값, 오경보 평상시/교란 횟수)")
    write_csv(out_dir / "m1_conditions.csv", out)
    return out, methods


def save_plots(curve, cond, methods, out_dir):
    if plt is None:
        return
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    for label, pts in curve.items():
        pts = [p for p in pts if p["fa_normal"] == p["fa_normal"]]
        x = np.array([p["fa_normal"] for p in pts])
        ax[0].plot(np.maximum(x, 0.5), [100 * p["detect"] for p in pts], ".-", ms=3, lw=1, label=label)
        ax[1].plot(np.maximum([p["fa_all"] for p in pts], 0.5), [100 * p["detect"] for p in pts], ".-", ms=3, lw=1, label=label)
        ax[2].plot(np.maximum(x, 0.5), [p["lead"] for p in pts], ".-", ms=3, lw=1, label=label)
    for a, xl, yl in ((ax[0], "평상시(대기·빈 장면) 오경보, 시간당", "탐지율(첫 노출 전 3초 안, %)"),
                      (ax[1], "전체(교란 포함) 오경보, 시간당", "탐지율(%)"),
                      (ax[2], "평상시 오경보, 시간당", "리드 중앙값(초)")):
        a.set_xscale("log")
        a.set_xlabel(xl + " (0은 0.5에 그림)")
        a.set_ylabel(yl)
        a.grid(alpha=0.3, which="both")
        a.axvline(MAIN_TARGET, color="#888", ls="--", lw=0.8)
    ax[0].legend(fontsize=8)
    ax[0].set_title("오경보율-탐지 곡선(겹 밖 점수, 120회)")
    fig.tight_layout()
    fig.savefig(out_dir / "m1_curve.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    for j, (xk, xl) in enumerate((("sweep8_pct", "정지 스윕 위치 8 그림자 깊이(%)"), ("trial_depth_pct", "시행 깊이: 첫 노출 0.5초 전 격자 평균 감소(%)"))):
        for i, (yk, yl, scale) in enumerate((("detect", "탐지율(%)", 100), ("lead", "리드 중앙값(초)", 1))):
            a = ax[i, j]
            for n, (mk, (_, _, label)) in enumerate(methods.items()):
                xs = [c[xk] for c in cond]
                ys = [scale * c[f"{mk}_{yk}"] for c in cond]
                a.plot(xs, ys, "o", ms=7, label=label, color=f"C{n}")
            for c in cond:
                a.annotate(c["condition"] + ("·보충" if c["session"] == "20261029_1025_hallA_B" else ""),
                           (c[xk], scale * c[f"m1_{yk}"]), fontsize=8, xytext=(4, 4), textcoords="offset points")
            a.set_xlabel(xl)
            a.set_ylabel(yl)
            a.grid(alpha=0.3)
    ax[0, 0].legend(fontsize=8)
    fig.suptitle("조건 지도 첫 버전: 모든 세션에 같은 기준, 점 하나 = 세션 하나(12회 또는 24회)")
    fig.tight_layout()
    fig.savefig(out_dir / "m1_condition_map.png", dpi=110)
    plt.close(fig)


def report_model(d, title):
    print(f"\n[{title}] 표준화한 입력의 계수(클수록 '곧 보인다' 쪽)")
    for k, c in sorted(zip(INPUTS, d["coef"]), key=lambda x: -abs(x[1])):
        print(f"  {k:<10} {c:+7.3f}")
    print(f"  절편 {d['intercept']:+.3f}")


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")
    p = argparse.ArgumentParser(description="M1(로지스틱) 학습·평가, 조건 지도")
    p.add_argument("--root", default=str(DATA_ROOT), help="세션 폴더들이 있는 곳")
    p.add_argument("--out", default=str(DATA_ROOT / "m1_results"), help="결과 폴더")
    p.add_argument("--save-model", action="store_true", help="전체로 학습한 모델을 recorder/m1_model.json에 저장")
    a = p.parse_args()
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print("세션 읽기·특징 계산")
    takes = load(SESSIONS, Path(a.root))
    print("\n세션 하나씩 빼기(7겹)")
    rows, oof_loso, models = loso(takes)
    report_loso(rows, out_dir)
    cond, methods = report_sessions(takes, rows, oof_loso, out_dir)
    print("\n시행 단위 5겹(곡선용)")
    oof_trial = trial_cv(takes)
    curve = curves(takes, {"M0 격자 평균": ("z_mean", None), "M0 가장 어두운 칸": ("z_max", None),
                           "M1 (시행 5겹)": ("m1", oof_trial), "M1 (세션 빼기)": ("m1", oof_loso)})
    write_csv(out_dir / "m1_curve.csv", [p for pts in curve.values() for p in pts])
    print("  곡선에서 평상시 오경보 시간당 3·6·12회 이하가 되는 가장 낮은 기준의 탐지율(같은 데이터로 기준을 고른 낙관적 값)")
    for label, pts in curve.items():
        cells = []
        for target in TARGETS:
            ok = [q for q in pts if q["fa_normal"] <= target]
            q = min(ok, key=lambda q: q["k"]) if ok else None
            cells.append(f"{target:2d}/h: {100 * q['detect']:5.1f}% 리드 {fmt_lead(q['lead'])} 교란 {q['fa_disturb']:5.0f}/h" if q else f"{target}/h: -")
        print(f"  {label:<16} " + "   ".join(cells))
    save_plots(curve, cond, methods, out_dir)
    full = fit(*stack(takes, range(len(takes))))
    report_model(full, "전체 7세션으로 학습한 M1")
    if a.save_model:
        m = M1Model(full)
        data = as_data(takes, {"m1": [m.score(tk["f"]) for tk in takes]})
        res = E.evaluate(data, ks=GRID["m1"], scores={"m1": "m1"})
        full["thresholds"] = {f"평상시 {t}/h": pick(res, t, "평상시") for t in TARGETS}
        full["trained_on"] = SESSIONS
        full["made"] = datetime.now().isoformat(timespec="seconds")
        full["note"] = "m1.py --save-model. 기준(thresholds)은 학습 데이터에서 고른 값이라 낙관적이다. 실시간 시연용."
        MODEL_PATH.write_text(json.dumps(full, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"모델: {MODEL_PATH} (기준 {full['thresholds']})")
    print(f"\n결과 폴더: {out_dir} ({time.perf_counter() - t0:.0f}초)")


if __name__ == "__main__":
    main()
