r"""비선형 로지스틱 학습·평가 (파이널, P2 전에 고정). 입력·학습 라벨·평가 구간·경보 규칙은 m1.py·m2.py와 같다.

왜: M1(로지스틱)이 M0·M2보다 못한 이유가 "특징을 더하기만 해서 조합을 못 잡는다"인지 시험한다.
모델 세 가지(설정은 미리 정한 흔한 값이고, 결과를 보고 고르지 않는다):
  lin   표준화 -> 로지스틱. 지금 M1과 같은 모델을 아래와 같은 평가로 다시 돌린 비교 기준
  poly  12개 특징 + 서로 곱한 항 + 제곱(2차, 90개) -> 표준화 -> 로지스틱. 어떤 조합이 중요한지 가중치로 읽힌다
  rbf   표준화 -> RBF 커널 근사(Nystroem, 대표 프레임 300개, gamma = 1/12) -> 로지스틱
  셋 다 C = 1, class_weight = "balanced"(양성이 적어서, M1과 같음). 점수 = 로그 오즈.
기준: m2.py와 같은 겹 안 겹. 바깥 7겹(세션 하나씩 빼기)마다, 학습 6세션 안에서 다시 세션 하나씩 빼기로 만든
  겹 밖 점수로 평상시 12/h 기준을 고른다. 2차 항이 90개라 학습한 세션에 점수를 후하게 줄 수 있어서다.
  테스트 세션으로는 기준을 고르지 않는다(6-5).

    python m1nl.py                  lin·poly·rbf 셋 다, 결과는 --out(기본 C:\shadow_data\m1nl_results)
    python m1nl.py --models poly    하나만
    python m1nl.py --save-model     rbf를 7세션 전체로 학습해 m1nl_rbf_model.joblib로 저장(P2 등 시험 전용, 기준은 7겹 겹 밖 점수에서)
7세션 데이터(C:\shadow_data\<세션>)가 다 있는 노트북에서 돌린다. m1.py·m2.py·저장된 모델은 건드리지 않는다.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

import eval_m0 as E
import m1
from m1 import DATA_ROOT, MAIN_TARGET, SESSIONS, as_data, fmt_lead, load, pick, pool, write_csv

MODELS = ("lin", "poly", "rbf")
GRID = np.round(np.arange(-10, 40.01, 0.1), 2)     # 점수 = 로그 오즈
C = 1.0
DEGREE = 2
NYSTROEM_N, GAMMA = 300, 1.0 / len(m1.INPUTS)


def make(kind):
    from sklearn.kernel_approximation import Nystroem
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler
    lr = LogisticRegression(C=C, class_weight="balanced", max_iter=5000)
    if kind == "lin":
        return make_pipeline(StandardScaler(), lr)
    if kind == "poly":
        return make_pipeline(PolynomialFeatures(DEGREE, include_bias=False), StandardScaler(), lr)
    return make_pipeline(StandardScaler(), Nystroem(kernel="rbf", gamma=GAMMA, n_components=NYSTROEM_N,
                                                    random_state=0), lr)


def fit(kind, X, y):
    return make(kind).fit(X, y)


def score_x(model, X):
    """로그 오즈. 기준선을 쌓는 중(NaN 입력)인 프레임은 NaN(경보 안 울림)."""
    bad = np.isnan(X).any(1)
    s = np.full(len(X), np.nan)
    if (~bad).any():
        s[~bad] = model.decision_function(X[~bad])
    return s


def oof_scores(kind, takes, names):
    """names 세션들끼리 세션 하나씩 빼기 겹 밖 점수(녹화 번호 -> 점수). m2.oof_scores와 같다."""
    out = {}
    for v in names:
        idx = [i for i, tk in enumerate(takes) if tk["session"] in names and tk["session"] != v]
        m = fit(kind, *m1.stack(takes, idx))
        for i, tk in enumerate(takes):
            if tk["session"] == v:
                out[i] = score_x(m, tk["X"])
    return out


def nested_loso(kind, takes, target=MAIN_TARGET):
    """m2.nested_loso와 같은 순서. 반환: 겹마다 결과 행, 녹화마다 겹 밖 점수."""
    names = list(dict.fromkeys(tk["session"] for tk in takes))
    rows, oof = [], [None] * len(takes)
    for test in names:
        t0 = time.perf_counter()
        inner = [n for n in names if n != test]
        inner_oof = oof_scores(kind, takes, inner)
        tr = [i for i, tk in enumerate(takes) if tk["session"] != test]
        res = E.evaluate(as_data([takes[i] for i in tr], {kind: [inner_oof[i] for i in tr]}), ks=GRID, scores={kind: kind})
        thr = pick(res, target, "평상시")
        m = fit(kind, *m1.stack(takes, tr))
        te = [i for i, tk in enumerate(takes) if tk["session"] == test]
        for i in te:
            oof[i] = score_x(m, takes[i]["X"])
        test_data = as_data([takes[i] for i in te], {kind: [oof[i] for i in te]})
        rows.append({"test": test, "model": kind, "target": target, "thr": thr}
                    | E.evaluate(test_data, ks=[thr], scores={kind: kind}, keep_leads=True)[0])
        print(f"  {kind}: {test} 뺌, 기준 {thr:.1f} ({time.perf_counter() - t0:.0f}초)", flush=True)
    return rows, oof


def report(kind, rows, out_dir):
    p = pool(rows)
    n, hn = p["fa_대기"] + p["fa_빈 장면"], p["h_대기"] + p["h_빈 장면"]
    print(f"\n[{kind}] 세션 하나씩 빼기, 평상시 {MAIN_TARGET}/h (기준은 겹 안 겹)")
    print(f"  탐지 {p['detected_3s']}/{p['trials']}   리드 중앙값 {fmt_lead(p['lead_median'])}   "
          f"오경보 평상시 {n}회 ({n / hn:.1f}/h)   교란 {p['fa_교란']}회 ({p['fa_교란'] / p['h_교란']:.1f}/h)")
    for r in rows:
        print(f"    {r['test']:<25} {r['detected_3s']:2d}/{r['trials']:2d}   기준 {r['thr']:.1f}")
    write_csv(out_dir / f"m1nl_{kind}_loso.csv", rows)
    return {"model": kind, "detected": p["detected_3s"], "trials": p["trials"], "lead_median": p["lead_median"],
            "fa_normal": n, "fa_normal_per_h": n / hn, "fa_disturb": p["fa_교란"]}


MODEL_PATH = Path(__file__).with_name("m1nl_rbf_model.joblib")


class NLModel:
    """저장한 비선형 로지스틱으로 점수(로그 오즈)를 낸다. 시험(free_eval 등)에서 m1.inputs(f) 출력에 바로 쓴다."""

    def __init__(self, obj):
        if obj["inputs"] != m1.INPUTS:
            raise ValueError("모델의 입력 목록이 m1.py INPUTS와 다릅니다. 다시 학습하세요.")
        self.model, self.d = obj["model"], obj

    @classmethod
    def load(cls, path=MODEL_PATH):
        import joblib
        return cls(joblib.load(path))

    def score_x(self, X):
        return score_x(self.model, np.atleast_2d(X))


def save_model(takes, kind="rbf", path=MODEL_PATH):
    """7세션 전체로 학습해 저장한다. 기준은 m2.py --save-model과 같이 7겹 세션 하나씩 빼기 겹 밖 점수에서 고른다."""
    import joblib
    from datetime import datetime
    names = list(dict.fromkeys(tk["session"] for tk in takes))
    all_oof = oof_scores(kind, takes, names)
    res = E.evaluate(as_data(takes, {kind: [all_oof[i] for i in range(len(takes))]}), ks=GRID, scores={kind: kind})
    obj = {"model": fit(kind, *m1.stack(takes, range(len(takes)))), "kind": kind, "inputs": m1.INPUTS,
           "settings": {"C": C, "degree": DEGREE, "nystroem_n": NYSTROEM_N, "gamma": GAMMA},
           "thresholds": {f"평상시 {t}/h": float(pick(res, t, "평상시")) for t in m1.TARGETS},
           "trained_on": SESSIONS, "made": datetime.now().isoformat(timespec="seconds"),
           "note": "m1nl.py --save-model. 설정은 미리 정한 값, 기준은 7세션 겹 밖 점수에서 고름. P2 등 시험 전용."}
    joblib.dump(obj, path, compress=3)
    print(f"\n모델: {path} (기준 {obj['thresholds']})")
    return obj


def top_terms(takes, k=10):
    """poly를 읽은 세션 전체로 학습했을 때 가중치가 큰 항(표준화 뒤라 크기끼리 비교할 수 있다). 해석용."""
    m = fit("poly", *m1.stack(takes, range(len(takes))))
    names = m[0].get_feature_names_out(m1.INPUTS)
    coef = m[-1].coef_[0]
    print("\n[poly] 읽은 세션 전체로 학습한 가중치 큰 항")
    for j in np.argsort(-np.abs(coef))[:k]:
        print(f"  {names[j]:<24} {coef[j]:+.2f}")


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")
    p = argparse.ArgumentParser(description="비선형 로지스틱(poly·rbf) 학습·평가")
    p.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    p.add_argument("--root", default=str(DATA_ROOT))
    p.add_argument("--out", default=str(DATA_ROOT / "m1nl_results"))
    p.add_argument("--save-model", action="store_true",
                   help="평가 없이 rbf를 7세션 전체로 학습해 recorder/m1nl_rbf_model.joblib에 저장(기준은 7겹 겹 밖 점수에서)")
    a = p.parse_args()
    if a.save_model:
        print("세션 읽기·특징 계산")
        save_model(load(SESSIONS, Path(a.root)))
        return
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print("세션 읽기·특징 계산")
    takes = load(SESSIONS, Path(a.root))
    summary = []
    for kind in a.models:
        print(f"\n{kind}: 세션 하나씩 빼기(7겹, 기준은 겹 안 6겹)")
        rows, _ = nested_loso(kind, takes)
        summary.append(report(kind, rows, out_dir))
    write_csv(out_dir / "m1nl_summary.csv", summary)
    if "poly" in a.models:
        top_terms(takes)
    print(f"\n결과 폴더: {out_dir} ({time.perf_counter() - t0:.0f}초)")


if __name__ == "__main__":
    main()
