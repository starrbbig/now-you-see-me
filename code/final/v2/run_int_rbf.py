r"""run_int.py와 같은 평가를 랜덤포레스트 대신 커널 로지스틱(rbf)으로 돌린다.
    python run_int_rbf.py <v1|v2nb8|...>      (결과: out\<변형>_rbf\)

run_int.py를 고치지 않고, 그 소스를 읽어 아래 '바꾸는 곳'만 바꿔 실행한다.
그래서 특징 추출기(v2 되돌리기·붙잡기), 라벨, 기준 고르는 절차(겹안겹, 평상시 12/h), M2H 쌍 고르기, 3상태('모름'),
합성 시험(S1~S4)이 run_int.py와 한 줄도 다르지 않다. run_int.py가 바뀌면 이 파일도 자동으로 따라간다.
바꾸는 곳이 run_int.py에서 사라지면(누가 고쳐서) 멈추고 알린다.

모델: recorder/m1nl.py의 rbf 그대로(11/21 미리 정한 설정, 결과 보고 바꾸지 않음)
  표준화 -> Nystroem RBF(대표 300개, gamma = 1/12, random_state 0) -> 로지스틱(C 1, 균형 가중)
  점수 = decision_function(로그 오즈), 기준 격자 = m1nl.GRID(-10~40). M2H 쌍의 k2 격자도 같은 격자.
결과 표·json의 'M2', 'M2H' 이름은 그대로 두었다(compare.py가 같은 형식으로 읽게). 이 폴더에서는 M2 = rbf, M2H = rbf + 붙잡기 규칙.
처음 보는 데이터(E·EL, P2, 11/24 R)는 읽지 않는다(run_int.py와 같음, 7세션만).
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "run_int.py"

REPLACE = [
    # 1. 모델 학습: 랜덤포레스트 -> 커널 로지스틱
    ('''def fit_rf(X, y):
    from sklearn.ensemble import RandomForestClassifier
    ok = ~np.isnan(X).any(1)
    return RandomForestClassifier(n_estimators=m2.TREES, min_samples_leaf=m2.LEAF, class_weight="balanced_subsample",
                                  n_jobs=1, random_state=0).fit(X[ok], y[ok])''',
     '''def fit_rf(X, y):   # run_int_rbf: 커널 로지스틱(m1nl.make("rbf"), 11/21 설정 그대로)
    ok = ~np.isnan(X).any(1)
    return m1nl.make("rbf").fit(X[ok], y[ok])'''),
    # 2. 점수: 로그 오즈(m1nl.score_x와 같음)
    ('''    p = rf.predict_proba(np.nan_to_num(X))[:, 1]
    s = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
    return np.where(np.isnan(X).any(1), np.nan, s)''',
     '''    s = rf.decision_function(np.nan_to_num(X))   # run_int_rbf: 로그 오즈
    return np.where(np.isnan(X).any(1), np.nan, s)'''),
    # 3. m1nl 불러오기, rbf 점수 격자
    ('import features_int as FI    # noqa: E402',
     'import features_int as FI    # noqa: E402\nimport m1nl                  # noqa: E402  (run_int_rbf)\nRBF_GRID = m1nl.GRID'),
    # 4. 기준 격자(겹 기준·맞춤 기준) = rbf 격자
    ('ks=m2.GRID', 'ks=RBF_GRID'),
    # 5. M2H 쌍의 k2 격자 = rbf 격자
    ('K2 = np.round(np.arange(-3.0, 10.01, 0.1), 2)', 'K2 = RBF_GRID'),
    # 6. 결과 폴더 out\<변형>_rbf
    ('OUT = HERE / "out" / TAG', 'OUT = HERE / "out" / (TAG + "_rbf")'),
    # 7. 기록에 모델 이름
    ('say(f"변형 {TAG} {CFG}")', 'say(f"변형 {TAG} {CFG} / 모델: 커널 로지스틱 rbf (표의 M2·M2H 자리 = rbf, run_int_rbf.py)")'),
    ('summary = {"variant": TAG,', 'summary = {"model": "rbf (m1nl.make)", "variant": TAG,'),
    ('joblib.dump({"rf": rf_all,', 'joblib.dump({"model_kind": "rbf (m1nl.make, 11/21 설정)", "rf": rf_all,'),
]
EXPECT = {"ks=m2.GRID": 2}

src = SRC.read_text(encoding="utf-8")
for old, new in REPLACE:
    n = src.count(old)
    want = EXPECT.get(old, 1)
    if n != want:
        sys.exit(f"run_int.py에서 바꿀 곳을 {want}번이 아니라 {n}번 찾음: {old.splitlines()[0][:70]!r}. run_int.py가 바뀌었는지 확인하세요.")
    src = src.replace(old, new)
if "--aug" in sys.argv:
    sys.exit("--aug(증강)는 rbf로 돌리지 않는다(보조 판은 랜덤포레스트만).")
code = compile(src, f"{SRC} [rbf로 바꿈]", "exec")
exec(code, {"__name__": "__main__", "__file__": str(SRC)})
