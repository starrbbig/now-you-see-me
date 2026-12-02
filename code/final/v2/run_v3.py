r"""v3 = 잠근 v2(v2nb8)와 같은 평가를 하되, 학습 데이터에만 11/24 R1~R6 녹화를 더한다(CLAUDE.md 10번 11/27 v3 계획).
    python run_v3.py      (결과: out\v3\)

run_int.py를 고치지 않고, 그 소스를 읽어 아래 '바꾸는 곳'만 바꿔 실행한다(run_int_rbf.py와 같은 방식).
그래서 특징 추출기(v2), 모델(랜덤포레스트), 기준 고르는 규칙(겹안겹, 평상시 12/h), M2H 쌍 고르기, 합성 시험이 v2와 한 줄도 다르지 않다.
다른 점은 train_rows(): 어느 겹이든 학습 행에 R 녹화(build_raw_r.py 라벨)를 항상 더한다. R은 시험·기준 고르기에는 쓰지 않는다.
즉 120회 성능은 v2와 같은 7세션 엄격 교차검증이고, 겹마다 학습 데이터만 R만큼 늘어난다.
처음 보는 데이터(E·EL, P2, 앞으로 P2 촬영)는 읽지 않는다.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "run_int.py"

R_LOAD = '''# ---------------- v3: 11/24 R 녹화(학습 전용, build_raw_r.py) ----------------
import build_raw_r as BR  # noqa: E402
RT = BR.load_raw_r()
frp = CACHE / f"feat_r_{NAME}.pkl"
if frp.exists():
    frc = pickle.load(open(frp, "rb"))
else:
    frc = [FI.run(r["t"], r["lref"], r["lc"], r["px"], r["glob"], **CFG)[0] for r in RT]
    pickle.dump(frc, open(frp, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
EXTRA = []
for r, f in zip(RT, frc):
    Xr = m1.inputs(f)
    yr = np.asarray(r["y_rule"]).copy()
    yr[np.isnan(Xr).any(1)] = -1
    EXTRA.append({"session": r["session"], "X": Xr[yr >= 0], "y": yr[yr >= 0]})
say(f"v3 추가 학습: R 녹화 {len(RT)}개, 행 {sum(len(e['y']) for e in EXTRA)}(라벨1 {sum(int(e['y'].sum()) for e in EXTRA)}) {el()}")


def train_rows(sess):'''

REPLACE = [
    # 1. 결과 폴더 out\v3
    ('OUT = HERE / "out" / TAG', 'OUT = HERE / "out" / "v3"'),
    # 2. R 녹화 읽기(train_rows 바로 앞)
    ('def train_rows(sess):', R_LOAD),
    # 3. 학습 행에 R을 항상 더함
    ('''                Xs.append(a["X"]), ys.append(a["y"])
    return np.concatenate(Xs), np.concatenate(ys)''',
     '''                Xs.append(a["X"]), ys.append(a["y"])
    for e in EXTRA:   # run_v3: 11/24 R(학습 전용)
        Xs.append(e["X"]), ys.append(e["y"])
    return np.concatenate(Xs), np.concatenate(ys)'''),
    # 4. 기록에 모델 이름
    ('say(f"변형 {TAG} {CFG}")', 'say(f"변형 {TAG} {CFG} / v3: 7세션 + 11/24 R1~R6 학습(run_v3.py, R은 학습에만)")'),
    ('summary = {"variant": TAG,', 'summary = {"model": "v3 = v2nb8 + 11/24 R 학습", "variant": TAG,'),
    ('joblib.dump({"rf": rf_all,', 'joblib.dump({"model_kind": "v3 (v2nb8 + 11/24 R1~R6 학습)", "rf": rf_all,'),
]

if "--aug" in sys.argv:
    sys.exit("v3는 증강 없이 돈다(11/27 결정).")
src = SRC.read_text(encoding="utf-8")
for old, new in REPLACE:
    n = src.count(old)
    if n != 1:
        sys.exit(f"run_int.py에서 바꿀 곳을 1번이 아니라 {n}번 찾음: {old.splitlines()[0][:70]!r}. run_int.py가 바뀌었는지 확인하세요.")
    src = src.replace(old, new)
sys.argv = [str(SRC), "v2nb8"]
code = compile(src, f"{SRC} [v3로 바꿈]", "exec")
exec(code, {"__name__": "__main__", "__file__": str(SRC)})
