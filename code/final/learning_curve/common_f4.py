r"""F4(합성 데이터로 더 학습시키기) 공통. 저장소·C:\shadow_data는 읽기만(바이트코드 끔). 캐시·결과는 final_aug/ 아래만.
녹화 원자료는 11/20 final_busy/cache/takes.pkl(같은 세션·라벨·구간)을 읽어 쓴다."""
import sys
sys.dont_write_bytecode = True
import pickle
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO = Path(r"<local path>")
sys.path.insert(0, str(REPO))
import eval_m0 as E          # noqa: E402
import features as F         # noqa: E402
import m1                    # noqa: E402
import features_v2 as FV     # noqa: E402

for s in (sys.stdout, sys.stderr):
    s.reconfigure(errors="replace")

BUSY = HERE.parent / "final_busy"
TAKES_PKL = BUSY / "cache" / "takes.pkl"
CACHE = HERE / "cache"
OUT = HERE / "out"
NAMES = list(m1.SESSIONS)
LUMA = F.LUMA
EXTRA_IN = ["drop_mean", "drop_max", "ref_drop", "abs_drop", "lsig", "z_long", "zabs_long"]
INPUTS_A = list(m1.INPUTS)                 # 지금 M2 입력 12개
INPUTS_B = INPUTS_A + EXTRA_IN             # 원시 d·장기 σ 추가 19개
G_LIST = [0.5, 1, 2, 3, 4, 6, 8]


def load_takes():
    with open(TAKES_PKL, "rb") as fh:
        return pickle.load(fh)


def labels(tk, f):
    """m1.load와 같은 학습 라벨(6-2): 1 = 첫 노출 직전 1초, 0 = 대기·빈 장면·교란, -1 = 안 씀(NaN 입력 포함)."""
    t, cls = tk["t"], tk["cls"]
    y = np.full(len(t), -1, np.int8)
    y[np.isin(cls, E.NEGATIVE)] = 0
    for r in tk["trials"]:
        fe = float(r["first_exposure_t"])
        y[(t >= fe - m1.POS) & (t < fe)] = 1
    X = m1.inputs(f)
    y[np.isnan(X).any(1)] = -1
    return y


def xmat(f, inputs):
    """입력 행렬. INPUTS_A는 m1.inputs와 같은 변환(slog·무게중심 채움), 추가 입력은 그대로(랜덤포레스트는 단조 변환에 무관)."""
    X = m1.inputs(f)
    if inputs == INPUTS_A:
        return X.astype(np.float32)
    ext = [np.asarray(f[k], float) for k in inputs[len(INPUTS_A):]]
    return np.column_stack([X] + ext).astype(np.float32)


def smooth5(a):
    k = np.ones(5) / 5
    if a.ndim == 1:
        return np.convolve(np.pad(a, 2, mode="edge"), k, "valid")
    return np.stack([np.convolve(np.pad(a[:, c], 2, mode="edge"), k, "valid") for c in range(a.shape[1])], 1)


def donors_for(takes):
    """inject.py와 같은 기증 시행 배율(세션마다, takes 순서)."""
    donors = {}
    for tk in takes:
        t = tk["t"]
        yc, yr = tk["lc"] @ LUMA, tk["lref"] @ LUMA
        for r in tk["trials"]:
            s, fe = float(r["start_t"]), float(r["first_exposure_t"])
            b0, b1 = np.searchsorted(t, s - 2.5), np.searchsorted(t, s - 0.5)
            i0, i1 = np.searchsorted(t, s - 0.5), np.searchsorted(t, fe)
            mc = smooth5(yc[i0:i1] / yc[b0:b1].mean(0))
            mr = smooth5(yr[i0:i1] / yr[b0:b1].mean())
            donors.setdefault(tk["session"], []).append(dict(tau=t[i0:i1] - s, mc=mc, mr=mr, walk=fe - s,
                                                              id=f"{tk['take']}/{r['trial_no']}"))
    return donors


def save(obj, path):
    with open(path, "wb") as fh:
        pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)


def load(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)
