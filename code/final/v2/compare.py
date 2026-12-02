r"""out/<변형>/summary.json들을 나란히 표로. python compare.py v1 v2 v2_aug ..."""
import sys
sys.dont_write_bytecode = True
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
for s in (sys.stdout, sys.stderr):
    s.reconfigure(errors="replace")
V = sys.argv[1:]
S = {v: json.load(open(HERE / "out" / v / ("summary.json" if (HERE / "out" / v / "summary.json").exists() else "summary_e0.json"),
                       encoding="utf-8")) for v in V}


def e0(s):
    return f"{s['det']}·{s['lead']:.2f}·{s['fa_norm']}({s['fa_norm_h']:.1f}/h)·{s['fa_dist']}"


print("E0 (탐지/120·리드·평상시 오경보·교란 오경보)")
for k in ("M0 LOSO", "M0 k7", "M2 겹안겹", "M2 맞춤", "M2H 겹안겹", "M2H 맞춤"):
    print(f"  {k:<10} " + " | ".join(f"{v}: {e0(S[v]['E0'][k])}" for v in V))
print("기준: " + " | ".join(f"{v}: K0 {S[v]['K0']} KP {S[v]['KP']} PAIRP {S[v]['PAIRP']}" for v in V))
print("겹 쌍: " + " | ".join(f"{v}: {sorted(set(tuple(x) for x in S[v]['PAIR'].values()))}" for v in V))
print("S3 끝-0..5 (전체)")
for m in ("M0", "M2", "M2H"):
    print(f"  {m:<4} " + " | ".join(f"{v}: {S[v]['S3'][m]['pos']} ({S[v]['S3'][m]['total'][0]}/{S[v]['S3'][m]['total'][1]})" for v in V))
print("3상태 자연(놓침·직전모름·D0 | 안전% 평상시/교란)")
for m in ("M0", "M2", "M2H"):
    for cn in ("none", "U2", "Ua", "U2a"):
        print(f"  {m:<4}{cn:<5} " + " | ".join(
            f"{v}: {S[v]['three'][f'{m}_{cn}']['miss']}·{S[v]['three'][f'{m}_{cn}']['miss_unk']}·{S[v]['three'][f'{m}_{cn}']['D0']} "
            f"{S[v]['three'][f'{m}_{cn}']['safe_평상시']:.1f}/{S[v]['three'][f'{m}_{cn}']['safe_교란']:.1f}" for v in V))
if all("S1" in S[v] for v in V):
    print("대조 %")
    for m in ("M0", "M2", "M2H"):
        print(f"  {m:<4} " + " | ".join(f"{v}: {100 * S[v]['control'][m]['det']:.1f}" for v in V))
    for typ in ("walker", "other", "disturb", "ALL"):
        print(f"S1 {typ} % g=0.5,1,2,3,4,6,8")
        for m in ("M0", "M2", "M2H"):
            print(f"  {m:<4} " + " | ".join(
                f"{v}: " + "/".join(f"{100 * S[v]['S1'][f'{typ}_{g}'][m]['det']:.0f}" for g in (0.5, 1, 2, 3, 4, 6, 8)) for v in V))
    print("S1 g<=4 놓침 / 직전 안전(none/U2/Ua/U2a)")
    for typ in ("walker", "other", "disturb"):
        for m in ("M2", "M2H"):
            print(f"  {typ:<8}{m:<4} " + " | ".join(
                f"{v}: {S[v]['S1'][f'{typ}_le4'][m]['miss']}/{S[v]['S1'][f'{typ}_le4'][m]['n']} "
                + "/".join(str(S[v]['S1'][f'{typ}_le4'][m][f'miss_safe_{cn}']) for cn in ("none", "U2", "Ua", "U2a")) for v in V))
    print("S4 % (원래 경보 없던 창만) | 놓침, 직전 안전 none/U2/Ua/U2a")
    for m in ("M0", "M2", "M2H"):
        print(f"  {m:<4} " + " | ".join(
            f"{v}: {100 * S[v]['S4'][m]['det']:.1f} ({100 * S[v]['S4'][m]['det_hostfree']:.1f}) | {S[v]['S4'][m]['miss']}, "
            + "/".join(str(S[v]['S4'][m][f'miss_safe_{cn}']) for cn in ("none", "U2", "Ua", "U2a")) for v in V))
    print("S2 /120 d=0.5/1/2%")
    for m in ("M0", "M2", "M2H"):
        print(f"  {m:<4} " + " | ".join(f"{v}: " + "/".join(str(S[v]['S2'][d][m][0]) for d in ("0.005", "0.01", "0.02")) for v in V))
