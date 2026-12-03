# writes the 7 job lines (smoke + 3 bundles x 2 materials) from the committed 1.1/prereg/factmerge.json
import json
import sys
from pathlib import Path

REPO, OUT, COMMIT_NOTE = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
sel = json.loads((REPO / "1.1/prereg/factmerge.json").read_text())
CODE = "code/mergescale_04533e6 | 04533e6ae6c70fd7a88b3e9424b4f7dcfa167f7d | 407b3360654b5cece8edc29dcc409b400630b61be2f3a4a7a3b4a3bfbfead0ef"
POOL = "/data/daehan/Flexible_WSP/1.1/prereg/factmerge_{b}_{m}.json"
MAIN = ("--ta-lambdas 0.0625,0.125,0.25,0.5 --ties-densities 0.1,0.2 --ties-lambdas 1,1.5,2,3 --solo-test recorded "
        "--gram-mode mixed --cost-batches 1,4 --cost-queries 32 --cost-new-tokens 32 --cost-repeats 2 --gpu-cap-gib 30")
L = [f"# 12-03 4~12층 사실 편집으로 합치기 (결과 전 등록 12:2x; 사례·묶음 고정 1.1/prereg/factmerge.json, {COMMIT_NOTE}): "
     f"시험 실행(fmerge_smoke_ok) → 본 실행(fmerge_ok). 새 편집 학습 없음. pool은 cs103 절대 경로(코드 트리 밖)."]
L.append(f"1.1_FMERGE_smoke | fmerge_smoke_ok | {CODE} | --run-id 1.1_FMERGE_smoke --job 1.0/tools/regmean_check.py "
         f"--experiment 1.1_REGMEAN --kind check --smoke -- --scale --pool {POOL.format(b='b1', m='l412')} --scale-n 3 "
         f"--seeds 0 --cost-batches 1,4")
for b, cases in sel["bundles"].items():
    for m in ("l412", "l34"):
        rid = f"1.1_FMERGE_{b}_{m}"
        L.append(f"{rid} | fmerge_ok | {CODE} | --run-id {rid} --job 1.0/tools/regmean_check.py --experiment 1.1_REGMEAN "
                 f"--kind check -- --scale --scale-n {len(cases)} --seeds 0 --pool {POOL.format(b=b, m=m)} {MAIN}")
OUT.write_text("\n".join(L) + "\n")
print("\n".join(L))
