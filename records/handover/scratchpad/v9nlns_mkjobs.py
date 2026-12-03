# python3 v9nlns_mkjobs.py <full commit> <code hash> <out file>: the v9nLns job lines (format of 1.0/ops/m13/v9_cs103.jobs)
import sys

commit, chash, out = sys.argv[1], sys.argv[2], sys.argv[3]
code = f"code/v9nLns_{commit[:7]}"
P24 = {
    "cf1": "counterfact_P103:11:4,counterfact_P103:12:5,counterfact_P106:30:4,counterfact_P106:38:5,counterfact_P108:12:4,counterfact_P108:18:5,counterfact_P127:11:4,counterfact_P127:12:5",
    "cf2": "counterfact_P136:60:4,counterfact_P136:75:5,counterfact_P138:16:4,counterfact_P138:17:5,counterfact_P140:11:4,counterfact_P140:16:5,counterfact_P1412:25:4,counterfact_P1412:39:5",
    "ae1": "counterfact_P159:8:4,counterfact_P159:9:5,counterfact_P17:13:4,counterfact_P17:15:5",
    "ae2": "counterfact_P176:6:4,counterfact_P176:7:5,counterfact_P178:7:4,counterfact_P178:8:5",
}
F36 = {
    "F1": "counterfact_P108:23:6,counterfact_P108:25:7,counterfact_P127:13:6,counterfact_P127:19:7",
    "F2": "counterfact_P136:81:6,counterfact_P136:86:7,counterfact_P140:31:6,counterfact_P140:36:7",
    "F3": "counterfact_P1412:49:6,counterfact_P1412:73:7,counterfact_P159:11:6,counterfact_P159:13:7",
    "F4": "counterfact_P17:17:6,counterfact_P17:18:7,counterfact_P176:9:6,counterfact_P176:12:7",
    "F5": "counterfact_P178:9:6,counterfact_P178:10:7,counterfact_P276:18:6,counterfact_P276:19:7",
    "F6": "counterfact_P36:9:6,counterfact_P36:11:7,counterfact_P37:14:6,counterfact_P37:17:7",
    "F7": "counterfact_P39:22:6,counterfact_P39:24:7,counterfact_P407:10:6,counterfact_P407:12:7",
    "F8": "counterfact_P413:31:6,counterfact_P413:34:7,counterfact_P641:9:6,counterfact_P641:12:7",
    "F9": "counterfact_P103:15:6,counterfact_P103:18:7,counterfact_P106:45:6,counterfact_P106:50:7",
}
SMOKE = "counterfact_P103:11:4,counterfact_P106:30:4"
ARMS = {"V9NLNS": "v9nLns_auto", "V9NLNSP": "v9nLnsp_auto"}


def line(rid, gate, arm, pairs, smoke=False):
    return (f"{rid} | {gate} | {code} | {commit} | {chash} | --run-id {rid} --job 1.0/tools/run_1_1_auto.py "
            f"--experiment 1.1_M1 --kind sweep{' --smoke' if smoke else ''} -- --arms {arm} --rule-source description "
            f"--pairs {pairs}")


L = []
for tag, arm in ARMS.items():
    L.append(line(f"1.1_{tag}_smoke", "v9nlns_smoke_ok", arm, SMOKE, smoke=True))
for tag, arm in ARMS.items():
    for k, p in P24.items():
        L.append(line(f"1.1_{tag}_{k}", "v9nlns_ok", arm, p))
for k, p in F36.items():
    L.append(line(f"1.1_V9NLNS_{k}", "v9nlns_fresh_ok", ARMS["V9NLNS"], p))
assert sum(len(p.split(",")) for p in P24.values()) == 24 and sum(len(p.split(",")) for p in F36.values()) == 36
open(out, "w").write("\n".join(L) + "\n")
print(f"{len(L)} lines -> {out}")
