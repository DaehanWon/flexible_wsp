"""writes the gated AEFIX job lines (gate aefix_ok; rescoring lines gate aefix_cfp_ok) to aefix_jobs.txt
usage: python make_aefix_jobs.py <commit> <code hash> <pairs per job a> <pairs per job c> <out>"""
import sys

commit, chash, per_a, per_c, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
folder = f"code/aefix_{commit[:7]}"
CFP = ("code/cfp_ff5736c | ff5736cde1418cbec62586e9c3efca3942e74afb | "
       "6bf83541a66e8f37e68201eb25ac7c7c39954a4d08eef2f305f1d26c5047b934")
FCP1 = "counterfact_P103:3:2,counterfact_P103:8:3,counterfact_P106:19:2,counterfact_P106:26:3,counterfact_P108:9:2,counterfact_P108:10:3,counterfact_P127:7:2,counterfact_P127:10:3,counterfact_P136:29:2,counterfact_P136:32:3,counterfact_P138:5:2,counterfact_P138:10:3,counterfact_P140:9:2,counterfact_P140:10:3,counterfact_P1412:17:2,counterfact_P1412:24:3,counterfact_P159:4:2,counterfact_P159:5:3,counterfact_P17:10:2,counterfact_P17:11:3,counterfact_P176:4:2,counterfact_P176:5:3,counterfact_P178:5:2,counterfact_P178:6:3"
FCP2 = "counterfact_P19:10:2,counterfact_P19:11:3,counterfact_P27:11:2,counterfact_P27:13:3,counterfact_P276:10:2,counterfact_P276:11:3,counterfact_P30:3:2,counterfact_P30:4:3,counterfact_P36:3:2,counterfact_P36:4:3,counterfact_P364:5:2,counterfact_P364:15:3,counterfact_P37:5:2,counterfact_P37:6:3,counterfact_P39:16:2,counterfact_P39:18:3,counterfact_P407:5:2,counterfact_P407:6:3,counterfact_P413:8:2,counterfact_P413:15:3,counterfact_P495:17:2,counterfact_P495:18:3,counterfact_P641:2:2,counterfact_P641:4:3"
V9FN = ["counterfact_P103:15:6,counterfact_P103:18:7,counterfact_P106:45:6,counterfact_P106:50:7",
        "counterfact_P108:23:6,counterfact_P108:25:7,counterfact_P127:13:6,counterfact_P127:19:7",
        "counterfact_P136:81:6,counterfact_P136:86:7,counterfact_P140:31:6,counterfact_P140:36:7",
        "counterfact_P1412:49:6,counterfact_P1412:73:7,counterfact_P159:11:6,counterfact_P159:13:7",
        "counterfact_P17:17:6,counterfact_P17:18:7,counterfact_P176:9:6,counterfact_P176:12:7",
        "counterfact_P178:9:6,counterfact_P178:10:7,counterfact_P276:18:6,counterfact_P276:19:7",
        "counterfact_P36:9:6,counterfact_P36:11:7,counterfact_P37:14:6,counterfact_P37:17:7",
        "counterfact_P39:22:6,counterfact_P39:24:7,counterfact_P407:10:6,counterfact_P407:12:7",
        "counterfact_P413:31:6,counterfact_P413:34:7,counterfact_P641:9:6,counterfact_P641:12:7"]
SWH = ("selective_factual_withholding:8:6,selective_factual_withholding:0:7,selective_factual_withholding:9:8,"
       "selective_factual_withholding:1:9,selective_factual_withholding:4:4,selective_factual_withholding:2:5")


def chunks(pairs, n):
    return [pairs[i:i + n] for i in range(0, len(pairs), n)]


def line(rid, arms, pairs):
    return (f"{rid} | aefix_ok | {folder} | {commit} | {chash} | --run-id {rid} --job 1.0/tools/run_1_1_auto.py "
            f"--experiment 1.1_M1 --kind sweep -- --arms {arms} --rule-source description --pairs {','.join(pairs)}")


def cfp(rid):
    return (f"1.1_CFP_{rid} | aefix_cfp_ok | {CFP} | --run-id 1.1_CFP_{rid} --job 1.0/tools/cf_prob_rescore.py "
            f"--kind check -- --run-dir 1.0/runs/{rid}")


runs, cf_runs = [], []
p48 = FCP1.split(",") + FCP2.split(",")
# (a) the 48 pairs of 1.1_MEMIT_FCp_1/2: fixed AlphaEdit + fixed MEMIT, chat and plain-text editing formats
for fmt in ("chat", "plain"):
    for j, ch in enumerate(chunks(p48, per_a), 1):
        rid = f"1.1_AEFIX_F48{fmt[0]}_{j}"
        runs.append(line(rid, f"alphaedit_mo_{fmt}_ref,memit_mo_{fmt}_ref", ch))
        cf_runs.append(rid)
# (b) the 6 refusal pairs of 1.1_RANGE_aeref_swh
runs.append(line("1.1_AEFIX_swh", "alphaedit_mo_refuse_ref,memit_mo_refuse_ref", SWH.split(",")))
# (d) ZsRE: the 48 records of 1.1_ZSRE_cf1..6 (old arm alphaedit_plain05_ref), fixed AlphaEdit plain-text; a 2-pair smoke first
ZS = ["zsre:4620:0,zsre:9585:1,zsre:17679:2,zsre:9518:3,zsre:8182:4,zsre:14808:5,zsre:12759:6,zsre:9836:7",
      "zsre:8653:8,zsre:17901:9,zsre:7942:10,zsre:15955:11,zsre:14843:12,zsre:17633:13,zsre:11024:14,zsre:6888:15",
      "zsre:9893:16,zsre:635:17,zsre:8799:18,zsre:10570:19,zsre:3554:20,zsre:615:21,zsre:12337:22,zsre:11834:23",
      "zsre:3441:24,zsre:6905:25,zsre:7396:26,zsre:12828:27,zsre:5241:28,zsre:9806:29,zsre:7691:30,zsre:18510:31",
      "zsre:4753:32,zsre:18552:33,zsre:16622:34,zsre:423:35,zsre:1231:36,zsre:573:37,zsre:4523:38,zsre:13922:39",
      "zsre:11452:40,zsre:1635:41,zsre:9930:42,zsre:10178:43,zsre:12111:44,zsre:9597:45,zsre:15144:46,zsre:14283:47"]
pz = ",".join(ZS).split(",")
zs_runs = []
runs.append(line("1.1_AEFIX_zsre_smoke", "alphaedit_mo_plain_ref", pz[:2]).replace("--kind sweep --", "--kind sweep --smoke --"))
for j, ch in enumerate(chunks(pz, 24), 1):
    rid = f"1.1_AEFIX_ZS_{j}"
    runs.append(line(rid, "alphaedit_mo_plain_ref", ch))
    zs_runs.append(rid)
# (c) the 36 fresh pairs of 1.1_V9Fn_cf1..9: fixed AlphaEdit, chat and plain-text
p36 = ",".join(V9FN).split(",")
for j, ch in enumerate(chunks(p36, per_c), 1):
    rid = f"1.1_AEFIX_F36_{j}"
    runs.append(line(rid, "alphaedit_mo_chat_ref,alphaedit_mo_plain_ref", ch))
    cf_runs.append(rid)
hdr = ["# 12-03 AEFIX (branch daehanwon/1.1-aefix): MEMIT/AlphaEdit with values at the down_proj output (install fix for",
       "# Gemma's post-feedforward norm; baseline_memit.MO_ARMS). (a) the 48 pairs of 1.1_MEMIT_FCp_1/2, fixed AlphaEdit +",
       "# MEMIT, chat (F48c) and plain-text (F48p) editing formats; (b) the 6 refusal pairs of 1.1_RANGE_aeref_swh; (c) the",
       "# 36 fresh pairs of 1.1_V9Fn_cf1..9, fixed AlphaEdit chat + plain. Gate aefix_ok after the independent check;",
       "# (d) ZsRE 48 records (1.1_ZSRE_cf1..6), fixed AlphaEdit plain-text, after a 2-pair smoke. Rescoring (paper ES/PS/NS;",
       "# zsRE: zsre_rescore.py) behind aefix_cfp_ok, opened when the source runs are finished. Edit sessions measured",
       "# 26.5 GiB peak (max_memory_allocated), rescoring 10.1 GiB; 45-100 s per session."]
ZSP = ("code/zsre_d0e9b2c | d0e9b2c94985e404f351d75a08825eec24d97a2a | "
       "b6c2a8a3223cad281745aabc54cc4ad2e97df758fa22becefd77991759cbc764")
zsp = (f"1.1_AEFIX_ZSREP | aefix_cfp_ok | {ZSP} | --run-id 1.1_AEFIX_ZSREP --job 1.0/tools/zsre_rescore.py --kind check -- "
       + " ".join(f"--run-dir 1.0/runs/{r}" for r in zs_runs))
with open(out, "w") as f:
    f.write("\n".join(hdr + runs + [cfp(r) for r in cf_runs] + [zsp]) + "\n")
print(len(runs), "runs,", len(cf_runs), "rescoring lines")
