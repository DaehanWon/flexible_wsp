import re, sys, os
p = "1.0/ops/m13/v9_cs103.jobs"
L = open(p).read().split("\n")
def idx(name):
    hits = [i for i, l in enumerate(L) if l.startswith(name + " |")]
    assert len(hits) == 1, (name, hits)
    return hits[0]
names = lambda: [l.split(" |")[0] for l in L]
# 1) move V9Fn_cf1, ICEDEV_FC_b, T2_B, V9Fn_cf2 right after T2_A; move ICE_FC_b after ZSRE_cf1
def pop(name):
    i = idx(name); return L.pop(i)
moved = [pop("1.1_V9Fn_cf1"), pop("1.1_ICEDEV_FC_b"), pop("1.1_T2_B"), pop("1.1_V9Fn_cf2")]
i = idx("1.1_T2_A")
note = "# 12-03 07:3x order change after the hourly independent check (point 4): second model and the fresh-pair candidate move ahead; ICE original setting after zsRE cf1 (dev-tuned ICE is the stronger ICE row and stays first)"
L[i+1:i+1] = [note] + moved
icefb = pop("1.1_ICE_FC_b")
j = idx("1.1_ZSRE_cf1")
L[j+1:j+1] = [icefb]
# 2) V9FK_cf1..9 = same pairs as V9Fn_cfN, null-key arm (v9nk_auto, code 1a467d3), gate v9fk_ok (opened only if stage 1 passes), each right after V9Fn_cfN
nk = L[idx("1.1_V9NK_cf1")].split(" | ")
for n in range(1, 10):
    k = idx(f"1.1_V9Fn_cf{n}")
    f = L[k].split(" | ")
    args = f[5].replace(f"--run-id 1.1_V9Fn_cf{n}", f"--run-id 1.1_V9FK_cf{n}").replace("--arms v9n_auto", "--arms v9nk_auto")
    assert "v9nk_auto" in args and f"1.1_V9FK_cf{n}" in args
    L.insert(k + 1, " | ".join([f"1.1_V9FK_cf{n}", "v9fk_ok", nk[2], nk[3], nk[4], args]))
L.insert(idx("1.1_V9FK_cf1"), "# 12-03 07:3x null-key variant (v9nk) stage 2 on the 36 fresh pairs, same pairs as V9Fn; gate v9fk_ok opens only if stage 1 passes (16 seen pairs: NS_test +0.10 vs v9n, PS drop <= 0.05)")
tmp = p + ".tmp"
open(tmp, "w").write("\n".join(L))
os.replace(tmp, p)
for l in L:
    if re.match(r"1\.1_(ICE|ICEDEV|T2|V9F|V9Fn|V9FK|V9NM4T|ZSRE)_", l): print(l.split(" | ")[0], l.split(" | ")[1])
