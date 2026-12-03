import sys
sys.path.insert(0, "1.0/tools")
import torch
import lora_merge_check as L
import baseline_lora as BL
import regmean_check as R

rules, rows, t = L.load_ours("1.1_REGMEAN_test16", "regmean_ridge0.01")
print("ours rules", len(rules), sorted(rules))
print("ours rows", {v: len(m) for v, m in rows.items()})
sel, sk = L.load_lora_sessions(["1.1_LORA_lr2e4", "1.1_RANGE_lora_sfw1", "1.1_RANGE_lora_sfw2", "1.1_LORA_design11"], rules,
                               2e-4, 2, ["3c2af4b"])
print("found", [(s["rule"], s["entry"], s["scale"], s["step"], s["k"], s["dev_reward_final"], s["test_reward"]) for s in sel])
print("skipped", [(x["entry"], x.get("reason")) for x in sk])
print("smoke pick", [s["rule"] for s in L.S.smoke_pick(sel, 2)])
s0 = sel[0]
print("modules", len(s0["weights"]), "params", sum(a.numel() + b.numel() for a, b in s0["weights"].values()))

# tiny synthetic checks on the CPU
g = torch.Generator().manual_seed(0)
def fake(scale):
    w = {(n, l): (torch.randn(8, 12, generator=g), torch.randn(10, 8, generator=g)) for n in BL.TARGETS for l in range(2)}
    return {"weights": w, "scale": scale}
inc = [fake(2.0), fake(2.0), fake(2.0)]
cw, cs = L.concat_adapter(inc, "cpu")
x = torch.randn(5, 12, generator=g)
key = ("q_proj", 1)
lhs = cs * ((x @ cw[key][0].T) @ cw[key][1].T)
rhs = sum(s["scale"] * ((x @ s["weights"][key][0].T) @ s["weights"][key][1].T) for s in inc)
print("concat max abs diff", float((lhs - rhs).abs().max()))
D1, st1 = L.ties_build(inc[:1], 1.0, "cpu")
tau = inc[0]["scale"] * (inc[0]["weights"][key][1] @ inc[0]["weights"][key][0])
print("ties k=1 one rule == tau", float((D1[key] - tau).abs().max()))
sd = L.solo_dense(inc[0], "cpu")
print("solo_dense == tau", float((sd[key] - tau).abs().max()))
D, st = L.ties_build(inc, 0.2, "cpu")
print("ties k=0.2 nonzero share", float((D[key] != 0).float().mean()), list(st.items())[0])
print("sign test", L.sign_test_keyed({"a": 1.0, "b": 0.5, "c": 0.2}, {"a": 0.5, "b": 0.5, "c": 0.1}))
