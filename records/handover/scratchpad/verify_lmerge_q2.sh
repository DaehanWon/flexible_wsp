cd /data/daehan/Flexible_WSP
echo "== host memory (GiB)"
free -g | head -3
echo "== bf16 in-place write: how much of a LoRA weight change survives one rounding (CPU only, read only)"
CUDA_VISIBLE_DEVICES= python - <<'PY'
import glob, json, os
import numpy as np
import torch
from safetensors import safe_open
torch.set_num_threads(4)
snaps = glob.glob("/data/daehan/hf_home/hub/models--google--gemma-3-4b-it/snapshots/*/")
print("snapshots", snaps)
files = sorted(glob.glob(snaps[0] + "*.safetensors"))
idx = {}
for f in files:
    with safe_open(f, framework="pt") as z:
        for k in z.keys():
            idx[k] = f
print("n tensors", len(idx))
def w0(name, l):
    part = ("self_attn." if name in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp.") + name + ".weight"
    ks = [k for k in idx if k.endswith("layers.%d.%s" % (l, part)) and "vision" not in k]
    assert len(ks) == 1, ks
    with safe_open(idx[ks[0]], framework="pt") as z:
        return z.get_tensor(ks[0])
R = "1.0/runs"
cands = sorted(glob.glob(R + "/1.1_LORA_lr2e4/sessions/*")) + sorted(glob.glob(R + "/1.1_RANGE_lora_sfw1/sessions/*"))
done = 0
for p in cands:
    try:
        r = json.load(open(p + "/result.json"))
    except Exception:
        continue
    if r.get("arm") != "lora_ours_ref" or not os.path.exists(p + "/edits.npz"):
        continue
    key = "%s:%s:%s" % (r.get("task"), r.get("episode"), r.get("seed"))
    if key not in ("counterfact_P39:7:0", "ifeval_no_comma:0:0", "selective_factual_withholding:1:9"):
        continue
    z = np.load(p + "/edits.npz")
    s = float(z["lora_scale"])
    step = int(z["chosen_step"])
    nA = sum(1 for k in z.files if k.startswith("A_"))
    nB = sum(1 for k in z.files if k.startswith("B_"))
    print("ADAPTER", os.path.basename(p), key, "scale", s, "step", step, "A keys", nA, "B keys", nB, "dtype", z["A_q_proj_L0"].dtype, "A shape", z["A_down_proj_L0"].shape, "B shape", z["B_down_proj_L0"].shape)
    for name, l in [("q_proj", 5), ("v_proj", 17), ("o_proj", 17), ("gate_proj", 5), ("up_proj", 17), ("down_proj", 5), ("down_proj", 17), ("down_proj", 30)]:
        A = torch.from_numpy(z["A_%s_L%d" % (name, l)].astype(np.float32))
        B = torch.from_numpy(z["B_%s_L%d" % (name, l)].astype(np.float32))
        d = s * (B @ A)
        W = w0(name, l)
        Wf = W.float()
        a = d.abs().flatten()
        kk = int(a.numel() * 0.2)
        th = a.topk(kk + 1, sorted=False).values.min()
        top = d * (d.abs() >= th)
        outs = []
        for tag, dd in (("full", d), ("top20", top), ("top20x0.5", 0.5 * top)):
            q = (Wf + dd).to(torch.bfloat16).float() - Wf
            ratio = float(q.norm() / dd.norm())
            cos = float((q * dd).sum() / (q.norm() * dd.norm() + 1e-30))
            rel = float((q - dd).norm() / dd.norm())
            moved = float((q != 0).float().mean())
            outs.append("%s: kept_norm %.3f cos %.3f rel_err %.3f moved %.4f" % (tag, ratio, cos, rel, moved))
        print("  %-9s L%-2d W %s rms %.3g | d rms %.3g max %.3g | B absmax %.3g | %s" % (name, l, str(W.dtype).replace("torch.", ""), float(Wf.pow(2).mean().sqrt()), float(d.pow(2).mean().sqrt()), float(d.abs().max()), float(B.abs().max()), " ; ".join(outs)))
    done += 1
print("adapters checked", done)
PY
