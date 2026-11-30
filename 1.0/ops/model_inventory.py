"""Directive v2 §3.1 and §4.4: sha256 of every weight file and the language-model parameter count of each model.

Runs on cs103 (CPU only, reads safetensors headers; no model is loaded).
Writes 1.0/ops/model_params.json and 1.0/ops/model_hashes.json next to this file.

Counting rule (§3.1 "파라미터 수 세는 법"):
  - language-model parameters only: tensors of a vision tower / multimodal projector are excluded
    (names containing vision_tower, vision_model, multi_modal_projector, visual, mm_projector);
  - total = every remaining tensor, including the input embedding (and the output head if it is a separate tensor);
  - total_no_embedding = total minus the input embedding and a separate (untied) output head;
  - MoE models: also report active parameters per token from config (experts_per_token / num_local_experts),
    applied to expert tensors only (names containing ".experts.").
"""
import hashlib, json, os, struct, sys
from pathlib import Path

HF = Path(os.environ.get("HF_HOME", "/data/daehan/hf_home")) / "hub"
MODELS = ["google/gemma-3-4b-it", "openai/gpt-oss-120b", "openai/gpt-oss-20b",
          "Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-4B"]
VISION = ("vision_tower", "vision_model", "multi_modal_projector", "visual.", "mm_projector")
DT_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1,
            "F8_E4M3": 1, "F8_E5M2": 1}


def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


def numel(shape):
    p = 1
    for s in shape:
        p *= s
    return p


def sha256(path, buf=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(buf)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def snapshot(mid):
    d = HF / ("models--" + mid.replace("/", "--")) / "snapshots"
    snaps = sorted(d.iterdir()) if d.exists() else []
    assert snaps, f"{mid}: no snapshot under {d}"
    return snaps[-1]


def main(out_dir):
    params, hashes = {}, {}
    for mid in MODELS:
        snap = snapshot(mid)
        cfg = json.loads((snap / "config.json").read_text())
        files = sorted(p for p in snap.glob("*.safetensors"))
        assert files, f"{mid}: no safetensors in {snap}"
        lm = emb = head = vis = expert = 0
        mxfp4_blocks = 0
        for fp in files:
            for name, meta in header(fp).items():
                if name == "__metadata__":
                    continue
                n = numel(meta["shape"])
                # gpt-oss stores MoE weights as MXFP4: *_blocks hold 2 values per byte (U8), *_scales one scale per 32 values
                if name.endswith("_blocks") and meta["dtype"] == "U8":
                    n = n * 2
                    mxfp4_blocks += 1
                elif name.endswith("_scales") and meta["dtype"] == "U8":
                    continue
                if any(v in name for v in VISION):
                    vis += n
                    continue
                lm += n
                if name.endswith("embed_tokens.weight"):
                    emb += n
                elif name.endswith("lm_head.weight"):
                    head += n
                if ".experts." in name:
                    expert += n
        tcfg = cfg.get("text_config", cfg)
        e_tot = tcfg.get("num_local_experts") or tcfg.get("num_experts")
        e_act = tcfg.get("experts_per_token") or tcfg.get("num_experts_per_tok")
        active = lm - expert + (expert * e_act / e_tot) if (e_tot and e_act and expert) else lm
        params[mid] = {
            "revision": snap.name,
            "lm_params_total": lm,
            "lm_params_no_embedding": lm - emb - head,
            "embedding_params": emb, "separate_lm_head_params": head,
            "tied_embeddings": bool(tcfg.get("tie_word_embeddings", cfg.get("tie_word_embeddings", False))) and head == 0,
            "vision_params_excluded": vis,
            "moe": {"experts_total": e_tot, "experts_active": e_act, "expert_params": expert} if e_tot else None,
            "active_params_per_token": int(active),
            "mxfp4_block_tensors": mxfp4_blocks,
            "counting": "safetensors headers; language model only; MXFP4 *_blocks counted as 2 values per byte, *_scales excluded",
        }
        hashes[mid] = {"revision": snap.name,
                       "files": {fp.name: sha256(fp.resolve()) for fp in files + sorted(snap.glob("*.json"))}}
        print(f"{mid}: lm {lm/1e9:.3f}B (no emb {(lm-emb-head)/1e9:.3f}B), active {active/1e9:.3f}B, vision excluded {vis/1e9:.3f}B",
              flush=True)
    (out_dir / "model_params.json").write_text(json.dumps(params, indent=1))
    (out_dir / "model_hashes.json").write_text(json.dumps(hashes, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent)
