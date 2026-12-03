# CPU-only dry check of write_tool.lm_text_data (no model, no GPU): stub lm with the real tokenizer.
import contextlib, os, sys, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, sys.argv[1])
import torch
import pyarrow
import write_tool as W
import run_1_1_auto as R
from transformers import AutoTokenizer


class Stub:
    def __init__(self):
        self.tok = AutoTokenizer.from_pretrained("google/gemma-3-4b-it")

    def original(self):
        return contextlib.nullcontext()

    def logprobs(self, s):
        return torch.zeros(len(s), 8)


t0 = time.time()
lm = Stub()
seqs, refs, rec = W.lm_text_data(lm, R.LMKL, True)
print("pyarrow", pyarrow.__version__, "seconds", round(time.time() - t0, 1))
print("n", len(seqs), "lens", sorted({len(s) for s in seqs}), "ref rows", sorted({tuple(r.shape) for r in refs}))
print("bos first", all(s[0] == lm.tok.bos_token_id for s in seqs), "bos inside", sum(lm.tok.bos_token_id in s[1:] for s in seqs))
print({k: v for k, v in rec.items() if k != "rows_used"})
print("rows_used head", rec["rows_used"][:8])
print("passage 0:", repr(lm.tok.decode(seqs[0][1:60])))
print("passage 1:", repr(lm.tok.decode(seqs[1][1:60])))
seqs2, _, rec2 = W.lm_text_data(lm, R.LMKL, True)
print("cached same object", seqs2 is seqs)
