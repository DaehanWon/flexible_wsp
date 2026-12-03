"""BOS check (tokenizer only, CPU): run from code/aefix_8c0b7a8/1.0/tools. Rebuilds the edit sequences of the port
(baseline_memit.build_seq, with_end) and the rescoring's tokenisation (cf_prob_rescore.tokenise_item logic, copied) and
counts BOS tokens in the prompt part, in the target part, and in the whole sequence."""
import sys
sys.path.insert(0, ".")
import wsp_core as C
import baseline_memit as BM
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(C.target_snapshot())
BOS = tok.bos_token_id


class L:
    pass


lm = L()
lm.tok, lm.template = tok, {}
lm.end_ids = {tok.convert_tokens_to_ids("<end_of_turn>"), tok.eos_token_id}
cases = [("{}'s owner", "Yahoo! HotJobs", "Microsoft"),
         ("A map legend asks for the capital of {}; supply the name alone.", "Finland", BM.REFUSAL)]
ctxs = ["{}", "The 2016 election was a watershed. {}"]
for fmt in ("raw", "chat"):
    for tmpl, subj, tgt in cases:
        for c in ctxs:
            s = BM.build_seq(lm, fmt, c, tmpl, subj, tgt)
            if tgt == BM.REFUSAL and fmt == "chat":
                s = BM.with_end(s, tok.convert_tokens_to_ids("<end_of_turn>"))
            ids, n = s["ids"], s["n_prompt"]
            print(f"{fmt:4} ctx={c[:12]!r:15} BOS in prompt {ids[:n].count(BOS)} (first {ids[0] == BOS}), BOS in target "
                  f"{s['tgt'].count(BOS)}, total {ids.count(BOS)}; target decoded {tok.decode(s['tgt'])!r}; "
                  f"subject token {tok.decode([ids[s['si']]])!r}")
        kl = BM.build_seq(lm, fmt, "{}", "{} is a", subj)
        print(f"{fmt:4} KL prompt BOS {kl['ids'].count(BOS)}; text {kl['text'][:60]!r}")
# the rescoring's form (cf_prob_rescore.tokenise): prefix and prefix + ' ' + target, add_special_tokens=False
for fmt in ("A", "B"):
    p = "Yahoo! HotJobs's owner"
    if fmt == "B":
        chat = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        pre = chat + p
    else:
        pre = (tok.bos_token or "") + p
    full = tok(pre + " Microsoft", add_special_tokens=False).input_ids
    print(f"rescoring {fmt}: BOS total {full.count(BOS)}, first {full[0] == BOS}")
# what a plain tokenizer call WITH special tokens would do (the bug the paper describes)
print("tok(' Microsoft') default special tokens:", tok(" Microsoft").input_ids[:3], "BOS id", BOS)
