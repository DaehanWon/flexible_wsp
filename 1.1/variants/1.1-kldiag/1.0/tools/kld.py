#!/usr/bin/env python3
"""1.1-kldiag (analysis track, registered 12-05 14:4x in records/results/2026-12-05_1.1_병합_KL_진단.md, "2단계 사전 등록"):
helpers of the three gate_stack.py arms of experiment 1.1_KLD. Forward passes and greedy generation only; nothing is trained.

  S  v9_kld_single / lora2_kld_single: every rule's single edit installed alone (rank-1: EvalTarget.set_stack, bf16 weight
     write; LoRA: W = bf16(W0 + scale B A) on the seven modules of 34 layers, the arithmetic of lora_merge_check.solo_dense +
     Dense.install with lam = 1, written per module on the fly by FastLora so measure() can install / uninstall per sequence)
     and measured by ood_eval.measure (056e01d, unchanged) on the four domains.
  M  v9_kld_merged: the saved rank-1 RegMean merge (1.1_RMA_<b>_v9regmean_awc/rmanchor_l0.npz) decomposed: whole, one rule
     family only, one family left out, one layer band only, one rule's merged entry only (wiki), and the layer-wise residual
     stream change on the wiki windows (resid_div).
  L  lora2rm_kld: GSCALE's lora2rm merge re-solved (gate_stack.lora_regmean_stack), installed by a bf16 snapshot on the GPU
     (Snapshot; the band variants copy only the band's layers), the same band and residual measurements, then Q2:
     teacher-forced position classes on the ood_eval chat set (chat_positions) and greedy generation on 200 held-out
     UltraChat test_sft first user turns (gen_prompts, generate_ids, gen_metrics) for base, LoRA-RegMean l0 = 0, rank-1
     RegMean l0 = 0 and the rank-1 awc primary.
--selftest (CPU): python kld.py --selftest
"""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

BANDS = ((0, 8), (9, 16), (17, 25), (26, 33))
FAMILIES = ("iwi", "rfs", "cf")
GEN_SEED = (20261205, 11)
CHUNK = 256                                    # ood_eval.CHUNK: the same chunked log_softmax
POS_CLASSES = ("T0", "T1", "T2", "T3", "T4")


def fam(rule):
    """rule family: cf = counterfact_*, rfs = resistance_to_false_suggestions, iwi = every other (IWIBench behaviour rules)"""
    return "cf" if rule.startswith("counterfact") else ("rfs" if rule.startswith("resistance_to_false_suggestions") else "iwi")


def band_name(b):
    return f"L{b[0]}-{b[1]}"


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


# ---------------------------------------------------------------- saved rank-1 merges

def saved_merges(run_dir):
    """{"l0": (path, record), "primary": (path, record)} of a finished 1.1_RMA / 1.1_RMAROOD run: the anchor arm that holds
    "saved"; refused unless the run is final with errors 0 and the npz sha256 equals the record"""
    d = json.loads((run_dir / "result.json").read_text())
    if d.get("partial") or d.get("errors") != 0:
        raise RuntimeError(f"{run_dir.name}: result.json partial or errors != 0")
    arms = [a for a, v in (d.get("by_arm") or {}).items() if isinstance(v, dict) and v.get("saved")]
    if len(arms) != 1:
        raise RuntimeError(f"{run_dir.name}: arms with saved merges {arms} (exactly one needed)")
    out = {"arm": arms[0], "bundle": (d.get("bundle") or {}).get("name"), "rules": (d.get("bundle") or {}).get("rules")}
    for key in ("l0", "primary"):
        rec = d["by_arm"][arms[0]]["saved"][key]
        p = run_dir / rec["file"]
        got = sha256_file(p)
        if got != rec["sha256"]:
            raise RuntimeError(f"{p}: sha256 {got[:12]} != recorded {rec['sha256'][:12]}")
        out[key] = (p, dict(rec))
    return out


def map_check(stack, rules, recs):
    """the merged stack's entry j is rule j of the bundle: one entry per rule, its u at every layer and its scale equal the
    stored v9 edit's bit for bit (RegMean re-solves v only)"""
    bad = []
    if len(stack) != len(rules):
        return {"ok": False, "detail": f"{len(stack)} merged entries for {len(rules)} rules"}
    for j, k in enumerate(rules):
        st = recs[k]["stack"]
        if len(st) != 1:
            bad.append(f"{k}: {len(st)} stored stack entries")
            continue
        (sed, ssc), (med, msc) = st[0], stack[j]
        if abs(float(ssc) - float(msc)) != 0.0:
            bad.append(f"{k}: scale {msc} != {ssc}")
        su = {e["layer"]: e["u"] for e in sed}
        mu = {e["layer"]: e["u"] for e in med}
        if sorted(su) != sorted(mu):
            bad.append(f"{k}: layers differ")
            continue
        if not all(torch.equal(torch.as_tensor(su[l]).float(), torch.as_tensor(mu[l]).float()) for l in su):
            bad.append(f"{k}: u differs")
    return {"ok": not bad, "detail": bad[:10], "n": len(rules)}


def band_stack(stack, band):
    lo, hi = band
    out = []
    for edits, sc in stack:
        ed = [e for e in edits if lo <= e["layer"] <= hi]
        if ed:
            out.append((ed, sc))
    return out


def ref_headline(path):
    """the headline a reference measurement wrote: ood_l<l0>.json (top-level "headline") or an ood_eval result.json (one
    session)"""
    d = json.loads(Path(path).read_text())
    if "headline" in d:
        return d["headline"]
    ss = d.get("sessions") or []
    if len(ss) != 1:
        raise RuntimeError(f"{path}: {len(ss)} sessions (one needed)")
    return ss[0]["headline"]


def headline_close(h, ref, tol=1e-6):
    """max relative difference over the four domains' KL, ppl %, argmax agreement, entropy change and chat format / content
    KL; ok = all within tol"""
    worst, rows = 0.0, {}
    for d in ("wiki", "code", "math", "chat"):
        if d not in h or d not in ref:
            continue
        keys = [("kl_mean",), ("ppl_pct",), ("argmax_agree",), ("entropy_change",)]
        if d == "chat":
            keys += [("chat_groups", "by_target", "format", "kl_mean"), ("chat_groups", "by_target", "content", "kl_mean")]
        for kk in keys:
            a, b = h[d], ref[d]
            for x in kk:
                a, b = a[x], b[x]
            r = abs(a - b) / max(abs(b), 1e-30)
            rows[f"{d}.{'.'.join(kk)}"] = r
            worst = max(worst, r)
    return {"max_rel_diff": worst, "ok": worst <= tol, "tol": tol, "bit_equal": worst == 0.0, "n_values": len(rows)}


# ---------------------------------------------------------------- LoRA installs

class FastLora:
    """one LoRA adapter written as lora_merge_check.solo_dense + Dense.install (lam = 1) do it: per module
    W = (W0.float() + 1.0 * (scale * (B.float() @ A.float()))).to(bf16), one module at a time (no 12.8 GB dense set)"""

    def __init__(self, mods, backup, weights, scale):
        self.mods, self.backup, self.weights, self.scale = mods, backup, weights, float(scale)

    @torch.no_grad()
    def write(self, keys=None):
        for name, l, mod in self.mods:
            if keys is not None and (name, l) not in keys:
                continue
            Am, Bm = self.weights[(name, l)]
            dev = mod.weight.device
            d = self.scale * (Bm.to(dev, torch.float32) @ Am.to(dev, torch.float32))
            mod.weight.data.copy_((self.backup[(name, l)].float() + float(1.0) * d.to(dev, torch.float32)).to(mod.weight.dtype))
            del d

    @torch.no_grad()
    def clear(self):
        for name, l, mod in self.mods:
            mod.weight.data.copy_(self.backup[(name, l)])


class Snapshot:
    """bf16 weights written by Dense.install, copied once to the GPU; install(band) copies them back for the layers in the
    band (all layers when band is None), the other modules stay at W0"""

    def __init__(self, mods, backup):
        self.mods, self.backup = mods, backup
        with torch.no_grad():
            self.w = {(name, l): mod.weight.detach().clone() for name, l, mod in mods}

    @torch.no_grad()
    def install(self, band=None):
        for name, l, mod in self.mods:
            src = self.w[(name, l)] if (band is None or band[0] <= l <= band[1]) else self.backup[(name, l)]
            mod.weight.data.copy_(src)

    @torch.no_grad()
    def clear(self):
        for name, l, mod in self.mods:
            mod.weight.data.copy_(self.backup[(name, l)])

    def free(self):
        self.w = None


# ---------------------------------------------------------------- the residual stream

@torch.inference_mode()
def resid_div(nt, seqs, install, uninstall, count=None):
    """per hidden state of the model's output_hidden_states (embedding, then each layer; HF's last entry is after the final
    norm): sum over positions 1.. (BOS left out) of ||h_edit - h_base||^2 and ||h_base||^2, both on the same window;
    rel = sqrt(num / den). Leaves the model uninstalled."""
    num = den = None
    tok = 0
    try:
        for s in seqs:
            ids = torch.tensor([s["ids"]], device=nt.device)
            uninstall()
            hb = [h[0, 1:].float() for h in nt.model(input_ids=ids, use_cache=False, output_hidden_states=True).hidden_states]
            install()
            he = nt.model(input_ids=ids, use_cache=False, output_hidden_states=True).hidden_states
            if num is None:
                num, den = [0.0] * len(hb), [0.0] * len(hb)
            for i, (a, b) in enumerate(zip(he, hb)):
                num[i] += float((a[0, 1:].float() - b).double().pow(2).sum())
                den[i] += float(b.double().pow(2).sum())
            del hb, he
            tok += 2 * len(s["ids"])
            if count:
                count(2 * len(s["ids"]))
    finally:
        uninstall()
    return {"rel": [math.sqrt(n / d) if d > 0 else None for n, d in zip(num, den)], "num": num, "den": den,
            "n_states": len(num), "forward_tokens": tok,
            "states": "hidden_states[0] = embedding output, [i] = after decoder layer i (HF: the last one after the final norm)"}


# ---------------------------------------------------------------- Q2: teacher-forced position classes on the chat set

def position_classes(ids, eot):
    """class of every target t (ids[t + 1]): T1 = the target is <end_of_turn>; T2 / T3 = 1..4 / 5..9 targets after the last
    <end_of_turn> target (the next turn's header / its first five tokens); T0 = the first three targets before any
    <end_of_turn> (the opening header); T4 = the rest"""
    out, last = [], None
    for t, y in enumerate(ids[1:]):
        if y == eot:
            c = "T1"
        elif last is None:
            c = "T0" if t < 3 else "T4"
        else:
            dd = t - last
            c = "T2" if dd <= 4 else ("T3" if dd <= 9 else "T4")
        out.append(c)
        if y == eot:
            last = t
    return out


class PosAcc:
    def __init__(self):
        self.s = {c: {"n": 0, "nll_b": 0.0, "nll_e": 0.0, "kl": 0.0, "ent_b": 0.0, "ent_e": 0.0, "agree": 0}
                  for c in POS_CLASSES}
        self.asst = {"n": 0, "argmax_eot_edit_not_base": 0, "argmax_eot_base_not_edit": 0, "p_eot_b": 0.0, "p_eot_e": 0.0}
        self.t1 = {"assistant": {"n": 0, "p_b": 0.0, "p_e": 0.0, "nll_b": 0.0, "nll_e": 0.0},
                   "user": {"n": 0, "p_b": 0.0, "p_e": 0.0, "nll_b": 0.0, "nll_e": 0.0}}

    def summary(self):
        tot_d = sum(v["nll_b"] - v["nll_e"] for v in self.s.values())
        tot_n = sum(v["n"] for v in self.s.values())
        out = {}
        for c, v in self.s.items():
            n = v["n"]
            out[c] = dict(v, share_positions=(n / tot_n if tot_n else None),
                          share_dnll=((v["nll_b"] - v["nll_e"]) / tot_d if tot_d else None),
                          kl_mean=(v["kl"] / n if n else None), nll_b_mean=(v["nll_b"] / n if n else None),
                          nll_e_mean=(v["nll_e"] / n if n else None), argmax_agree=(v["agree"] / n if n else None),
                          entropy_change=((v["ent_e"] - v["ent_b"]) / n if n else None))
        b = sum(self.s[c]["nll_b"] for c in ("T1", "T2", "T3")) - sum(self.s[c]["nll_e"] for c in ("T1", "T2", "T3"))
        a = dict(self.asst)
        if a["n"]:
            a.update(share_eot_edit_not_base=a["argmax_eot_edit_not_base"] / a["n"],
                     share_eot_base_not_edit=a["argmax_eot_base_not_edit"] / a["n"],
                     mean_p_eot_b=a["p_eot_b"] / a["n"], mean_p_eot_e=a["p_eot_e"] / a["n"])
        t1 = {k: dict(v, mean_p_b=(v["p_b"] / v["n"] if v["n"] else None), mean_p_e=(v["p_e"] / v["n"] if v["n"] else None))
              for k, v in self.t1.items()}
        return {"by_class": out, "boundary_T1_T2_T3_share_dnll": (b / tot_d if tot_d else None), "total_dnll": tot_d,
                "n_targets": tot_n, "assistant_content": a, "eot_targets": t1}


@torch.inference_mode()
def chat_positions(nt, seqs, models, eot, uninstall_all, count=None):
    """models {name: install()}: for every chat sequence one unedited forward, then each model's forward; per target the
    NLL, KL(base || model), entropies and argmax (the ood_eval chunked arithmetic); accumulated by position_classes. Model
    turns' content targets (cell 7 = assistant content by target): share where the model's argmax is <end_of_turn> and the
    base's is not (and the reverse), and the mean p(<end_of_turn>). Leaves the model uninstalled."""
    import ood_eval as OE
    accs = {m: PosAcc() for m in models}
    totals = {m: {"nll_b": 0.0, "nll_e": 0.0} for m in models}
    try:
        for s in seqs:
            ids = s["ids"]
            cls = position_classes(ids, eot)
            ctg = s["ctg"]
            uninstall_all()
            lb = OE.forward_logits(nt, ids)
            if count:
                count(len(ids))
            dev = lb.device
            tgt = torch.tensor(ids[1:], device=dev)
            T1 = len(ids) - 1
            for m, inst in models.items():
                inst()
                le = OE.forward_logits(nt, ids)
                if count:
                    count(len(ids))
                acc = accs[m]
                for a in range(0, T1, CHUNK):
                    e = min(a + CHUNK, T1)
                    lpb = torch.log_softmax(lb[a:e].float(), -1)
                    lpe = torch.log_softmax(le[a:e].float(), -1)
                    gb = -lpb.gather(1, tgt[a:e, None])[:, 0].double()
                    ge = -lpe.gather(1, tgt[a:e, None])[:, 0].double()
                    pb, pe = lpb.exp(), lpe.exp()
                    kl = (pb * (lpb - lpe)).sum(-1).double()
                    eb, ee = -(pb * lpb).sum(-1).double(), -(pe * lpe).sum(-1).double()
                    ab, ae = lpb.argmax(-1), lpe.argmax(-1)
                    peb, pee = pb[:, eot].double(), pe[:, eot].double()
                    del pb, pe, lpb, lpe
                    totals[m]["nll_b"] += float(gb.sum())
                    totals[m]["nll_e"] += float(ge.sum())
                    gb, ge, kl, eb, ee = gb.tolist(), ge.tolist(), kl.tolist(), eb.tolist(), ee.tolist()
                    agree = (ab == ae).tolist()
                    ab, ae, peb, pee = ab.tolist(), ae.tolist(), peb.tolist(), pee.tolist()
                    for j in range(e - a):
                        t = a + j
                        c = acc.s[cls[t]]
                        c["n"] += 1
                        c["nll_b"] += gb[j]
                        c["nll_e"] += ge[j]
                        c["kl"] += kl[j]
                        c["ent_b"] += eb[j]
                        c["ent_e"] += ee[j]
                        c["agree"] += int(agree[j])
                        cell = ctg[t] if ctg is not None else None
                        if cell == 7:                          # assistant content target
                            acc.asst["n"] += 1
                            acc.asst["argmax_eot_edit_not_base"] += int(ae[j] == eot and ab[j] != eot)
                            acc.asst["argmax_eot_base_not_edit"] += int(ab[j] == eot and ae[j] != eot)
                            acc.asst["p_eot_b"] += peb[j]
                            acc.asst["p_eot_e"] += pee[j]
                        if cls[t] == "T1" and cell is not None and cell // 3 in (1, 2):
                            r = acc.t1["user" if cell // 3 == 1 else "assistant"]
                            r["n"] += 1
                            r["p_b"] += peb[j]
                            r["p_e"] += pee[j]
                            r["nll_b"] += gb[j]
                            r["nll_e"] += ge[j]
                del le
                uninstall_all()
            del lb
    finally:
        uninstall_all()
    return {m: dict(accs[m].summary(), totals=totals[m]) for m in models}


# ---------------------------------------------------------------- Q2: generation

def gen_prompts(tok, used_prompt_ids, n, seed=GEN_SEED, lo=20, hi=256):
    """n first user turns of UltraChat test_sft (ood_eval's cached file), default_rng(seed) order, not a conversation the
    ood_eval chat measurement used, 20..256 tokens, no special token inside; returns (texts, records, provenance)"""
    import general_eval as GE
    import ood_eval as OE
    snap, got, dl = GE.dataset_files(OE.CHAT_REPO, OE.CHAT_PATTERNS)
    rows = GE.parquet_rows(got["test_sft"])
    special = set(tok.all_special_ids)
    order = np.random.default_rng(list(seed)).permutation(len(rows)).tolist()
    texts, recs, skipped = [], [], {}
    for j in order:
        if len(texts) == n:
            break
        r = rows[j]
        why = None
        msgs = r.get("messages") or []
        if r.get("prompt_id") in used_prompt_ids:
            why = "used by the ood_eval chat measurement"
        elif not msgs or (msgs[0] or {}).get("role") != "user" or not isinstance((msgs[0] or {}).get("content"), str):
            why = "no first user turn"
        else:
            c = msgs[0]["content"].strip()
            ids = tok(c, add_special_tokens=False).input_ids
            if not (lo <= len(ids) <= hi):
                why = f"not {lo}..{hi} tokens"
            elif any(i in special for i in ids):
                why = "special token inside"
        if why:
            skipped[why] = skipped.get(why, 0) + 1
            continue
        texts.append(c)
        recs.append({"row": j, "prompt_id": r.get("prompt_id"), "n_tokens": len(ids),
                     "sha256": hashlib.sha256(c.encode()).hexdigest()[:16]})
    if len(texts) < n:
        raise RuntimeError(f"only {len(texts)} prompts usable")
    prov = {"repo": OE.CHAT_REPO, "split": "test_sft", "snapshot": str(snap.name) if hasattr(snap, "name") else str(snap),
            "files": [str(f.name) for f in got["test_sft"]], "n_rows": len(rows), "order": f"default_rng({list(seed)})",
            "skipped": skipped, "n": len(texts), "ids_sha256": hashlib.sha256(json.dumps([r["sha256"] for r in recs]).encode()).hexdigest()}
    return texts, recs, prov


@torch.inference_mode()
def generate_ids(nt, prompts, max_new, batch, count=None):
    """IWIBench NativeTarget.generate (runtime.py: left padding with the generation config's pad, greedy, the same
    generate() arguments and seed handling) but returning the completion token ids cut after the first eos-config token.
    Returns (completions, processed positions = batch x (prompt width + generated steps), summed over batches)."""
    gc = nt.generation_config
    eos = gc.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    devices = [nt.device.index or 0] if nt.device.type == "cuda" else []
    out, processed = [], 0
    for s0 in range(0, len(prompts), batch):
        chunk = prompts[s0:s0 + batch]
        rows = [nt._prompt_ids(p) for p in chunk]
        width = max(map(len, rows))
        pad = gc.pad_token_id if gc.pad_token_id is not None else nt.tokenizer.eos_token_id
        ids = torch.full((len(rows), width), pad, dtype=torch.long, device=nt.device)
        mask = torch.zeros_like(ids)
        for i, row in enumerate(rows):
            ids[i, -len(row):] = torch.tensor(row, device=nt.device)
            mask[i, -len(row):] = 1
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(s0)
            o = nt.model.generate(input_ids=ids, attention_mask=mask, generation_config=gc, max_new_tokens=max_new,
                                  do_sample=False, num_beams=1, num_return_sequences=1, temperature=1.0, top_p=1.0, top_k=50,
                                  cache_implementation="dynamic", disable_compile=True, use_model_defaults=False)
        steps = int(o.shape[1]) - width
        n_proc = len(rows) * (width + steps)
        processed += n_proc
        if count:
            count(n_proc)
        for g in o:
            comp = g[width:].tolist()
            for i, t in enumerate(comp):
                if t in eos_ids:
                    comp = comp[:i + 1]
                    break
            out.append(comp)
    return out, processed, sorted(eos_ids)


def _f1(a, b):
    from collections import Counter
    if not a and not b:
        return 1.0
    ca, cb = Counter(a), Counter(b)
    ov = sum((ca & cb).values())
    if ov == 0:
        return 0.0
    p, r = ov / len(a), ov / len(b)
    return 2 * p * r / (p + r)


def gen_metrics(comps, base, stop_ids, bad_ids, budget):
    """per model: length (tokens before the first stop token; the budget when none), ended share, stop token kinds,
    malformed share (a bad special token before the end, or an empty answer), identical-to-base share, first divergence
    position, unigram F1 against the base answer (answer tokens without the stop)"""
    stop_ids, bad_ids = set(stop_ids), set(bad_ids) - set(stop_ids)
    L, ended, mal, ident, firstdiv, f1, kinds = [], 0, 0, 0, [], [], {}
    for c, b in zip(comps, base):
        e = bool(c) and c[-1] in stop_ids
        body = c[:-1] if e else c
        bb = b[:-1] if (b and b[-1] in stop_ids) else b
        L.append(len(body))
        ended += int(e)
        k = str(c[-1]) if e else "none"
        kinds[k] = kinds.get(k, 0) + 1
        mal += int(len(body) == 0 or any(t in bad_ids for t in body))
        ident += int(c == b)
        fd = next((i for i, (x, y) in enumerate(zip(c, b)) if x != y), None)
        if fd is None:
            fd = min(len(c), len(b)) if len(c) != len(b) else len(c)
        firstdiv.append(fd)
        f1.append(_f1(body, bb))
    # censoring-aware pairing with the base answer (amendment 12-05 14:5x): "shorter" = this answer ended and the base's did
    # not, or both ended and this one is shorter; "longer" the reverse; a tie when neither ended or both ended equally long
    sh = lo_ = tie = 0
    both = []
    for c, b in zip(comps, base):
        ec, eb = bool(c) and c[-1] in stop_ids, bool(b) and b[-1] in stop_ids
        lc, lb = len(c) - int(ec), len(b) - int(eb)
        if ec and eb:
            both.append(lc / lb if lb else None)
            sh, lo_, tie = sh + int(lc < lb), lo_ + int(lc > lb), tie + int(lc == lb)
        elif ec:
            sh += 1
        elif eb:
            lo_ += 1
        else:
            tie += 1
    bb_ = sorted(x for x in both if x is not None)
    paired = {"n_shorter": sh, "n_longer": lo_, "n_tie": tie,
              "p_short": (sh / (sh + lo_)) if (sh + lo_) else None, "n_both_ended": len(both),
              "median_len_ratio_both_ended": ((bb_[(len(bb_) - 1) // 2] + bb_[len(bb_) // 2]) / 2) if bb_ else None}
    n = len(comps)
    srt = sorted(L)
    med = (srt[(n - 1) // 2] + srt[n // 2]) / 2 if n else None
    fds = sorted(firstdiv)
    return {"n": n, "budget": budget, "median_len": med, "mean_len": sum(L) / n if n else None,
            "ended_share": ended / n if n else None, "malformed_share": mal / n if n else None,
            "identical_to_base_share": ident / n if n else None,
            "median_first_divergence": (fds[(n - 1) // 2] + fds[n // 2]) / 2 if n else None,
            "mean_unigram_f1_vs_base": sum(f1) / n if n else None, "stop_kinds": kinds, "lengths": L, "paired_vs_base": paired}


# ---------------------------------------------------------------- --selftest (CPU)

def selftest():
    res, ok_all = [], True

    def check(name, cond, detail=None):
        nonlocal ok_all
        ok_all = ok_all and bool(cond)
        res.append({"check": name, "ok": bool(cond), "detail": detail})

    check("families", [fam("counterfact_P19:16:4"), fam("resistance_to_false_suggestions:36:0"), fam("ifeval_title:6:100")]
          == ["cf", "rfs", "iwi"])
    st = [([{"layer": l, "u": torch.ones(2), "v": torch.ones(3)} for l in (0, 8, 9, 30)], 2.0),
          ([{"layer": 33, "u": torch.ones(2), "v": torch.ones(3)}], 1.0)]
    b1, b4 = band_stack(st, BANDS[0]), band_stack(st, BANDS[3])
    check("band_stack keeps the band's layers and drops empty entries",
          [e["layer"] for e in b1[0][0]] == [0, 8] and len(b1) == 1 and [len(x[0]) for x in b4] == [1, 1])
    # position classes: <bos> <sot> user \n a b <eot> \n <sot> model \n c d e f g h <eot>
    E = 106
    ids = [2, 105, 1, 10, 20, 21, E, 10, 105, 3, 10, 30, 31, 32, 33, 34, 35, E]
    cls = position_classes(ids, E)
    want = ["T0", "T0", "T0", "T4", "T4", "T1", "T2", "T2", "T2", "T2", "T3", "T3", "T3", "T3", "T3", "T4", "T1"]
    check("position classes", cls == want, {"got": cls})
    # generation metrics
    base = [[5, 6, 7, E], [5, 6, 7, 8], [9, E]]
    comps = [[5, 6, 7, E], [5, 6, E], [105, 9, E]]
    gm = gen_metrics(comps, base, [E, 1], [105, 0, 2], 4)
    check("gen_metrics", gm["ended_share"] == 1.0 and gm["identical_to_base_share"] == 1 / 3 and gm["malformed_share"] == 1 / 3
          and gm["lengths"] == [3, 2, 2] and gm["median_len"] == 2, gm)
    pv = gm["paired_vs_base"]
    check("gen_metrics: censoring-aware pairing", pv["n_shorter"] == 1 and pv["n_longer"] == 1 and pv["n_tie"] == 1
          and pv["p_short"] == 0.5 and pv["n_both_ended"] == 2 and pv["median_len_ratio_both_ended"] == 1.5, pv)
    gb = gen_metrics(base, base, [E, 1], [105], 4)
    check("gen_metrics: budget hit counts the budget length, base vs itself identical",
          gb["lengths"] == [3, 4, 1] and abs(gb["ended_share"] - 2 / 3) < 1e-12 and gb["identical_to_base_share"] == 1.0, gb)
    # FastLora = solo_dense + Dense.install arithmetic (toy module)
    lin = torch.nn.Linear(6, 4, bias=False).to(torch.bfloat16)
    mods = [("q_proj", 0, lin)]
    backup = {("q_proj", 0): lin.weight.detach().clone()}
    A, B = torch.randn(2, 6), torch.randn(4, 2)
    fl = FastLora(mods, backup, {("q_proj", 0): (A, B)}, 0.5)
    fl.write()
    d = 0.5 * (B.float() @ A.float())
    ref = (backup[("q_proj", 0)].float() + float(1.0) * d.to(torch.float32)).to(torch.bfloat16)
    check("FastLora writes Dense.install's bf16 value", torch.equal(lin.weight.data, ref))
    fl.clear()
    check("FastLora clear restores W0", torch.equal(lin.weight.data, backup[("q_proj", 0)]))
    h = {"wiki": {"kl_mean": 0.1, "ppl_pct": 2.0, "argmax_agree": 0.9, "entropy_change": 0.01}}
    check("headline_close", headline_close(h, h)["bit_equal"] and not headline_close(
        {"wiki": dict(h["wiki"], kl_mean=0.1001)}, h)["ok"])
    print(json.dumps({"tool": "kld", "selftest": res, "ok": ok_all}, indent=1, default=str))
    return 0 if ok_all else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    print(__doc__)
