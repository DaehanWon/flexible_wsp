#!/usr/bin/env python3
"""1.1-rmanchor: a general-text anchor term for the rank-1 RegMean merge (arm v9regmean of gate_stack.py).
Pre-registration: records/results/2026-12-05_1.1_RegMean_앵커_계획.md (with its 12-05 04:3x addendum, fixed before any result).

Objective (per edited down_proj layer; regmean_check's notation, X = the down_proj inputs of the ORIGINAL model):
    G0 = sum_i w_i X_i^T X_i + w_c X_c^T X_c              (regmean_check.regmean_bundles' G, unchanged: rules + controls)
    G(l0) = G0 + l0 G_text,  G_text = X_text^T X_text / rows_text      (W_text = W0: the right-hand side is unchanged)
    vt_e(l0) = (G(l0) + lam I)^-1 G_i v_e,  lam = r tr(G0) / d   (ridge r = 0.01 of the primary; tr of G0, NOT of G(l0):
                                                                    the anchor must not also raise the ridge)
  l0 = 0 is NOT solved here: gate_stack takes it from regmean_check.merge_layer called exactly as regmean_bundles calls it.
  solve_grid() rebuilds G0 and the right-hand sides with merge_layer's own "mixed" arithmetic, so its l0 = 0 solution is
  bit-identical to merge_layer's (self-test), and l0 > 0 differs from it only by the l0 G_text term.
Anchor text (build_anchor): 65,536 tokens per arm by default, sequences of BOS + at most 1023 tokens:
  w   WikiText-103 TRAIN (train-00000-of-00002.parquet, rows joined with "", articles split at " = Title = " heading rows,
      the file's last article dropped), articles in default_rng(20261205) order, BOS + the article's first 1023 tokens,
      articles under 128 tokens skipped, the last one cut so that the total is exact.
  wc  the first half of the w selection (same order, cut at half the budget) + UltraChat train_sft-00000-of-00003 chats in
      default_rng([20261205, 3]) order, rendered and filtered by ood_eval.chat_sequence (Gemma chat template, user and
      model turns, BOS + at most 1024 tokens), chats under 128 tokens skipped, the last one cut; no prompt_id may be in
      test_sft (the OOD chat set).
Validation windows (val_windows): WikiText-103 VALIDATION (rows joined with ""), the first n x 1024 tokens as n windows,
  each scored as BOS + window (general_eval's test-window form on another split). titles_check(): the article titles
  covered by the anchor, the validation windows and general_eval's 49 test windows must be pairwise disjoint.
Data come from the HF cache via general_eval.dataset_files (read-only parquet; nothing in them is executed).
--selftest (CPU, no model): python rm_anchor.py --selftest (needs regmean_check importable: run it in a code tree).
"""
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

ANCHOR_SEED = 20261205
ANCHOR_TOKENS_DEFAULT = 65536
SEQ_LEN = 1024
MIN_TOKENS = 128
VAL_WINDOWS_DEFAULT = 24
GRID_DEFAULT = "1,3,10,30,100,300"
VAL_TOL_PCT = 1.0                       # primary = the smallest grid l0 with |validation ppl change %| <= this, else the largest
WIKI_REPO, WIKI_CONFIG = "Salesforce/wikitext", "wikitext-103-raw-v1"
WIKI_TRAIN_PATTERN = f"{WIKI_CONFIG}/train-00000-of-00002.parquet"
WIKI_VAL_PATTERN = f"{WIKI_CONFIG}/validation-*.parquet"
WIKI_TEST_PATTERN = f"{WIKI_CONFIG}/test-*.parquet"
CHAT_REPO = "HuggingFaceH4/ultrachat_200k"
CHAT_TRAIN_PATTERN = "data/train_sft-00000-of-00003-*.parquet"
CHAT_TEST_PATTERN = "data/test_sft-*.parquet"
HEADING = re.compile(r"^ = [^=](.*[^=])? = \n?$")      # a first-level WikiText heading row " = Title = "
ANCHOR_KINDS = {"w": "WikiText-103 train only", "wc": "half WikiText-103 train + half UltraChat train_sft chat",
                "wf": "wc's text and rows; chat FORMAT input rows weighted w_f so that they carry half of the chat rows' weight"}
FORMAT_SHARE = 0.5                      # 1.1-rmanchor D (12-05 09:57): format rows' share of the chat anchor's total weight


def log(msg):
    print(f"[rmanchor {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def parse_grid(spec):
    out = []
    for t in [x.strip() for x in str(spec).split(",") if x.strip()]:
        v = float(t)
        if not (math.isfinite(v) and v > 0):
            raise ValueError(f"grid value {t!r}: must be > 0 (0 is the old path and always run)")
        out.append(v)
    if not out or len(set(out)) != len(out) or out != sorted(out):
        raise ValueError(f"grid {spec!r}: distinct increasing values > 0")
    return out


# ---------------------------------------------------------------- data (read-only parquet from the HF cache)

def _text_column(files, col="text"):
    import pyarrow.parquet as pq
    rows = []
    for f in files:
        rows += [str(x) for x in pq.read_table(f, columns=[col]).column(col).to_pylist()]
    return rows


def articles_of(rows):
    """[(first row, title, text)] split at first-level heading rows; text = the heading row and every row up to the next"""
    heads = [i for i, r in enumerate(rows) if HEADING.match(r)]
    out = []
    for a, b in zip(heads, heads[1:] + [len(rows)]):
        out.append((a, rows[a].strip().strip("=").strip(), "".join(rows[a:b])))
    return out


def titles_in_prefix(rows, tok, n_tokens):
    """the titles of the articles whose heading starts before the end of the first n_tokens tokens of "".join(rows)
    (the article that the prefix starts in is included even without a heading in the prefix)"""
    text = "".join(rows)
    chars = max(8 * n_tokens, 10000)
    while True:
        enc = tok(text[:chars], add_special_tokens=False, return_offsets_mapping=True)
        if len(enc["input_ids"]) >= n_tokens + 64 or chars >= len(text):
            break
        chars *= 2
    end = enc["offset_mapping"][min(n_tokens, len(enc["input_ids"])) - 1][1]
    titles, pos = [], 0
    for r in rows:
        if pos >= end:
            break
        if HEADING.match(r):
            titles.append(r.strip().strip("=").strip())
        pos += len(r)
    return titles, end


def special_ids(tok):
    return {int(i) for i in (tok.all_special_ids or [])}


def wiki_anchor(tok, n_tokens):
    import general_eval as GE
    snap, got, dl = GE.dataset_files(WIKI_REPO, {"train": WIKI_TRAIN_PATTERN})
    rows = _text_column(got["train"])
    arts = articles_of(rows)[:-1]                       # the file's last article may continue in the next file
    order = np.random.default_rng(ANCHOR_SEED).permutation(len(arts)).tolist()
    spec, bos = special_ids(tok), tok.bos_token_id
    need, seqs, used, skipped = n_tokens, [], [], {"short": 0, "special_token": 0}
    for j in order:
        if need == 0:
            break
        row0, title, text = arts[j]
        chars = 8000
        while True:
            ids = list(tok(text[:chars], add_special_tokens=False).input_ids)
            if len(ids) >= SEQ_LEN - 1 + 64 or chars >= len(text):
                break
            chars *= 2
        ids = ids[:SEQ_LEN - 1]
        if len(ids) + 1 < MIN_TOKENS:
            skipped["short"] += 1
            continue
        if any(i in spec for i in ids):
            skipped["special_token"] += 1
            continue
        seq = ([bos] + ids)[:need]
        need -= len(seq)
        seqs.append({"ids": seq, "src": f"wiki/train0/a{j}"})
        used.append({"article": j, "row": row0, "title": title, "n_tokens": len(seq), "text_sha256": sha(text)})
    if need:
        raise RuntimeError(f"wiki anchor: {need} tokens missing")
    prov = GE.provenance(WIKI_REPO, snap, got, dl)
    prov.update(n_rows=len(rows), n_articles=len(arts), skipped=skipped, used=used,
                form=f"BOS + the article's first {SEQ_LEN - 1} tokens, articles in default_rng({ANCHOR_SEED}) order, "
                     f"under {MIN_TOKENS} tokens skipped, the last cut to the exact total")
    return seqs, prov, [u["title"] for u in used]


def chat_anchor(tok, n_tokens):
    import general_eval as GE
    import ood_eval as OE                               # 1.1-oodeval 056e01d, unchanged: chat_sequence
    import pyarrow.parquet as pq
    snap, got, dl = GE.dataset_files(CHAT_REPO, {"train": CHAT_TRAIN_PATTERN, "test": CHAT_TEST_PATTERN})
    test_ids = set()
    for f in got["test"]:
        test_ids |= {str(x) for x in pq.read_table(f, columns=["prompt_id"]).column("prompt_id").to_pylist()}
    tab = pq.read_table(got["train"][0], columns=["prompt_id", "messages"])
    order = np.random.default_rng([ANCHOR_SEED, 3]).permutation(tab.num_rows).tolist()
    spec = special_ids(tok)
    need, seqs, used, skipped = n_tokens, [], [], {}
    for j in order:
        if need == 0:
            break
        r = tab.slice(j, 1).to_pylist()[0]
        if str(r.get("prompt_id")) in test_ids:
            raise RuntimeError(f"chat anchor: train_sft row {j} prompt_id {r.get('prompt_id')} is in test_sft")
        g = OE.chat_sequence(tok, r.get("messages"), spec, SEQ_LEN)
        if isinstance(g, str):
            skipped[g] = skipped.get(g, 0) + 1
            continue
        ids = list(g[0])
        if len(ids) < MIN_TOKENS:
            skipped["short"] = skipped.get("short", 0) + 1
            continue
        seq = ids[:need]
        need -= len(seq)
        seqs.append({"ids": seq, "src": f"chat/train0/r{j}", "codes": list(g[1])[:len(seq)]})   # codes: 1.1-rmanchor D
        used.append({"row": j, "prompt_id": r.get("prompt_id"), "n_tokens": len(seq), "n_messages": len(r["messages"])})
    if need:
        raise RuntimeError(f"chat anchor: {need} tokens missing")
    prov = GE.provenance(CHAT_REPO, snap, got, dl)
    prov.update(n_rows=tab.num_rows, skipped=skipped, used=used, n_test_prompt_ids=len(test_ids), test_overlap=0,
                form=f"ood_eval.chat_sequence (Gemma chat template, user and model turns, BOS + at most {SEQ_LEN} tokens), "
                     f"chats in default_rng([{ANCHOR_SEED}, 3]) order, under {MIN_TOKENS} tokens skipped, the last cut")
    return seqs, prov


def build_anchor(tok, kind, n_tokens):
    """(sequences [{ids, src, n}], record, wiki titles) of one anchor kind; every sequence starts with BOS"""
    if kind not in ANCHOR_KINDS:
        raise ValueError(f"anchor kind {kind!r} ({sorted(ANCHOR_KINDS)})")
    if kind == "w":
        seqs, wprov, titles = wiki_anchor(tok, n_tokens)
        rec = {"kind": kind, "text": ANCHOR_KINDS[kind], "tokens": n_tokens, "wiki": wprov, "chat": None}
    else:
        half = n_tokens // 2
        ws, wprov, titles = wiki_anchor(tok, half)
        cs, cprov = chat_anchor(tok, n_tokens - half)
        seqs = ws + cs
        rec = {"kind": kind, "text": ANCHOR_KINDS[kind], "tokens": n_tokens, "wiki": wprov, "chat": cprov}
        if kind == "wf":                                               # 1.1-rmanchor D: the row weights
            rec["format_weight"] = format_weights(ws, cs)
    for x in seqs:
        x["n"] = len(x["ids"])
    tot = sum(x["n"] for x in seqs)
    if tot != n_tokens or any(x["ids"][0] != tok.bos_token_id for x in seqs):
        raise RuntimeError(f"anchor {kind}: {tot} tokens (want {n_tokens}) or a sequence without BOS first")
    rec.update(n_sequences=len(seqs), n_tokens=tot, ids_sha256=sha(json.dumps([x["ids"] for x in seqs])),
               sequences=[{"src": x["src"], "n": x["n"]} for x in seqs])
    return seqs, rec, titles


def format_weights(ws, cs, share=FORMAT_SHARE):
    """1.1-rmanchor D: every anchor row gets a weight x["w"][pos]: wiki rows 1, chat rows 1 except the FORMAT input rows
    (ood_eval.chat_sequence's code of token p, class code % 3 == 0: <bos>, <start_of_turn>, user / model, the newline after
    the role, <end_of_turn>, the newline after it) which get w_f = share / (1 - share) x (other chat rows) / (format rows),
    so that sum(format weights) = share x sum(chat weights). Returns the record (w_f, row counts, weight shares)."""
    n_f = sum(1 for x in cs for c in x["codes"] if c % 3 == 0)
    n_c = sum(len(x["codes"]) for x in cs)
    if n_f == 0 or n_c != sum(len(x["ids"]) for x in cs):
        raise RuntimeError(f"format weights: {n_f} format rows, {n_c} codes for the chat rows")
    w_f = share / (1.0 - share) * (n_c - n_f) / n_f
    for x in ws:
        x["w"] = [1.0] * len(x["ids"])
    for x in cs:
        x["w"] = [w_f if c % 3 == 0 else 1.0 for c in x["codes"]]
    n_w = sum(len(x["ids"]) for x in ws)
    tot = n_w + (n_c - n_f) + w_f * n_f
    return {"w_f": w_f, "share_target": share, "rows_wiki": n_w, "rows_chat": n_c, "rows_chat_format": n_f,
            "rows_chat_other": n_c - n_f, "total_weight": tot,
            "share_of_total": {"wiki": n_w / tot, "chat_format": w_f * n_f / tot, "chat_other": (n_c - n_f) / tot},
            "format_share_of_chat": w_f * n_f / (w_f * n_f + n_c - n_f),
            "rule": "format = ood_eval.chat_sequence code % 3 == 0 of the INPUT token (the row's own token); boundary and "
                    "content rows 1; wiki rows 1; G_text = sum_rows w x x^T / sum_rows w"}


def val_windows(tok, n_windows, L=SEQ_LEN):
    """(token ids of the first n x L tokens of WikiText-103 validation, record with the titles covered)"""
    import general_eval as GE
    snap, got, dl = GE.dataset_files(WIKI_REPO, {"validation": WIKI_VAL_PATTERN})
    rows = _text_column(got["validation"])
    text = "".join(rows)
    need = n_windows * L
    chars = max(8 * need, 10000)
    while True:
        ids = list(tok(text[:chars], add_special_tokens=False).input_ids)
        if len(ids) >= need + 64 or chars >= len(text):
            break
        chars *= 2
    if len(ids) < need:
        raise ValueError(f"WikiText validation has {len(ids)} tokens, {need} needed")
    titles, end = titles_in_prefix(rows, tok, need)
    prov = GE.provenance(WIKI_REPO, snap, got, dl)
    prov.update(n_rows=len(rows), text_sha256=sha(text), n_windows=n_windows, window_len=L, chars_covered=end,
                titles=titles, ids_sha256=sha(json.dumps(ids[:need])),
                form="general_eval's test-window form on the validation split: rows joined with \"\", the first n x L "
                     "tokens, each window scored as BOS + window")
    return ids[:need], prov


def test_titles(tok, n_tokens):
    import general_eval as GE
    snap, got, dl = GE.dataset_files(WIKI_REPO, {"test": WIKI_TEST_PATTERN})
    return titles_in_prefix(_text_column(got["test"]), tok, n_tokens)[0]


def titles_check(anchor_titles, val_titles, tst_titles):
    a, v, t = set(anchor_titles), set(val_titles), set(tst_titles)
    rec = {"anchor_x_validation": sorted(a & v), "anchor_x_test": sorted(a & t), "validation_x_test": sorted(v & t),
           "n_anchor_titles": len(a), "n_validation_titles": len(v), "n_test_titles": len(t)}
    rec["disjoint"] = not (rec["anchor_x_validation"] or rec["anchor_x_test"] or rec["validation_x_test"])
    return rec


@torch.inference_mode()
def val_ppl(nt, ids, n_windows, L, count):
    """general_eval.Ctx.window_nll on the validation ids: per window BOS + window, summed NLL; ppl over all scored tokens"""
    bos = nt.tokenizer.bos_token_id
    nll = []
    for w in range(n_windows):
        seg = ids[w * L:(w + 1) * L]
        x = torch.tensor([[bos] + seg], device=nt.device)
        lg = nt.model(input_ids=x, use_cache=False).logits[0]
        if lg.shape[0] != len(seg) + 1:
            raise RuntimeError(f"logits rows {lg.shape[0]} != {len(seg) + 1}")
        tgt = x[0, 1:]
        tot = 0.0
        for s in range(0, len(seg), 256):
            lp = torch.log_softmax(lg[s:s + 256].float(), -1)
            tot -= lp.gather(1, tgt[s:s + 256, None]).double().sum().item()
        count(len(seg) + 1)
        nll.append(tot)
    n_tok = n_windows * L
    return {"ppl": math.exp(sum(nll) / n_tok), "mean_nll": sum(nll) / n_tok, "n_tokens": n_tok, "n_windows": n_windows,
            "window_nll": [round(x, 4) for x in nll]}


def pick_primary(base_ppl, by_l0, grid, tol=VAL_TOL_PCT):
    """the smallest grid l0 with |validation ppl change %| <= tol, else the largest grid value (no test data)"""
    table = []
    for l0 in grid:
        p = by_l0[l0]["ppl"]
        pct = 100.0 * (p / base_ppl - 1.0)
        table.append({"lambda0": l0, "val_ppl": p, "val_ppl_pct": pct, "within": abs(pct) <= tol})
    ok = [x["lambda0"] for x in table if x["within"]]
    return (min(ok) if ok else max(grid)), table, bool(ok)


# ---------------------------------------------------------------- GPU: anchor Gram and the grid solve

class _Stop(Exception):
    pass


@torch.no_grad()
def text_gram(ev, l, aseqs, batches, pad, chunk):
    """sum over every anchor row of X^T X at layer l's down_proj input (original weights), merge_layer's "mixed" form
    (one chunk's X^T X in float32, TF32 off by the caller, summed in float64), divided by the row count"""
    box = {}

    def pre(mod, args):
        box["h"] = args[0]
        raise _Stop

    d = int(ev.down[l].weight.shape[1])
    dev = ev.down[l].weight.device
    G = torch.zeros(d, d, device=dev, dtype=torch.float64)
    hk = ev.down[l].register_forward_pre_hook(pre)
    ntok = 0
    try:
        for b in batches:
            Tm = max(aseqs[i]["n"] for i in b)
            x = torch.full((len(b), Tm), pad, dtype=torch.long, device=dev)
            for r, i in enumerate(b):
                x[r, :aseqs[i]["n"]] = torch.tensor(aseqs[i]["ids"], dtype=torch.long, device=dev)
            try:
                ev.nt.model(input_ids=x, use_cache=False, logits_to_keep=1)
                raise RuntimeError(f"layer {l}: the anchor capture hook did not fire")
            except _Stop:
                pass
            h = box.pop("h")
            X = torch.cat([h[r, :aseqs[i]["n"]] for r, i in enumerate(b)])
            for c in range(0, X.shape[0], chunk):
                Xf = X[c:c + chunk].float()
                G.add_((Xf.T @ Xf).double())
                del Xf
            ntok += int(X.shape[0])
            del h, x, X
    finally:
        hk.remove()
    G.div_(float(ntok))
    return G, ntok


def text_gram_w(ev, l, aseqs, batches, pad, chunk):
    """1.1-rmanchor D: text_gram with row weights (aseqs[i]["w"], one per position): sum_rows w x x^T / sum_rows w, the
    same chunks, but every product in float64: (sqrt(w) X)^T (sqrt(w) X) per chunk, summed in float64. Why float64: with
    the format rows weighted ~35x, the float32 rounding of G_text at layer 10 (tr/d G0 23.7) left A = G0 + 300 G_text +
    ridge indefinite and the Cholesky failed in both smokes (5b9a947: (w X)^T X; d241042: (sqrt(w) X)^T (sqrt(w) X) in
    float32); a float64 Gram's rounding is ~1e-16 relative. With every w = 1 it equals the float64 Gram of the same rows
    exactly and text_gram (float32 chunks) to ~1e-7 relative (self-tested). Returns (G, rows, sum of weights)."""
    box = {}

    def pre(mod, args):
        box["h"] = args[0]
        raise _Stop

    d = int(ev.down[l].weight.shape[1])
    dev = ev.down[l].weight.device
    G = torch.zeros(d, d, device=dev, dtype=torch.float64)
    hk = ev.down[l].register_forward_pre_hook(pre)
    ntok, wsum = 0, 0.0
    try:
        for b in batches:
            Tm = max(aseqs[i]["n"] for i in b)
            x = torch.full((len(b), Tm), pad, dtype=torch.long, device=dev)
            for r, i in enumerate(b):
                x[r, :aseqs[i]["n"]] = torch.tensor(aseqs[i]["ids"], dtype=torch.long, device=dev)
            try:
                ev.nt.model(input_ids=x, use_cache=False, logits_to_keep=1)
                raise RuntimeError(f"layer {l}: the anchor capture hook did not fire")
            except _Stop:
                pass
            h = box.pop("h")
            X = torch.cat([h[r, :aseqs[i]["n"]] for r, i in enumerate(b)])
            Wr = torch.tensor([w for i in b for w in aseqs[i]["w"][:aseqs[i]["n"]]], dtype=torch.float32, device=dev)
            if Wr.numel() != X.shape[0]:
                raise RuntimeError(f"layer {l}: {Wr.numel()} row weights for {X.shape[0]} rows")
            Sr = Wr.double().sqrt()                                    # sqrt(w) X in float64: a PSD Gram (see the docstring)
            for c in range(0, X.shape[0], chunk):
                Xd = X[c:c + chunk].double() * Sr[c:c + chunk, None]
                G.addmm_(Xd.T, Xd)
                del Xd
            ntok += int(X.shape[0])
            wsum += float(Wr.double().sum())
            del h, x, X, Wr
    finally:
        hk.remove()
    G.div_(wsum)
    return G, ntok, wsum


@torch.no_grad()
def g0_and_rhs(H, groups, ents, chunk):
    """regmean_check.merge_layer's G (gram "mixed") and ridge right-hand side R, the same operations in the same order"""
    dev, d = H.device, H.shape[1]
    V = torch.stack([e["v"] for e in ents], 1).to(dev, torch.float32)
    G = torch.zeros(d, d, device=dev, dtype=torch.float64)
    R = torch.zeros(d, len(ents), device=dev, dtype=torch.float32)
    for g in groups:
        if g["w"] <= 0:
            continue
        cl = [j for j, e in enumerate(ents) if g["rule"] is not None and e["rule"] == g["rule"]]
        cols = torch.tensor(cl, dtype=torch.long, device=dev) if cl else None
        Vc = V.index_select(1, cols) if cl else None
        for c in g["rows"].split(chunk):
            X = H.index_select(0, c).float()
            G.add_((X.T @ X).double(), alpha=g["w"])
            if cl:
                R.index_add_(1, cols, (X.T @ (X @ Vc)) * g["w"])
            del X
    return G, R, V


@torch.no_grad()
def solve_grid(H, groups, ents, ridge, chunk, Gt, lambdas, cholesky):
    """{l0: vt [d, m]} for every l0 in lambdas (0 allowed: then the solve is merge_layer's), with lam = ridge tr(G0)/d;
    per l0: jitter, ||vt|| / ||v||, the anchor energy tr(Delta G_text Delta^T) relative to the stored edits'"""
    G0, R, V = g0_and_rhs(H, groups, ents, chunk)
    d = G0.shape[0]
    scale = float(G0.diagonal().sum()) / d
    lam = ridge * scale
    U = torch.stack([e["u"] for e in ents], 1).to(H.device, torch.float32)
    s = torch.tensor([float(e["s"]) for e in ents], device=H.device, dtype=torch.float64)
    W = (U.T @ U).double() * (s[:, None] * s[None, :])

    def energy(M):
        return float(((M.double().T @ Gt @ M.double()) * W).sum()) if Gt is not None else None

    e0 = energy(V)
    out, rec = {}, {}
    rhs = R.double()
    for l0 in lambdas:
        Am = G0.clone()
        if l0:
            Am.add_(Gt, alpha=float(l0))
        Am.diagonal().add_(lam)
        L, jit = cholesky(Am, scale)
        del Am
        x = torch.cholesky_solve(rhs, L).float()
        del L
        out[l0] = x
        en = energy(x)
        rec[l0] = {"lambda_ridge": lam, "jitter": jit,
                   "vnorm_ratio_mean": round(float((x.norm(dim=0) / V.norm(dim=0).clamp_min(1e-30)).mean()), 4),
                   "anchor_energy_rel_stored": (round(en / e0, 6) if (en is not None and e0) else None)}
    del G0, R, rhs
    return out, rec, {"trace_over_d_G0": scale, "trace_over_d_Gtext": (float(Gt.diagonal().sum()) / d if Gt is not None else None)}


def regmean_anchor_bundle(ev, models, union, inc, a, oc, control_tokens, dev_batch, primary, ans_path, tick, aseqs, grid):
    """regmean_check.regmean_bundles for one bundle (seed 0), the same calls in the same order, plus per layer the anchor
    Gram and the l0 grid. l0 = 0 = regmean_check.merge_layer exactly as regmean_bundles calls it.
    Returns ({l0: {(session id, entry i): {layer: vt}}}, record)."""
    import regmean_check as R
    import stack_check as S
    key, pool_q, pool_rec = R.select_data(union, a, oc)
    seqs, seq_rec, n_rows = R.build_sequences(ev, union, pool_q, key, a, control_tokens, dev_batch, ans_path)
    tick("answers")
    d_mlp = int(ev.down[0].weight.shape[1])
    cache_gib = n_rows * d_mlp * 2 / 2**30
    rec = {"pool_controls": pool_rec, "sequences": {"by_group": seq_rec, "rows_total": n_rows,
                                                    "cache_gib_per_layer": round(cache_gib, 3)},
           "gram_mode": a.gram_mode, "gram_check": bool(a.gram_check), "by_seed": {}}
    if cache_gib > a.max_cache_gib:
        raise RuntimeError(f"one layer's cached inputs need {cache_gib:.2f} GiB > --max-cache-gib {a.max_cache_gib}")
    if a.gram_mode != "mixed" or primary["kind"] != "ridge":
        raise RuntimeError("the anchor grid is defined for --gram-mode mixed and a ridge primary (GSCALE's v9regmean)")
    dev = ev.nt.device
    pad = ev.nt.tokenizer.pad_token_id
    pad = int(pad if pad is not None else ev.nt.tokenizer.eos_token_id)
    batches = R.act_batches(seqs, a.act_batch_tokens)
    abatches = R.act_batches(aseqs, a.act_batch_tokens)
    pos0 = torch.zeros(n_rows, dtype=torch.bool, device=dev)
    pos0[torch.tensor([x["off"] for x in seqs], dtype=torch.long, device=dev)] = True

    def rows_of(xs):
        return torch.cat([torch.arange(x["off"], x["off"] + x["n"]) for x in xs]).to(dev) if xs else \
            torch.zeros(0, dtype=torch.long, device=dev)

    ids = {s["session_id"] for s in inc}
    groups = []
    for s in inc:
        r = rows_of([x for x in seqs if x["group"] == s["session_id"]])
        groups.append({"name": s["session_id"], "rule": s["session_id"], "rows": r,
                       "w": (1.0 / max(1, r.numel())) if a.gram_weight == "mean" else 1.0})
    cr = rows_of([x for x in seqs if x["group"] == "controls" and x["owners"] & (ids | {"pool"})])
    groups.append({"name": "controls", "rule": None, "rows": cr,
                   "w": a.ctrl_weight * ((1.0 / max(1, cr.numel())) if a.gram_weight == "mean" else 1.0)})
    stores = {0.0: {}, **{l0: {} for l0 in grid}}
    rec["by_seed"]["0"] = {"rows_by_group": {g["name"]: int(g["rows"].numel()) for g in groups},
                           "weights": {g["name"]: g["w"] for g in groups}, "by_layer": {}}
    rec["anchor_rows"] = sum(x["n"] for x in aseqs)
    rec["anchor_weight"] = "1 / anchor rows (--gram-weight mean form), times l0"
    edit_of = {(s["session_id"], i): {e["layer"]: e for e in edits} for s in union for i, (edits, _) in enumerate(s["stack"])}
    layers = sorted({e["layer"] for s in union for edits, _ in s["stack"] for e in edits})
    nm = primary["name"]
    rec["layers"] = layers
    rec["anchor_tokens_forwarded"] = 0
    H = torch.empty(n_rows, d_mlp, dtype=torch.bfloat16, device=dev)
    try:
        ev.set_stack([])
        for l in layers:
            tl = time.time()
            ntok = R.capture(ev, l, seqs, batches, H, pad)
            models._count(int(round(ntok * (l + 1) / len(ev.down))), 0)
            ents = [{"rule": s["session_id"], "i": i, "u": edit_of[(s["session_id"], i)][l]["u"],
                     "v": edit_of[(s["session_id"], i)][l]["v"], "s": scale}
                    for s in inc for i, (_, scale) in enumerate(s["stack"]) if l in edit_of[(s["session_id"], i)]]
            if not ents:
                tick(f"layer {l}")
                continue
            V, vt, stats, vrec = R.merge_layer(H, groups, ents, [primary], pos0, a.chunk, gram=a.gram_mode)   # l0 = 0
            lrec = {"trace_over_d": S.rnd(stats["trace_over_d"], 6), "diag_max_over_mean": S.rnd(stats["diag_max_over_mean"], 2),
                    "pos0_trace_share": stats["pos0_trace_share"], "lambda": vrec[nm]["lambda"], "jitter": vrec[nm]["jitter"],
                    "vnorm_ratio_mean": S.rnd(S.mean(vrec[nm]["vnorm_ratio"]), 4)}
            for j, e in enumerate(ents):
                stores[0.0].setdefault((e["rule"], e["i"]), {})[l] = vt[nm][:, j].detach().cpu().clone()
            del V, vt
            if any("w" in x for x in aseqs):                             # 1.1-rmanchor D (wf): weighted rows
                Gt, atok, _ = text_gram_w(ev, l, aseqs, abatches, pad, a.chunk)
            else:
                Gt, atok = text_gram(ev, l, aseqs, abatches, pad, a.chunk)
            models._count(int(round(atok * (l + 1) / len(ev.down))), 0)
            rec["anchor_tokens_forwarded"] += int(round(atok * (l + 1) / len(ev.down)))
            vg, grec, gst = solve_grid(H, groups, ents, primary["value"], a.chunk, Gt, [0.0] + list(grid), R.cholesky)
            check0 = float((vg[0.0].cpu() - torch.stack([stores[0.0][(e["rule"], e["i"])][l] for e in ents], 1)).abs().max())
            for l0 in grid:
                for j, e in enumerate(ents):
                    stores[l0].setdefault((e["rule"], e["i"]), {})[l] = vg[l0][:, j].detach().cpu().clone()
            lrec.update(grid={str(k): v for k, v in grec.items()}, l0_zero_vs_merge_layer_maxabs=check0, **gst)
            rec["by_seed"]["0"]["by_layer"][str(l)] = lrec
            del Gt, vg
            torch.cuda.empty_cache()
            if l == layers[0] or l == layers[-1] or l % 8 == 0:
                log(f"layer {l}: {time.time() - tl:.1f} s; tr/d G0 {gst['trace_over_d_G0']:.4g}, G_text "
                    f"{gst['trace_over_d_Gtext']:.4g}; l0=0 vs merge_layer max |diff| {check0:.3g}; anchor energy "
                    f"{ {k: v['anchor_energy_rel_stored'] for k, v in grec.items()} }; "
                    f"max_memory_allocated {R.mem_now()} GiB")
            tick(f"layer {l}")
    finally:
        del H
        torch.cuda.empty_cache()
    bad = {l: x["l0_zero_vs_merge_layer_maxabs"] for l, x in rec["by_seed"]["0"]["by_layer"].items()
           if x["l0_zero_vs_merge_layer_maxabs"] != 0.0}
    rec["l0_zero_bit_identical_to_merge_layer"] = not bad
    rec["l0_zero_mismatch_layers"] = bad
    return stores, rec


# ---------------------------------------------------------------- --selftest (CPU)

def selftest():
    import regmean_check as R
    torch.manual_seed(0)
    ok_all, out = True, []

    def check(name, cond, detail=None):
        nonlocal ok_all
        ok_all = ok_all and bool(cond)
        out.append({"check": name, "ok": bool(cond), "detail": detail})

    d, m = 48, 4
    rows_rule, rows_ctrl, rows_text = 60, 80, 200
    H = (torch.randn(2 * rows_rule + rows_ctrl, d) * torch.linspace(0.2, 3.0, d)).to(torch.bfloat16)
    H[0, 3] = 40.0                                       # an outlier unit, as the MLP hidden has
    rr = [torch.arange(0, rows_rule), torch.arange(rows_rule, 2 * rows_rule), torch.arange(2 * rows_rule, H.shape[0])]
    groups = [{"name": "r1", "rule": "r1", "rows": rr[0], "w": 1.0 / rows_rule},
              {"name": "r2", "rule": "r2", "rows": rr[1], "w": 1.0 / rows_rule},
              {"name": "controls", "rule": None, "rows": rr[2], "w": 1.0 / rows_ctrl}]
    ents = [{"rule": "r1" if j < 2 else "r2", "i": j, "u": torch.randn(16), "v": torch.randn(d), "s": 2.0 ** (j - 1)}
            for j in range(m)]
    prim = R.parse_variants("ridge:0.01")[0]
    pos0 = torch.zeros(H.shape[0], dtype=torch.bool)
    pos0[0] = True
    _, vt_old, _, _ = R.merge_layer(H, groups, ents, [prim], pos0, 16, gram="mixed")
    # anchor rows: a low-dimensional subspace (rank 6) so a large l0 can zero Delta on it exactly
    B = torch.randn(6, d)
    Xt = (torch.randn(rows_text, 6) @ B).to(torch.bfloat16)
    Gt = (Xt.float().T @ Xt.float()).double() / rows_text
    vg, grec, gst = solve_grid(H, groups, ents, prim["value"], 16, Gt, [0.0, 1.0, 10.0, 1e3, 1e8], R.cholesky)
    x_old = vt_old[prim["name"]]
    check("l0 = 0 equals regmean_check.merge_layer bit for bit", torch.equal(vg[0.0], x_old),
          float((vg[0.0] - x_old).abs().max()))
    U = torch.stack([e["u"] for e in ents], 1)
    s = torch.tensor([e["s"] for e in ents])
    V = torch.stack([e["v"] for e in ents], 1)

    def out_on(M, X):                                    # ||X Delta^T||_F, Delta = sum_e s_e u_e m_e^T
        return float((((X.float() @ M) * s) @ U.T).norm())

    en = [grec[k]["anchor_energy_rel_stored"] for k in (0.0, 1.0, 10.0, 1e3, 1e8)]
    check("anchor energy does not increase with l0", all(a >= b - 1e-9 for a, b in zip(en, en[1:])), en)
    rel = out_on(vg[1e8], Xt) / max(out_on(V, Xt), 1e-30)
    check("a very large l0 (1e8) drives the merged Delta to 0 on the anchor inputs", rel < 1e-4, rel)
    rel3 = out_on(vg[1e3], Xt) / max(out_on(V, Xt), 1e-30)
    check("l0 = 1e3: the merged Delta on the anchor inputs < 1 % of the stored edits'", rel3 < 1e-2, rel3)
    rel0 = out_on(vg[0.0], Xt) / max(out_on(V, Xt), 1e-30)
    check("without the anchor the merged Delta is not 0 on the anchor inputs", rel0 > 0.05, rel0)
    # off the anchor subspace the rules still get an edit (l0 = 1e3; at 1e8 the bf16 rounding of the toy anchor rows, not
    # exactly rank 6, lets the anchor term press on every direction)
    rr1 = out_on(vg[1e3], H[rr[0]]) / max(out_on(vg[0.0], H[rr[0]]), 1e-30)
    check("l0 = 1e3: rule 1's rows keep > 50 % of their l0 = 0 merged output", rr1 > 0.5, rr1)
    check("the ridge is r tr(G0)/d at every l0 (the anchor does not raise it)",
          len({round(grec[k]["lambda_ridge"], 12) for k in grec}) == 1, [grec[k]["lambda_ridge"] for k in grec])
    # pick_primary
    base = 10.0
    byl = {1.0: {"ppl": 10.5}, 3.0: {"ppl": 10.09}, 10.0: {"ppl": 10.05}}
    p, tab, found = pick_primary(base, byl, [1.0, 3.0, 10.0])
    check("primary = smallest l0 within 1 %", p == 3.0 and found, tab)
    p2, _, found2 = pick_primary(base, {1.0: {"ppl": 12.0}, 3.0: {"ppl": 11.5}}, [1.0, 3.0])
    check("primary = the largest l0 when none is within 1 %", p2 == 3.0 and not found2, p2)
    check("grid parser refuses 0 and unsorted", _refuses("0,1") and _refuses("3,1") and parse_grid(GRID_DEFAULT) == [1, 3, 10, 30, 100, 300])
    rows = [" = A = \n", " text\n", " = = Sub = = \n", " more\n", " = B = \n", " b\n"]
    arts = articles_of(rows)
    check("articles split at first-level headings only", [t for _, t, _ in arts] == ["A", "B"] and arts[0][2] == "".join(rows[:4]),
          [(r, t) for r, t, _ in arts])
    # 1.1-rmanchor D: the weighted anchor Gram on a toy model (CPU)
    from types import SimpleNamespace

    class _ToyM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb, self.down = torch.nn.Embedding(40, 6), torch.nn.Linear(6, 3)

        def forward(self, input_ids, use_cache=False, logits_to_keep=1):
            return self.down(self.emb(input_ids) * 1.0)
    torch.manual_seed(1)
    tm = _ToyM()
    tev = SimpleNamespace(down=[tm.down], nt=SimpleNamespace(model=tm))
    tseqs = [{"ids": [1, 5, 7, 9, 2], "n": 5}, {"ids": [1, 3, 3], "n": 3}, {"ids": [1, 8, 6, 4], "n": 4}]
    tb = [[0, 1], [2]]
    with torch.no_grad():
        g1, n1 = text_gram(tev, 0, tseqs, tb, 0, 3)
        for x in tseqs:
            x["w"] = [1.0] * x["n"]
        g2, n2, w2 = text_gram_w(tev, 0, tseqs, tb, 0, 3)
        Xa1 = torch.cat([tm.emb(torch.tensor(x["ids"])) for x in tseqs]).double()
        g64 = Xa1.T @ Xa1 / 12
        check("D: text_gram_w with every w = 1 = the float64 Gram of the same rows, and text_gram to 1e-6 relative",
              float((g2 - g64).abs().max()) < 1e-12 and float((g1 - g2).abs().max()) <= 1e-6 * float(g2.abs().max())
              and n1 == n2 == w2 == 12, {"vs_float64": float((g2 - g64).abs().max()), "vs_text_gram": float((g1 - g2).abs().max())})
        tseqs[1]["w"] = [1.0, 5.0, 1.0]                                # up-weight one row (token 3 at position 1)
        g3, _, w3 = text_gram_w(tev, 0, tseqs, tb, 0, 3)
        Xa = torch.cat([tm.emb(torch.tensor(x["ids"])) for x in tseqs]).double()
        wa = torch.tensor([w for x in tseqs for w in x["w"]], dtype=torch.float64)
        hand = (Xa * wa[:, None]).T @ Xa / wa.sum()
        r = 5 + 1
        share_hand = float(wa[r] * Xa[r].square().sum() / (wa[:, None] * Xa.square()).sum())
        share_before = float(Xa[r].square().sum() / Xa.square().sum())
        check("D: the weighted Gram = sum w x x^T / sum w (by hand), and the up-weighted row's share of tr(G) rises",
              float((g3 - hand).abs().max()) < 1e-10 and w3 == 16.0 and share_hand > share_before,
              {"max_abs_diff": float((g3 - hand).abs().max()), "share_before": share_before, "share_after": share_hand})
    fw_ws = [{"ids": [1, 2, 3]}]
    fw_cs = [{"ids": [1, 2, 3, 4, 5, 6], "codes": [0, 4, 4, 3, 7, 6]}]   # format rows: codes 0, 3, 6 (3 of 6)
    fr = format_weights(fw_ws, fw_cs)
    check("D: format_weights gives the format rows half of the chat weight",
          abs(fr["format_share_of_chat"] - 0.5) < 1e-12 and fr["w_f"] == 1.0 and fw_cs[0]["w"] == [1.0] * 6, fr)
    fw_cs = [{"ids": [1, 2, 3, 4, 5, 6, 7, 8], "codes": [0, 4, 4, 4, 4, 4, 5, 6]}]   # 2 format, 6 other: w_f = 3
    fr = format_weights(fw_ws, fw_cs)
    check("D: w_f = (other chat rows) / (format rows) at share 1/2", fr["w_f"] == 3.0 and fw_cs[0]["w"][0] == 3.0
          and fw_cs[0]["w"][6] == 1.0 and abs(fr["format_share_of_chat"] - 0.5) < 1e-12, fr)
    tc = titles_check(["A", "B"], ["C"], ["D", "A"])
    check("titles check flags an overlap", not tc["disjoint"] and tc["anchor_x_test"] == ["A"], tc)
    print(json.dumps({"tool": "rm_anchor", "selftest": out, "ok": ok_all}, indent=1, default=str))
    return 0 if ok_all else 1


def _refuses(spec):
    try:
        parse_grid(spec)
        return False
    except ValueError:
        return True


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    print(__doc__)
