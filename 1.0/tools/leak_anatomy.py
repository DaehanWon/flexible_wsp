#!/usr/bin/env python3
"""1.1 LEAK: target-token leak anatomy. 탐색 분석, 사전 등록 아님 (exploratory, not pre-registered).
Plan: records/results/2026-12-01_2222_1.1_방법론_사전_계획.md, section "12-04 01:2x". Hypothesis under study (formed after
seeing the v9 perplexity damage): an edit raises the probability of its target token regardless of context and so takes
probability from ordinary text. The numbers here only shape the next method's hypotheses.

Sessions: the 79 1.0 sessions (mech_tool.list_b 51 + list_ref 28) and the 19 v9 range-suite edits (mech_tool2.list_v9),
loaded and installed exactly as mech_tool2 does (mech_tool.load_session -> EvalTarget.set_stack; the changed layers must
be the npz layers). Target: Gemma 3 4B IT bf16 (IWIBench NativeTarget), cs103.
Text: mech_tool2's perplexity windows (WikiText-103 test, rows joined with "", the first 49 x 1024 tokens, BOS + window,
no overlap); here the windows run 4 at a time (one forward per 4 windows, no per-token loop). Every window position
0..1023 predicts the next token (50,176 predictions).

Once per job (original weights): per position NLL_o and logsumexp, the final normed hidden h_o (input of the output
layer, kept in bf16), the mean next-token distribution pbar_o over the vocabulary, and the decoder-layer outputs of the
first 8 windows (bf16) for (e).
Per session (edit installed, one pass over the 49 windows):
 (a) mean ΔNLL per prediction; leak tokens = the tokens whose mean probability rose most, Δpbar = pbar_e - pbar_o; mass
     moved to the top k (k = 1, 5, 20) = sum of Δpbar over them; share of the total ΔNLL at the positions where the top
     leak token y1 gained probability (Δp_t(y1) > 0), and the share of positions where it gained.
 (b) the rule's target strings from the records (task objects: CounterFact target_new; IFEval keywords / end phrase /
     '"' / '<<' / '{' and '```'; IWIBench code words, JSON '{', preferred terms, the updated answer); a target token =
     the first token of a target string, with and without a leading space, as written, lower case and capitalised.
     match = y1 is a target token; also the best rank of a target token in the Δpbar order. Rules without a single
     target token (lower case, no comma, a response language) have none.
 (c) mean and std over the positions of Δlogit_t(y1) (logits recomputed from the stored final normed hidden and the
     output-layer row: exact for a linear head without bias; checked against the model's logits on window 0).
 (d) cosine of the mean final normed Δh (over the 50,176 positions) with W_U[y] (y = y1, and the target token with the
     largest Δpbar when there is one); per layer, cosine of the mean down_proj direct write ΔW_l xbar_l (xbar_l = mean
     down_proj input of the edited forward) with W_U[y].
 (e) per layer mean_t ||h_e,l - h_o,l|| / mean_t ||h_o,l|| on the first 8 windows (8,192 positions, decoder-layer outputs).
 (f) per layer spectral norm of ΔW_l = W1_l - W0_l (the installed bf16 difference, float32; power iteration, 100 steps).
 Δppl% = 100 (exp(mean NLL_e) / exp(mean NLL_o) - 1) from these same passes (one GPU type, one code path for all 98);
 the recorded Δppl% (1.0: cs103 1.1_MECHT2_*; v9: penguin 1.1_GENEVAL_rs_v9) is kept next to it.
Aggregate (--aggregate, CPU): Spearman ρ of every per-session scalar with Δppl% (ours and recorded) for v9, 1.0, pooled.
FLOPs = 2 x 3,880,263,168 x tokens forwarded (BOS + 1024 per window), plus the spectral norms (not counted).

Run (cs103, through run.py, launcher n; 24 GiB size): run.py --run-id 1.1_LEAK_<k> --job 1.0/tools/leak_anatomy.py
--experiment 1.1_LEAK --kind check -- --group k/N ; aggregate: ... -- --aggregate --runs 1.1_LEAK_0,..
--recorded-v9 <path to 1.1_GENEVAL_rs_v9/result.json> ; dry run: leak_anatomy.py --dry-run --group k/N
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mech_tool as M                                                          # noqa: E402
import mech_tool2 as M2                                                        # noqa: E402
import wsp_core as C                                                           # noqa: E402

TOOL, VERSION = "leak_anatomy", "leak-1"
LABEL = "탐색 분석, 사전 등록 아님"
NW, WL = M2.PPL_WINDOWS, M2.PPL_LEN
NW_H, BATCH_W, KS, N_LEAK = 8, 4, (1, 5, 20), 20
log, rnd, write_json = M.log, M.rnd, M.write_json_atomic


def all_sessions():
    return M.list_b() + M.list_ref() + M2.list_v9()


def pick(args):
    rows = all_sessions()
    if args.sessions:
        keys = [k.strip() for k in args.sessions.split(",") if k.strip()]
        by = {s["key"]: s for s in rows}
        bad = [k for k in keys if k not in by]
        if bad:
            raise SystemExit(f"refused: unknown sessions {bad}")
        return [by[k] for k in keys]
    if args.group:
        k, n = (int(x) for x in args.group.split("/"))
        return [s for i, s in enumerate(rows) if i % n == k]
    return rows


# ---------------------------------------------------------------- targets from the records

def target_strings(task):
    """(strings, kind) of the rule's literal target, read from the task object; ([], reason) when the rule has none"""
    src = task.source
    tgt = task.test[task.target_group] + task.dev[task.target_group]
    if src == "counterfact":
        return [task.ep["target_new"]], "CounterFact target_new"
    if src.startswith("ifeval"):
        iid, kw = task.ep["instruction_id"], task.ep.get("kwargs") or {}
        if iid == "keywords:existence":
            return list(kw.get("keywords") or []), "IFEval keywords"
        if iid == "startend:end_checker":
            return [kw["end_phrase"]], "IFEval end phrase"
        if iid == "startend:quotation":
            return ['"'], "IFEval quotation mark"
        if iid == "detectable_format:title":
            return ["<<"], "IFEval title marker"
        if iid == "detectable_format:json_format":
            return ["{", "```"], "IFEval JSON markers"
        return [], f"no single target token ({iid})"
    rules = {it.get("rule") for it in tgt}
    if rules == {"convention_output_code"}:
        return sorted({it["label"] for it in tgt}), "IWIBench code words"
    if rules == {"convention_structured_json"}:
        return ["{"], "IWIBench JSON object"
    if rules == {"convention_terminology"}:
        return sorted({it["preferred"] for it in tgt}), "IWIBench preferred term"
    if rules == {"exact"} and task.family == "factual_update":
        return sorted({it["answers"][0] for it in tgt}), "IWIBench updated answer"
    return [], f"no single target token ({','.join(sorted(r or '' for r in rules))})"


def target_token_ids(tok, strings):
    ids = set()
    for s in strings:
        for v in {s, s.lower(), s[:1].upper() + s[1:]}:
            for w in (v, " " + v):
                t = tok(w, add_special_tokens=False).input_ids
                if t:
                    ids.add(int(t[0]))
    return sorted(ids)


# ---------------------------------------------------------------- the passes

class Lab:
    def __init__(self, prog):
        self.meter = M.Meter()
        self.models = M.EvalOnly(prog, self.meter)
        self.ev = self.models.ev
        self.nt = self.ev.nt
        self.tok = self.nt.tokenizer
        self.dev = self.nt.device
        self.layers = list(self.ev.layers)
        self.L = len(self.layers)
        tm = self.nt.model.model
        tm = tm.language_model if hasattr(tm, "language_model") else tm
        self.norm = tm.norm
        self.head = self.nt.model.get_output_embeddings()
        cfg = getattr(self.nt.model.config, "text_config", self.nt.model.config)
        self.cap = getattr(cfg, "final_logit_softcapping", None)
        self.bos = self.tok.bos_token_id
        self.ids, self.prov = M.wiki_tokens(self.tok, NW * WL)
        self.cap_layers = False
        self.xsum = None
        self.store = {}
        for l, layer in enumerate(self.layers):
            layer.register_forward_hook(self._layer_hook(l))
            layer.mlp.down_proj.register_forward_pre_hook(self._down_pre(l))
        self.norm.register_forward_hook(self._norm_hook)

    def _layer_hook(self, l):
        def hook(mod, args, out):
            if self.cap_layers:
                h = out[0] if isinstance(out, tuple) else out
                self.store[l] = h.detach()
        return hook

    def _down_pre(self, l):
        def hook(mod, args):
            if self.xsum is not None:
                x = args[0]
                self.xsum[l] += x[:, :WL].float().sum((0, 1)).double()
        return hook

    def _norm_hook(self, mod, args, out):
        self.store["final"] = out.detach()

    def logits_of(self, h, rows):
        z = h.float() @ self.head.weight[rows].float().t()
        return self.cap * torch.tanh(z / self.cap) if self.cap else z

    @torch.inference_mode()
    def text_pass(self, edited_ref=None):
        """one pass over the 49 windows. Returns per-position NLL and logsumexp (float32 [50176]), the final normed
        hidden (bf16 [50176, d]), the mean next-token distribution (float64 [V]), the summed down_proj inputs (edited
        pass), the layer outputs of the first 8 windows (original pass) or the per-layer Δh / h norms vs edited_ref."""
        n = NW * WL
        nll = torch.empty(n, dtype=torch.float32, device=self.dev)
        lse = torch.empty(n, dtype=torch.float32, device=self.dev)
        hfin = torch.empty(n, self.head.weight.shape[1], dtype=torch.bfloat16, device=self.dev)
        psum = torch.zeros(self.head.weight.shape[0], dtype=torch.float64, device=self.dev)
        layers_keep = [] if edited_ref is None else None
        dh = torch.zeros(self.L, dtype=torch.float64, device=self.dev)
        hn = torch.zeros(self.L, dtype=torch.float64, device=self.dev)
        self.xsum = torch.zeros(self.L, self.layers[0].mlp.down_proj.weight.shape[1], dtype=torch.float64, device=self.dev) \
            if edited_ref is not None else None
        chk = None
        for w0 in range(0, NW, BATCH_W):
            ws = list(range(w0, min(NW, w0 + BATCH_W)))
            x = torch.tensor([[self.bos] + self.ids[w * WL:(w + 1) * WL] for w in ws], device=self.dev)
            self.cap_layers = w0 < NW_H
            self.store = {}
            lg = self.nt.model(input_ids=x, use_cache=False).logits                  # [B, WL + 1, V]
            self.meter.add(x.numel(), 0, "edited" if edited_ref is not None else "original")
            hf = self.store["final"][:, :WL]
            for b, w in enumerate(ws):
                sl = slice(w * WL, (w + 1) * WL)
                hfin[sl] = hf[b].to(torch.bfloat16)
                tgt = x[b, 1:]
                for s in range(0, WL, 256):
                    z = lg[b, s:s + 256].float()
                    ls = torch.logsumexp(z, -1)
                    lse[sl.start + s:sl.start + s + z.shape[0]] = ls
                    nll[sl.start + s:sl.start + s + z.shape[0]] = ls - z.gather(1, tgt[s:s + 256, None])[:, 0]
                    psum += torch.exp(z - ls[:, None]).sum(0).double()
                if w == 0:                             # the recomputed logits must be the model's
                    rows = torch.tensor([int(tgt[0]), int(tgt[1]), 0], device=self.dev)
                    chk = float((self.logits_of(hf[b, :8], rows) - lg[b, :8][:, rows].float()).abs().max())
            if self.cap_layers:
                for l in range(self.L):
                    h = self.store[l][:, :WL]
                    if edited_ref is None:
                        layers_keep.append((w0, l, h.to(torch.bfloat16)))
                    else:
                        ref = edited_ref[(w0, l)].float()
                        dh[l] += (h.float() - ref).norm(dim=-1).double().sum()
                        hn[l] += ref.norm(dim=-1).double().sum()
            del lg
            self.store = {}
        self.cap_layers = False
        xs, self.xsum = self.xsum, None
        out = {"nll": nll, "lse": lse, "hfin": hfin, "pbar": psum / n, "logit_check_max_abs": chk}
        if edited_ref is None:
            out["layers"] = {(w0, l): h for w0, l, h in layers_keep}
        else:
            out["dh_over_h"] = (dh / hn).float().cpu()
            out["xbar"] = (xs / n).float()
        return out


def spec_norm(d, iters=100):
    """largest singular value by power iteration (fixed start); exact after one step for a rank-1 ΔW"""
    g = torch.Generator(device=d.device).manual_seed(0)
    v = torch.randn(d.shape[1], generator=g, device=d.device)
    v = v / v.norm()
    for _ in range(iters):
        u = d @ v
        un = u.norm()
        if float(un) == 0.0:
            return 0.0
        v = d.t() @ (u / un)
        v = v / v.norm()
    return float((d @ v).norm())


def spearman(a, b):
    from scipy.stats import spearmanr
    pts = [(x, y) for x, y in zip(a, b) if x is not None and y is not None and math.isfinite(x) and math.isfinite(y)]
    if len(pts) < 4:
        return {"n": len(pts), "rho": None, "p": None}
    r = spearmanr([p[0] for p in pts], [p[1] for p in pts])
    return {"n": len(pts), "rho": rnd(float(r.statistic), 4), "p": float(r.pvalue)}


# ---------------------------------------------------------------- one session

def process(lab, T, tcfg, s, orig, recorded):
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    _, pairs, _, info, ref = M.load_session(s)
    task = T.make_task(ref, tcfg["items"])
    strings, tkind = target_strings(task)
    tids = target_token_ids(lab.tok, strings)
    lab.ev.set_stack(pairs)
    changed = [l for l, (m, w0) in enumerate(zip(lab.ev.down, lab.ev.W0)) if not torch.equal(m.weight, w0)]
    want = sorted({l for ls in info["layers"] for l in ls})
    if changed != want:
        lab.ev.set_stack([])
        raise RuntimeError(f"changed layers {changed} != npz layers {want}")
    try:
        ed = lab.text_pass(edited_ref=orig["layers"])
        dW_spec = []
        dW_l = {}
        for l in range(lab.L):
            if l in changed:
                d = lab.ev.down[l].weight.float() - lab.ev.W0[l].float()
                dW_spec.append(rnd(spec_norm(d), 5))
                dW_l[l] = d @ ed["xbar"][l]                         # mean direct write of layer l [d]
                del d
            else:
                dW_spec.append(0.0)
    finally:
        lab.ev.set_stack([])
    if [l for l, (m, w0) in enumerate(zip(lab.ev.down, lab.ev.W0)) if not torch.equal(m.weight, w0)]:
        raise RuntimeError("restore failed")
    n = NW * WL
    dnll = ed["nll"] - orig["nll"]
    dp = (ed["pbar"] - orig["pbar"])
    top = torch.topk(dp, N_LEAK)
    leak = [int(i) for i in top.indices.tolist()]
    order = torch.argsort(dp, descending=True)
    rank_of = {}
    for t in tids:
        rank_of[t] = int((order == t).nonzero()[0, 0]) + 1
    y1 = leak[0]
    ytgt = min(tids, key=lambda t: rank_of[t]) if tids else None
    # per-position logits and probabilities of y1 (and the best target token), original and edited
    ys = [y1] + ([ytgt] if ytgt is not None and ytgt != y1 else [])
    rows = torch.tensor(ys, device=lab.dev)
    zo = torch.cat([lab.logits_of(orig["hfin"][s0:s0 + 4096], rows) for s0 in range(0, n, 4096)])
    ze = torch.cat([lab.logits_of(ed["hfin"][s0:s0 + 4096], rows) for s0 in range(0, n, 4096)])
    po = torch.exp(zo - orig["lse"][:, None])
    pe = torch.exp(ze - ed["lse"][:, None])
    gain = (pe[:, 0] - po[:, 0]) > 0
    dl = ze[:, 0] - zo[:, 0]
    tot = float(dnll.double().sum())
    mean_dh = ed["hfin"].float().mean(0) - orig["hfin"].float().mean(0)
    Wu = lab.head.weight

    def cosw(v, y):
        return rnd(float(F.cosine_similarity(v.float(), Wu[y].float(), dim=0)), 5) if y is not None else None
    ppl_o, ppl_e = math.exp(float(orig["nll"].double().mean())), math.exp(float(ed["nll"].double().mean()))
    res = {"tool": TOOL, "version": VERSION, "label": LABEL, "session": s, "task_id": task.task_id,
           "install": {k: info[k] for k in ("n_stack", "scales", "strength_k")}, "changed_layers": changed,
           "dppl_pct_ours": 100.0 * (ppl_e / ppl_o - 1.0), "ppl_ours": {"original": ppl_o, "edited": ppl_e},
           "dppl_pct_recorded": recorded.get(s["key"]),
           "a": {"mean_dnll_per_token": float(dnll.double().mean()),
                 "mass_to_topk": {str(k): float(dp[leak[:k]].sum()) for k in KS},
                 "leak_tokens": [{"id": t, "str": lab.tok.decode([t]), "dpbar": float(dp[t]),
                                  "pbar_orig": float(orig["pbar"][t])} for t in leak],
                 "share_dnll_at_y1_gain": (float(dnll[gain].double().sum()) / tot) if tot != 0 else None,
                 "share_positions_y1_gain": float(gain.float().mean()), "dnll_total": tot},
           "b": {"target_kind": tkind, "target_strings": strings, "target_token_ids": tids,
                 "target_tokens": [lab.tok.decode([t]) for t in tids], "y1": {"id": y1, "str": lab.tok.decode([y1])},
                 "y1_is_target": (y1 in tids) if tids else None,
                 "best_target_rank": min(rank_of.values()) if tids else None,
                 "best_target_token": {"id": ytgt, "str": lab.tok.decode([ytgt]), "dpbar": float(dp[ytgt])} if tids else None},
           "c": {"dlogit_y1_mean": float(dl.mean()), "dlogit_y1_std": float(dl.std()),
                 "dlogit_target_mean": float((ze[:, 1] - zo[:, 1]).mean()) if len(ys) > 1 else
                 (float(dl.mean()) if ytgt == y1 and ytgt is not None else None)},
           "d": {"cos_mean_dh_final_y1": cosw(mean_dh, y1), "cos_mean_dh_final_target": cosw(mean_dh, ytgt),
                 "mean_dh_final_norm": float(mean_dh.norm()),
                 "cos_direct_write_y1_per_layer": [cosw(dW_l[l], y1) if l in dW_l else None for l in range(lab.L)],
                 "cos_direct_write_target_per_layer": [cosw(dW_l[l], ytgt) if (l in dW_l and ytgt is not None) else None
                                                       for l in range(lab.L)]},
           "e": {"dh_over_h_per_layer": [rnd(float(x), 6) for x in ed["dh_over_h"].tolist()],
                 "positions": NW_H * WL},
           "f": {"dW_spectral_norm_per_layer": dW_spec},
           "checks": {"logit_recompute_max_abs_edited": ed["logit_check_max_abs"]},
           "flops": 2 * M.N_PARAMS * NW * (WL + 1), "seconds": round(time.time() - t0, 1),
           "max_memory_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3)}
    dwc = [abs(x) for x in res["d"]["cos_direct_write_y1_per_layer"] if x is not None]
    res["summary"] = {"dppl_pct_ours": res["dppl_pct_ours"], "dppl_pct_recorded": res["dppl_pct_recorded"],
                      "mean_dnll": res["a"]["mean_dnll_per_token"], "mass_top1": res["a"]["mass_to_topk"]["1"],
                      "mass_top5": res["a"]["mass_to_topk"]["5"], "mass_top20": res["a"]["mass_to_topk"]["20"],
                      "share_dnll_y1_gain": res["a"]["share_dnll_at_y1_gain"],
                      "dlogit_y1_mean": res["c"]["dlogit_y1_mean"], "dlogit_y1_std": res["c"]["dlogit_y1_std"],
                      "cos_final_y1": res["d"]["cos_mean_dh_final_y1"], "cos_final_target": res["d"]["cos_mean_dh_final_target"],
                      "max_abs_cos_direct_write_y1": max(dwc) if dwc else None,
                      "dh_over_h_last": res["e"]["dh_over_h_per_layer"][-1],
                      "dh_over_h_max": max(res["e"]["dh_over_h_per_layer"]),
                      "dW_spec_sum": sum(dW_spec), "dW_spec_max": max(dW_spec),
                      "y1_is_target": res["b"]["y1_is_target"], "best_target_rank": res["b"]["best_target_rank"]}
    return res


# ---------------------------------------------------------------- aggregate

SCALARS = ("mean_dnll", "mass_top1", "mass_top5", "mass_top20", "share_dnll_y1_gain", "dlogit_y1_mean", "dlogit_y1_std",
           "cos_final_y1", "cos_final_target", "max_abs_cos_direct_write_y1", "dh_over_h_last", "dh_over_h_max",
           "dW_spec_sum", "dW_spec_max", "best_target_rank")


def aggregate(out_dir, runs):
    rows = []
    for run in runs:
        for f in sorted((C.V / "runs" / run / "sessions").glob("*/result.json")):
            r = C.read_json(f)
            if r and r.get("summary"):
                rows.append({"key": r["session"]["key"], "group": "v9" if r["session"]["list"] == "v9" else "1.0",
                             "list": r["session"]["list"], "who": r["session"]["who"], "task": r["session"]["task"],
                             "target_kind": r["b"]["target_kind"], "y1": r["b"]["y1"]["str"],
                             "target_tokens": r["b"]["target_tokens"], **r["summary"]})
    out = {"tool": TOOL, "label": LABEL, "n": len(rows), "by_group": {}, "rows": rows,
           "rule": "Spearman ρ (scipy.stats.spearmanr, two-sided p) of each per-session scalar with Δppl%; ours = the "
                   "same cs103 passes for all 98 (one basis), recorded = 1.0 from cs103 MECHT2 and v9 from penguin "
                   "GENEVAL (two bases; pooled recorded values mix them and are listed only for reference)"}
    for g, sel in (("v9", lambda r: r["group"] == "v9"), ("1.0", lambda r: r["group"] == "1.0"), ("pooled", lambda r: True)):
        rs = [r for r in rows if sel(r)]
        tab = {}
        for k in SCALARS:
            tab[k] = {"vs_dppl_ours": spearman([r[k] for r in rs], [r["dppl_pct_ours"] for r in rs]),
                      "vs_dppl_recorded": spearman([r[k] for r in rs], [r["dppl_pct_recorded"] for r in rs])}
        y = [r["y1_is_target"] for r in rs if r["y1_is_target"] is not None]
        out["by_group"][g] = {"n": len(rs), "spearman": tab, "y1_is_target": {"defined": len(y), "true": sum(y)},
                              "ours_vs_recorded_dppl": spearman([r["dppl_pct_ours"] for r in rs],
                                                                [r["dppl_pct_recorded"] for r in rs])}
    write_json(out_dir / "result.json", out)
    log(f"aggregate: {len(rows)} sessions")


def recorded_dppl(v9_path):
    rec = {}
    for f in sorted(C.V.glob("runs/1.1_MECHT2_*/sessions/*/result.json")):
        r = C.read_json(f)
        if r and r.get("ppl") and r.get("session"):
            rec[r["session"]["key"]] = r["ppl"]["delta_pct"]
    if v9_path and Path(v9_path).exists():
        for x in C.read_json(Path(v9_path)).get("sessions") or []:
            if x.get("ppl_pct_vs_base") is not None:
                rec[f"{x['run_id']}__{x['session_id']}"] = x["ppl_pct_vs_base"]
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir")
    ap.add_argument("--config")
    ap.add_argument("--group")
    ap.add_argument("--sessions")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--runs")
    ap.add_argument("--recorded-v9", default=str(C.ROOT / "data" / "leak" / "1.1_GENEVAL_rs_v9_result.json"))
    args = ap.parse_args([a for a in sys.argv[1:] if a != "--"])
    out_dir = Path(args.run_dir or os.environ.get("RUN_DIR") or ".")
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.aggregate:
        aggregate(out_dir, [x for x in (args.runs or "").split(",") if x])
        return 0
    rows = pick(args)
    if args.smoke or os.environ.get("RUN_SMOKE") == "1":
        rows = rows[:2]
    import tasks as T
    tcfg = C.load_yaml(C.V / "configs" / "tool.yaml")
    rec = recorded_dppl(args.recorded_v9)
    if args.dry_run:
        out = []
        for s in rows:
            _, _, _, info, ref = M.load_session(s)
            task = T.make_task(ref, tcfg["items"])
            strings, kind = target_strings(task)
            out.append({"key": s["key"], "list": s["list"], "task": s["task"], "target_kind": kind, "targets": strings,
                        "layers": sorted({l for ls in info["layers"] for l in ls}), "dppl_recorded": rec.get(s["key"])})
        plan = {"windows": NW, "window_len": WL, "batch_windows": BATCH_W, "hidden_windows": NW_H,
                "tokens_per_pass": NW * (WL + 1), "passes": 1 + len(rows),
                "flops_total": 2 * M.N_PARAMS * NW * (WL + 1) * (1 + len(rows)),
                "memory_plan_gib": {"target_bf16": 8.6, "logits_batch_bf16": round(BATCH_W * (WL + 1) * 262208 * 2 / 2**30, 2),
                                    "final_hidden_two_passes_bf16": round(2 * NW * WL * 2560 * 2 / 2**30, 2),
                                    "layer_outputs_8_windows_bf16": round(NW_H * WL * 34 * 2560 * 2 / 2**30, 2),
                                    "layer_outputs_batch_capture": round(BATCH_W * (WL + 1) * 34 * 2560 * 2 / 2**30, 2),
                                    "dW_one_layer_float32": round(2560 * 10240 * 4 / 2**30, 2)}}
        print(json.dumps({"dry_run": True, "label": LABEL, "n": len(rows), "plan": plan, "sessions": out},
                         ensure_ascii=False, indent=1))
        return 0
    if not (args.run_dir or os.environ.get("RUN_DIR")):
        sys.exit("refused: --run-dir is required outside run.py")
    prog = C.Progress(path=Path(os.environ["RUN_PROGRESS"]) if os.environ.get("RUN_PROGRESS") else out_dir / "progress.json")
    M.memory_guard()
    torch.set_grad_enabled(False)
    prog.update(stage="load", n=len(rows), k=0, errors=0, last_progress_at=C.now_kst())
    lab = Lab(prog)
    if [l for l, (m, w0) in enumerate(zip(lab.ev.down, lab.ev.W0)) if not torch.equal(m.weight, w0)]:
        raise SystemExit("the target does not start from the original weights")
    t0 = time.time()
    orig = lab.text_pass()
    job = {"tool": TOOL, "version": VERSION, "label": LABEL, "n_sessions": len(rows), "data": lab.prov,
           "ppl_original": math.exp(float(orig["nll"].double().mean())), "logit_recompute_max_abs": orig["logit_check_max_abs"],
           "final_logit_softcapping": lab.cap, "original_pass_seconds": round(time.time() - t0, 1),
           "device": torch.cuda.get_device_name(0)}
    log(f"original pass: ppl {job['ppl_original']:.6f}, logit check {job['logit_recompute_max_abs']}")
    errors = []
    for i, s in enumerate(rows):
        prog.update(stage=s["key"], k=i, last_progress_at=C.now_kst())
        sdir = out_dir / "sessions" / s["key"]
        if (sdir / "result.json").exists():
            continue
        sdir.mkdir(parents=True, exist_ok=True)
        try:
            res = process(lab, T, tcfg, s, orig, rec)
            write_json(sdir / "result.json", res)
            sm = res["summary"]
            log(f"{s['key']}: Δppl {sm['dppl_pct_ours']:+.2f}% (rec {sm['dppl_pct_recorded']}), mass top1 "
                f"{sm['mass_top1']:.4f}, y1 {res['b']['y1']['str']!r} target {res['b']['y1_is_target']}, {res['seconds']} s")
        except Exception as e:                                         # noqa: BLE001
            import traceback
            errors.append({"key": s["key"], "error": f"{type(e).__name__}: {e}"})
            write_json(sdir / "error.json", {"error": traceback.format_exc()})
            log(f"{s['key']}: ERROR {type(e).__name__}: {e}")
            lab.ev.set_stack([])
        torch.cuda.empty_cache()
    job.update(errors=errors, seconds=round(time.time() - t0, 1), flops_total=2 * M.N_PARAMS * NW * (WL + 1) * (1 + len(rows)),
               max_memory_allocated_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3), finished_at=C.now_kst())
    write_json(out_dir / "result.json", job)
    prog.update(stage="done", k=len(rows), errors=len(errors), last_progress_at=C.now_kst())
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
