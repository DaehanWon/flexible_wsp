#!/usr/bin/env python3
"""1.1 FMDIAG (ledger kind check; no training, no test item read, no generation beyond RegMean's own answers): why does
training-free RegMean merging of 4-12-layer CounterFact fact edits collapse (fact retention 0.32 / 0.11 / 0.00) while the
34-layer edits of the same cases keep 0.77 / 0.62 / 0.81?  Pre-registered 12-03 15:15 (results 0):
1.1/prereg/fmerge_diag.json and records/results/2026-12-01_2222_1.1_방법론_사전_계획.md, '12-03 15:15 사전 등록'.

One job = one bundle (b1/b2/b3) x one material (l412 / l34) of 1.1/prereg/factmerge.json.

Inputs (exactly regmean_check --scale's; regmean_check and its tree are imported UNCHANGED, cs103 code/mergescale_04533e6
= 1.1/variants/1.1-mergescale): S.load_sessions over the pool file, draw_bundles(sel, 12, [0]) for the bundle order (the
merged npz's entry index j), the union sorted by (task, episode, session id), every rule's write_tool.Session (as main_scale
builds it; the solo dev evaluation is skipped, it does not touch the inputs), select_data -> build_sequences (expert answers,
controls) -> act_batches -> capture per layer (down_proj input h of the ORIGINAL model at every position). Groups and weights
as regmean_bundles builds them (w = 1 / rows, controls x --ctrl-weight).

Per layer (all 34 captured; the edit metrics on the material's edited layers only):
  M1 overlap      cos_F(G_i, G_j) = tr(G_i G_j) / (||G_i||_F ||G_j||_F) over the 66 pairs, computed as
                  ||X_i X_j^T||_F^2 / (||X_i X_i^T||_F ||X_j X_j^T||_F) (w cancels); also without each sequence's position 0
  M2 key cross    (v_i^T G_j v_i) / (v_i^T G_i v_i) for j != i (G with w = 1 / rows: mean squared firing), and vs G_ctrl
  M3 rho          rho_i^l = sum_x <dW* x, dW_i x> / sum_x ||dW_i x||^2 over x in X_i; dW_i = s_i u_i v_i^T (stored edit),
                  dW* = sum_j s_j u_j vt_j^T (vt = the SAVED regmean_seed0_N12.npz of the FMERGE run). Stored per layer as
                  num / den (den = s_i^2 ||u_i||^2 mean_x (v_i.x)^2, the edit's mean output energy) so a layer set's rho is
                  sum num / sum den; num split into the j = i term (self) and the rest (cross).
  reproduction    merge_layer (ridge 0.01, the FMERGE --gram-mode mixed) on our groups vs the saved vt: cosine per entry
                  and relative difference; saved u / scale vs the stored edit; answers vs the FMERGE answers.jsonl
                  (first stack_check.ANSWER_CHARS characters, matched by question[:200]).
  retention       the FMERGE test_rows.jsonl, variant regmean_ridge0.01, retention_test per session (None: solo test 0).

Outputs (run folder): fmdiag.json (partial while running), result.json (the same, at the end), answers.jsonl.
--read-runs id,id,...: no GPU; reads those runs' result.json and prints the registered H1 / H2 / H3 verdicts (needs all 6).

Run (penguin, in the code tree):
  python 1.0/tools/run.py --run-id 1.1_FMDIAG_<b>_<m> --job 1.0/tools/fmerge_diag.py --experiment 1.1_FMDIAG --kind check
         --git-commit <c> -- --pool <abs>/1.1/prereg/factmerge_<b>_<m>.json --fmerge-run <abs FMERGE run folder>
  --smoke (run.py): only --smoke-cases rules (the bundle's first ones) and --smoke-layers; numbers not usable.
Memory: model ~9.7 GiB + one layer's inputs (rows x 10240 bf16, ~1.3 GiB at 12 rules) + merge_layer's float64 G / factor
(~2.5 GiB) + one rule's float32 rows (~0.1 GiB). --gpu-cap-gib 30 as FMERGE.
"""
import argparse
import collections
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsp_core as C                                                           # noqa: E402
import tasks as T                                                              # noqa: E402
import run_1_1_auto as A                                                       # noqa: E402
import stack_check as S                                                        # noqa: E402
import write_tool as W                                                         # noqa: E402
import regmean_check as RC                                                     # noqa: E402

TOOL, VERSION = "fmerge_diag", "fmdiag-1"
PRIMARY = "ridge:0.01"                       # the FMERGE primary (regmean_check PRIMARY_DEFAULT)
SETS = {"E412": range(4, 13), "L1333": range(13, 34), "L0003": range(0, 4)}
SEED = 20261205
NPERM = 10000


def log(msg):
    print(f"[fmdiag {C.now_kst()}] {msg}", flush=True)


def rnd(x, n=6):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else round(float(x), n)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def desc(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return {"n": 0}
    a = np.asarray(xs, float)
    return {"n": len(xs), "mean": rnd(a.mean()), "median": rnd(np.median(a)), "min": rnd(a.min()), "max": rnd(a.max())}


# ---------------------------------------------------------------- per-layer metrics

@torch.no_grad()
def layer_metrics(H, rule_rows, pos0, ctrl_rows, ents, vt_saved, chunk):
    """H [rows, d] bf16 (this layer's inputs); rule_rows {sid: cuda long rows}; pos0 bool [rows]; ctrl_rows cuda long;
    ents [dict(sid, u, v, s)] (this layer's stored entries, bundle order) or []; vt_saved {sid: vt [d]} -> record"""
    sids = list(rule_rows)
    # M1 overlap: tr(G_i G_j) via ||X_i X_j^T||_F^2 (float32, TF32 off), with and without position 0
    X = {s: H.index_select(0, rule_rows[s]).float() for s in sids}
    keep = {s: ~pos0.index_select(0, rule_rows[s]) for s in sids}
    tr, tr0 = {}, {}
    for a_i, a in enumerate(sids):
        for b in sids[a_i:]:
            P = X[a] @ X[b].T
            tr[(a, b)] = float(P.double().square().sum())
            Pk = P[keep[a]][:, keep[b]]
            tr0[(a, b)] = float(Pk.double().square().sum())
            del P, Pk
    pairs, pairs0 = [], []
    for a_i, a in enumerate(sids):
        for b in sids[a_i + 1:]:
            pairs.append(tr[(a, b)] / math.sqrt(tr[(a, a)] * tr[(b, b)]) if tr[(a, a)] > 0 and tr[(b, b)] > 0 else None)
            pairs0.append(tr0[(a, b)] / math.sqrt(tr0[(a, a)] * tr0[(b, b)]) if tr0[(a, a)] > 0 and tr0[(b, b)] > 0 else None)
    rec = {"overlap": rnd(mean(pairs)), "overlap_no_pos0": rnd(mean(pairs0)), "n_pairs": len(pairs),
           "overlap_pairs": [rnd(x, 5) for x in pairs]}
    if not ents:
        del X
        return rec
    # M2 / M3: projections of every rule's rows (and the controls) on the stored keys v and the saved merged keys vt
    dev = H.device
    V = torch.stack([e["v"] for e in ents], 1).to(dev, torch.float32)                  # [d, m]
    Vt = torch.stack([vt_saved[e["sid"]] for e in ents], 1).to(dev, torch.float32)
    U = torch.stack([e["u"] for e in ents], 1).to(dev, torch.float64)                  # [d_model, m]
    s = torch.tensor([e["s"] for e in ents], dtype=torch.float64, device=dev)
    uu = (U.T @ U)                                                                      # u_i . u_j
    idx = {e["sid"]: k for k, e in enumerate(ents)}
    xc = torch.cat([(H.index_select(0, c).float() @ V).double() for c in ctrl_rows.split(chunk)]) if ctrl_rows.numel() else None
    fire = {}                                                       # fire[sid] = mean_x (v_k . x)^2 for every key k, [m]
    per = []
    for sid in sids:
        xv = (X[sid] @ V).double()                                  # [rows_i, m]
        xvt = (X[sid] @ Vt).double()
        n = xv.shape[0]
        fire[sid] = (xv.square().sum(0) / n)
        if sid not in idx:
            continue
        i = idx[sid]
        S_vt = (xvt * xv[:, i:i + 1]).sum(0) / n                    # mean_x (vt_j . x)(v_i . x), [m]
        S_ii = float(xv[:, i].square().sum() / n)
        coef = s[i] * s * uu[i]                                     # s_i s_j (u_i . u_j)
        num_all = coef * S_vt
        den = float(s[i] ** 2 * uu[i, i] * S_ii)
        num = float(num_all.sum())
        num_self = float(num_all[i])
        per.append({"sid": sid, "num": num, "num_self": num_self, "den": den,
                    "rho": rnd(num / den) if den > 0 else None, "rho_self": rnd(num_self / den) if den > 0 else None})
    cross, cctrl = [], []
    for sid in sids:
        if sid not in idx:
            continue
        i = idx[sid]
        own = float(fire[sid][i])
        if own <= 0:
            continue
        cross += [float(fire[o][i]) / own for o in sids if o != sid]
        if xc is not None:
            cctrl.append(float(xc[:, i].square().mean()) / own)
    rec.update(key_cross=rnd(mean(cross)), key_cross_ctrl=rnd(mean(cctrl)), n_key_cross=len(cross), rho_by_rule=per)
    del X, V, Vt, U, xc
    return rec


@torch.no_grad()
def reproduce_vt(H, groups, ents_rc, pos0, chunk, vt_saved):
    """merge_layer (regmean_check, unchanged) with the FMERGE primary on our groups vs the saved vt"""
    prim = RC.parse_variants(PRIMARY)[0]
    _, vt, stats, vrec = RC.merge_layer(H, groups, ents_rc, [prim], pos0, chunk, gram="mixed")
    x = vt[prim["name"]]
    cos, rel = [], []
    for j, e in enumerate(ents_rc):
        y = vt_saved[e["rule"]].to(x.device, torch.float32)
        cos.append(float(torch.nn.functional.cosine_similarity(x[:, j], y, dim=0)))
        rel.append(float((x[:, j] - y).norm() / y.norm().clamp_min(1e-30)))
    del vt, x
    return {"cos": [rnd(c, 6) for c in cos], "cos_min": rnd(min(cos)), "cos_median": rnd(float(np.median(cos))),
            "rel_diff_max": rnd(max(rel)), "jitter": vrec[prim["name"]]["jitter"],
            "pos0_trace_share": stats["pos0_trace_share"]}


# ---------------------------------------------------------------- main job

def read_fmerge(run):
    """saved merge (entry j -> {layer: (u, v)}, scale), RegMean test retention per session, FMERGE answers by question"""
    run = Path(run)
    with np.load(run / "regmean_seed0_N12.npz") as z:
        files = list(z.files)
        merged = collections.defaultdict(dict)
        scales = {}
        for k in files:
            p = k.split("_")
            j = int(p[0][1:])
            if p[1] == "scale":
                scales[j] = float(z[k])
            elif p[1] in ("u", "v"):
                merged[j].setdefault(int(p[2][1:]), {})[p[1]] = torch.from_numpy(np.asarray(z[k], np.float32))
    prim = RC.parse_variants(PRIMARY)[0]["name"]
    ret = {}
    with open(run / "test_rows.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if r.get("variant") == prim and "error" not in r:
                ret[r["session_id"]] = r.get("retention_test")
    answers = {"rule": {}, "control": {}}
    with open(run / "answers.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if r.get("kind") == "rule":
                answers["rule"][r["session_id"]] = {a["q"]: a["answer"] for a in r["answers"]}
            elif r.get("kind") == "control":
                answers["control"].update({a["q"]: a["answer"] for a in r["answers"]})
    return merged, scales, ret, answers, prim


def answers_match(ans_path, ref):
    out = {"rule": [0, 0], "control": [0, 0]}
    with open(ans_path) as f:
        for line in f:
            r = json.loads(line)
            if r.get("kind") == "rule":
                refd = ref["rule"].get(r["session_id"], {})
                for a in r["answers"]:
                    if a["q"] in refd:
                        out["rule"][1] += 1
                        out["rule"][0] += int(refd[a["q"]] == a["answer"])
            elif r.get("kind") == "control":
                for a in r["answers"]:
                    if a["q"] in ref["control"]:
                        out["control"][1] += 1
                        out["control"][0] += int(ref["control"][a["q"]] == a["answer"])
    return {k: {"same": v[0], "compared": v[1], "share": rnd(v[0] / v[1], 4) if v[1] else None} for k, v in out.items()}


def set_rho(layers_rec, sid, layer_set):
    num = den = 0.0
    plain = []
    for l, rec in layers_rec.items():
        if int(l) not in layer_set:
            continue
        for p in rec.get("rho_by_rule", []):
            if p["sid"] == sid and p["den"] > 0:
                num += p["num"]
                den += p["den"]
                plain.append(p["num"] / p["den"])
    return {"rho": rnd(num / den) if den > 0 else None, "rho_plain_mean": rnd(mean(plain)), "n_layers": len(plain)}


def main_job(a, smoke):
    out = S.project_path(a.run_dir)
    out.mkdir(parents=True, exist_ok=True)
    pool = C.read_json(S.project_path(a.pool))
    if not isinstance(pool, dict) or not pool.get("sessions"):
        sys.exit(f"refused: --pool {a.pool} unreadable or empty")
    material = pool.get("material")
    bundle = pool.get("bundle")
    entries = [x["entry"] for x in pool["sessions"]]
    sha_of = {x["entry"]: x.get("edits_npz_sha256") for x in pool["sessions"]}
    sel, skipped = S.load_sessions(entries, [])
    if skipped:
        sys.exit(f"refused: {len(skipped)} pool sessions do not load: {[(s['entry'], s['reason']) for s in skipped]}")
    bad_sha = [s["entry"] for s in sel if C.sha256_file(Path(s["path"]) / "edits.npz") != sha_of.get(s["entry"])]
    if bad_sha:
        sys.exit(f"refused: edits.npz sha256 differs from the pool file for {bad_sha}")
    order = RC.draw_bundles(sel, len(sel), [0])[0]                  # the FMERGE bundle order = the npz entry index
    merged, scales, retention, ref_answers, prim_name = read_fmerge(a.fmerge_run)
    if len(merged) != len(order):
        sys.exit(f"refused: the saved merge has {len(merged)} entries, the bundle {len(order)}")
    checks = []
    vt_by = {}                                                       # sid -> {layer: vt}
    for j, s in enumerate(order):
        if len(s["stack"]) != 1:
            sys.exit(f"refused: {s['session_id']} has {len(s['stack'])} stack entries (one rank-1 entry expected)")
        edits, scale = s["stack"][0]
        ls = sorted(e["layer"] for e in edits)
        ok_l = sorted(merged[j]) == ls
        ok_s = abs(scales[j] - scale) <= 1e-6 * max(1.0, abs(scale))
        ok_u = all(torch.allclose(merged[j][e["layer"]]["u"], e["u"].float(), rtol=0, atol=0) for e in edits) if ok_l else False
        checks.append({"j": j, "session_id": s["session_id"], "layers_equal": ok_l, "scale_equal": ok_s, "u_equal": ok_u})
        if not (ok_l and ok_s and ok_u):
            sys.exit(f"refused: saved merge entry {j} does not match {s['session_id']} (layers {ok_l}, scale {ok_s}, u {ok_u})")
        vt_by[s["session_id"]] = {l: merged[j][l]["v"] for l in ls}
    inc = order[:a.smoke_cases] if smoke else order
    union = sorted(inc, key=lambda s: (str(s["task"]), int(s["episode"]), s["session_id"]))
    edited = sorted({e["layer"] for s in order for edits, _ in s["stack"] for e in edits})
    layers = [int(x) for x in a.smoke_layers.split(",")] if smoke else list(range(34))
    log(f"bundle {bundle} material {material}: {len(order)} rules, used {len(inc)} (smoke {smoke}); edited layers "
        f"{edited[0]}-{edited[-1]} ({len(edited)}); layers captured {layers}")

    t_start = time.time()
    prog = C.Progress(path=Path(os.environ["RUN_PROGRESS"]) if os.environ.get("RUN_PROGRESS") else out / "progress.json")
    C.apply_gpu_cap(log)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    prog.update(stage="load", n=len(union) + 1 + len(layers), k=0, errors=0, last_progress_at=C.now_kst())
    tcfg = C.load_yaml(C.V / "configs" / "tool.yaml")
    budget, oc = dict(tcfg["budget"]), tcfg["opt"]
    control_tokens = a.control_tokens or int(oc["neg_answer_tokens"])
    models = S.EvalModels(prog, W)
    ev = models.ev
    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    timing = {"load": round(time.time() - t_start, 1)}
    memory = {"after_load": RC.mem_now()}
    k_done, warnings = 0, []
    layers_rec, repro = {}, {}
    res = {}

    def tick(stage):
        nonlocal k_done
        k_done += 1
        prog.update(stage=stage, k=k_done, errors=0, last_progress_at=C.now_kst(),
                    gpu_hours_target=round((time.time() - t_start) / 3600, 6))

    def write_out(final):
        total = time.time() - t_start
        obj = {"tool": TOOL, "version": VERSION, "prereg": "1.1/prereg/fmerge_diag.json", "smoke": smoke,
               "bundle": bundle, "material": material, "pool": a.pool, "fmerge_run": a.fmerge_run, "device": device,
               "args": vars(a), "order": [s["session_id"] for s in order], "used": [s["session_id"] for s in inc],
               "edited_layers": edited, "layers_captured": layers, "merge_checks": checks,
               "retention_test": {s["session_id"]: retention.get(s["session_id"]) for s in order},
               "layers": layers_rec, "reproduction": repro, **res, "warnings": warnings,
               "max_memory_allocated_gib": RC.mem_now(), "memory_by_phase_gib": memory,
               "timing_s": dict(timing, total=round(total, 1)), "gpu_hours": round(total / 3600, 4),
               "status": "ok" if final else "partial"}
        C.write_json(out / "fmdiag.json", obj)
        if final:
            C.write_json(out / "result.json", obj)

    # ---- sessions (as main_scale builds them; no solo dev evaluation)
    t0 = time.time()
    for s in union:
        ref = {"source": A.source_of(s["task"]), "family": s["task"], "split": s["split"], "episode_seed": int(s["episode"])}
        task = T.make_task(ref, tcfg["items"])
        if task.task_id != s["episode_id"]:
            raise RuntimeError(f"rebuilt task_id {task.task_id} != recorded episode_id {s['episode_id']}")
        s["sess"] = W.Session(models, tcfg, task, int(s["seed"]), budget, log=lambda m, tag=s["session_id"]: log(f"[{tag}] {m}"))
        tick(f"session {s['session_id']}")
    timing["sessions"] = round(time.time() - t0, 1)
    if a.gpu_cap_gib and torch.cuda.is_available():
        frac = min(0.5, a.gpu_cap_gib * 2**30 / torch.cuda.get_device_properties(0).total_memory)
        torch.cuda.set_per_process_memory_fraction(frac, 0)
        log(f"[gpu cap] --gpu-cap-gib {a.gpu_cap_gib}: per-process fraction {frac:.3f}")
    memory["after_sessions"] = RC.mem_now()
    write_out(False)

    # ---- inputs (regmean_bundles' selection, answers and groups)
    t0 = time.time()
    ans_path = out / "answers.jsonl"
    ans_path.unlink(missing_ok=True)
    key, pool_q, pool_rec = RC.select_data(union, a, oc)
    seqs, seq_rec, n_rows = RC.build_sequences(ev, union, pool_q, key, a, control_tokens, tcfg["eval"]["dev_batch"], ans_path)
    timing["answers"] = round(time.time() - t0, 1)
    res["answers_vs_fmerge"] = answers_match(ans_path, ref_answers)
    res["sequences"] = {"by_group": seq_rec, "rows_total": n_rows, "pool_controls": pool_rec}
    log(f"answers in {timing['answers']} s; rows {n_rows}; vs FMERGE {res['answers_vs_fmerge']}")
    tick("answers")
    d_mlp = int(ev.down[0].weight.shape[1])
    if n_rows * d_mlp * 2 / 2**30 > a.max_cache_gib:
        raise RuntimeError(f"one layer's cached inputs need {n_rows * d_mlp * 2 / 2**30:.2f} GiB > --max-cache-gib")
    dev = ev.nt.device
    pad = ev.nt.tokenizer.pad_token_id
    pad = int(pad if pad is not None else ev.nt.tokenizer.eos_token_id)
    batches = RC.act_batches(seqs, a.act_batch_tokens)
    pos0 = torch.zeros(n_rows, dtype=torch.bool, device=dev)
    pos0[torch.tensor([x["off"] for x in seqs], dtype=torch.long, device=dev)] = True

    def rows_of(xs):
        return torch.cat([torch.arange(x["off"], x["off"] + x["n"]) for x in xs]).to(dev) if xs else \
            torch.zeros(0, dtype=torch.long, device=dev)

    ids = {s["session_id"] for s in union}
    rule_rows, groups = {}, []
    for s in union:
        r = rows_of([x for x in seqs if x["group"] == s["session_id"]])
        rule_rows[s["session_id"]] = r
        groups.append({"name": s["session_id"], "rule": s["session_id"], "rows": r,
                       "w": (1.0 / max(1, r.numel())) if a.gram_weight == "mean" else 1.0})
    cr = rows_of([x for x in seqs if x["group"] == "controls" and x["owners"] & (ids | {"pool"})])
    groups.append({"name": "controls", "rule": None, "rows": cr,
                   "w": a.ctrl_weight * ((1.0 / max(1, cr.numel())) if a.gram_weight == "mean" else 1.0)})
    res["groups"] = {g["name"]: {"rows": int(g["rows"].numel()), "w": g["w"]} for g in groups}

    # ---- per layer
    t0 = time.time()
    H = torch.empty(n_rows, d_mlp, dtype=torch.bfloat16, device=dev)
    try:
        ev.set_stack([])
        for l in layers:
            tl = time.time()
            ntok = RC.capture(ev, l, seqs, batches, H, pad)
            models._count(int(round(ntok * (l + 1) / len(ev.down))), 0)
            ents = [{"sid": s["session_id"], "u": e["u"], "v": e["v"], "s": float(scale)}
                    for s in union for edits, scale in s["stack"] for e in edits if e["layer"] == l]
            vt_l = {e["sid"]: vt_by[e["sid"]][l] for e in ents}
            if ents:
                ents_rc = [{"rule": e["sid"], "i": 0, "u": e["u"], "v": e["v"], "s": e["s"]} for e in ents]
                repro[str(l)] = reproduce_vt(H, groups, ents_rc, pos0, a.chunk, vt_l)
                torch.cuda.empty_cache()
            layers_rec[str(l)] = layer_metrics(H, rule_rows, pos0, cr, ents, vt_l, a.chunk)
            torch.cuda.empty_cache()
            lr = layers_rec[str(l)]
            log(f"layer {l}: {time.time() - tl:.1f} s; overlap {lr['overlap']} (no pos0 {lr['overlap_no_pos0']}); key cross "
                f"{lr.get('key_cross')}; rho {[p['rho'] for p in lr.get('rho_by_rule', [])]}; repro "
                f"{(repro.get(str(l)) or {}).get('cos_median')}; max_memory_allocated {RC.mem_now()} GiB")
            tick(f"layer {l}")
            write_out(False)
    finally:
        del H
        torch.cuda.empty_cache()
    timing["layers"] = round(time.time() - t0, 1)
    memory["after_layers"] = RC.mem_now()

    # ---- per case and per layer set (descriptive; the verdicts are --read-runs over the 6 jobs)
    own_sets = {"edited": set(edited), **{k: set(v) for k, v in SETS.items()}}
    cases = []
    for s in inc:
        sid = s["session_id"]
        cases.append({"session_id": sid, "task": s["task"], "episode": s["episode"], "episode_id": s["episode_id"],
                      "retention_test": retention.get(sid),
                      "rho": {k: set_rho(layers_rec, sid, v) for k, v in own_sets.items()},
                      "rho_self": {k: (lambda num, den: rnd(num / den) if den > 0 else None)(
                          sum(p["num_self"] for l, r in layers_rec.items() if int(l) in v for p in r.get("rho_by_rule", []) if p["sid"] == sid),
                          sum(p["den"] for l, r in layers_rec.items() if int(l) in v for p in r.get("rho_by_rule", []) if p["sid"] == sid))
                          for k, v in own_sets.items()}})
    res["cases"] = cases
    res["by_set"] = {k: {"overlap": rnd(mean([layers_rec[str(l)]["overlap"] for l in v if str(l) in layers_rec])),
                         "overlap_no_pos0": rnd(mean([layers_rec[str(l)]["overlap_no_pos0"] for l in v if str(l) in layers_rec])),
                         "key_cross": rnd(mean([layers_rec[str(l)].get("key_cross") for l in v if str(l) in layers_rec])),
                         "rho": desc([c["rho"][k]["rho"] for c in cases])}
                     for k, v in own_sets.items()}
    cos_all = [c for r in repro.values() for c in r["cos"]]
    res["reproduction_summary"] = {"n": len(cos_all), "cos_min": rnd(min(cos_all)) if cos_all else None,
                                   "cos_median": rnd(float(np.median(cos_all))) if cos_all else None,
                                   "inputs_reproduced": (float(np.median(cos_all)) >= 0.99) if cos_all and not smoke else None}
    if smoke:
        warnings.append("smoke: subset of rules and layers; the Gram holds only these rules, so the vt reproduction cannot match")
    write_out(True)
    log(f"done in {time.time() - t_start:.0f} s; by_set {json.dumps(res['by_set'])[:800]}")
    return 0


# ---------------------------------------------------------------- registered verdicts over the 6 jobs (no GPU)

def sign_p(diffs):
    """one-sided sign test P(#negative >= observed | p = 1/2), zeros dropped"""
    nz = [d for d in diffs if d is not None and d != 0]
    k, n = sum(1 for d in nz if d < 0), len(nz)
    return (sum(math.comb(n, j) for j in range(k, n + 1)) / 2**n if n else None), k, n


def avg_ranks(x):
    """ranks with ties given their average rank (retention has many ties at 0 and 1)"""
    x = np.asarray(x, float)
    r = np.empty(len(x))
    r[np.argsort(x, kind="mergesort")] = np.arange(len(x), dtype=float)
    for v in np.unique(x):
        m = x == v
        r[m] = r[m].mean()
    return r


def spearman(x, y):
    rx, ry = avg_ranks(x), avg_ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def read_runs(ids):
    R = {}
    for rid in ids:
        r = C.read_json(C.V / "runs" / rid / "result.json")
        if not r or r.get("smoke") or r.get("status") != "ok":
            sys.exit(f"refused: {rid} has no final non-smoke result.json")
        R[(r["bundle"], r["material"])] = r
    need = [(b, m) for b in ("b1", "b2", "b3") for m in ("l412", "l34")]
    if sorted(R) != sorted(need):
        sys.exit(f"refused: need the 6 jobs {need}, got {sorted(R)}")
    out = {"H1": {}, "H2": {}, "H3": {}, "reproduction": {}}
    h1 = []
    for b, m in need:
        bs = R[(b, m)]["by_set"]
        d = bs["E412"]["overlap"] - bs["L1333"]["overlap"]
        d0 = bs["E412"]["overlap_no_pos0"] - bs["L1333"]["overlap_no_pos0"]
        out["H1"][f"{b}_{m}"] = {"E412": bs["E412"]["overlap"], "L1333": bs["L1333"]["overlap"], "diff": rnd(d),
                                 "diff_no_pos0": rnd(d0)}
        h1.append(d > 0)
        out["reproduction"][f"{b}_{m}"] = R[(b, m)]["reproduction_summary"]
    out["H1"]["pass"] = all(h1)
    cond1, diffs, within = [], [], []
    for b in ("b1", "b2", "b3"):
        c412 = {c["session_id"].split("__", 1)[1].rsplit("__", 1)[0]: c for c in R[(b, "l412")]["cases"]}
        c34 = {c["session_id"].split("__", 1)[1].rsplit("__", 1)[0]: c for c in R[(b, "l34")]["cases"]}
        a1 = mean([c["rho"]["E412"]["rho"] for c in c412.values()])
        a2 = mean([c["rho"]["L1333"]["rho"] for c in c34.values()])
        cond1.append(a1 is not None and a2 is not None and a1 < a2)
        out["H2"][b] = {"rho_l412_E412_mean": rnd(a1), "rho_l34_L1333_mean": rnd(a2),
                        "rho_l34_E412_mean": rnd(mean([c["rho"]["E412"]["rho"] for c in c34.values()]))}
        for k in sorted(set(c412) & set(c34)):
            x, y = c412[k]["rho"]["E412"]["rho"], c34[k]["rho"]["L1333"]["rho"]
            diffs.append(None if x is None or y is None else x - y)
            z = c34[k]["rho"]["E412"]["rho"]
            within.append(None if z is None or y is None else z - y)
    p, k, n = sign_p(diffs)
    out["H2"].update(paired={"n_cases": len(diffs), "negative": k, "nonzero": n, "p_one_sided": rnd(p),
                             "mean_diff": rnd(mean(diffs))},
                     within_l34_E412_minus_L1333=desc(within), bundles_lower=cond1)
    out["H2"]["pass"] = all(cond1) and p is not None and p < 0.05
    rng = np.random.default_rng(SEED)
    per_m, data = {}, {}
    for m in ("l412", "l34"):
        xs, ys = [], []
        for b in ("b1", "b2", "b3"):
            for c in R[(b, m)]["cases"]:
                x, y = c["rho"]["edited"]["rho"], c.get("retention_test")
                if x is not None and y is not None:
                    xs.append(x)
                    ys.append(y)
        data[m] = (np.asarray(xs), np.asarray(ys))
        per_m[m] = {"n": len(xs), "spearman": rnd(spearman(xs, ys)) if len(xs) > 2 else None}
    obs = mean([per_m[m]["spearman"] for m in data])
    ge = 0
    for _ in range(NPERM):
        vals = [spearman(data[m][0], rng.permutation(data[m][1])) if len(data[m][0]) > 2 else None for m in data]
        v = mean(vals)
        ge += int(v is not None and obs is not None and v >= obs)
    p3 = (ge + 1) / (NPERM + 1)
    allx = np.concatenate([data[m][0] for m in data])
    ally = np.concatenate([data[m][1] for m in data])
    out["H3"] = {"per_material": per_m, "mean_within": rnd(obs), "p_stratified": rnd(p3),
                 "pooled_spearman_not_verdict": rnd(spearman(allx, ally)) if len(allx) > 2 else None,
                 "pass": obs is not None and obs > 0 and p3 < 0.05}
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir")
    ap.add_argument("--config")                                       # run.py JOB CONTRACT; not used
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true", help="recompute everything in the run folder")
    ap.add_argument("--pool", help="1.1/prereg/factmerge_<bundle>_<material>.json (absolute or project-relative)")
    ap.add_argument("--fmerge-run", help="the FMERGE run folder of this bundle and material (regmean_seed0_N12.npz, "
                                         "test_rows.jsonl, answers.jsonl)")
    ap.add_argument("--smoke-cases", type=int, default=2)
    ap.add_argument("--smoke-layers", default="4,12,20")
    # regmean_check's data and Gram arguments at the FMERGE values (regmean_check defaults; FMERGE did not change them)
    ap.add_argument("--answers", default="expert", choices=("expert",))
    ap.add_argument("--gram-weight", default="mean", choices=("mean",))
    ap.add_argument("--ctrl-weight", type=float, default=1.0)
    ap.add_argument("--per-rule", type=int, default=24)
    ap.add_argument("--answer-tokens", type=int, default=48)
    ap.add_argument("--control-tokens", type=int, default=None)
    ap.add_argument("--ctrl-per-rule", type=int, default=32)
    ap.add_argument("--pool-controls", type=int, default=64)
    ap.add_argument("--act-batch-tokens", type=int, default=16384)
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--max-cache-gib", type=float, default=6.0)
    ap.add_argument("--gpu-cap-gib", type=float, default=30.0)
    ap.add_argument("--read-runs", default="", help="the 6 FMDIAG run ids: print the registered verdicts (no GPU)")
    a = ap.parse_args()
    if a.read_runs:
        return read_runs([x for x in a.read_runs.split(",") if x.strip()])
    if not a.run_dir or not a.pool or not a.fmerge_run:
        sys.exit("refused: --run-dir, --pool and --fmerge-run are required")
    smoke = a.smoke or os.environ.get("RUN_SMOKE") == "1"
    try:
        return main_job(a, smoke)
    except SystemExit:
        raise
    except Exception as ex:                                            # noqa: BLE001
        log(f"FAILED: {type(ex).__name__}: {ex}\n{traceback.format_exc()[-3000:]}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
