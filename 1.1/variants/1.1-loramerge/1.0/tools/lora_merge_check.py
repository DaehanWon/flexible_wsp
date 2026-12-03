#!/usr/bin/env python3
"""1.1 LoRA merge baseline (ledger kind check; no training in this job): merge the per-rule LoRA adapters of the 16 rules
of 1.1_REGMEAN_test16 WITHOUT training by Task arithmetic and TIES, and grade every merge exactly as regmean_check
--grade-test graded the rank-1 merges (same sessions rebuilt, same dev / test items, same grader, same retention).

Why (records/results/2026-12-01_2222_1.1_방법론_사전_계획.md, 12-03 12:36 / 12:38 "LoRA 합치기 기준선"). A LoRA trained on
the same teacher data (lora_ours_ref: v9's teach / use / controls and loss, rank 8 on q/k/v/o/gate/up/down of all 34 layers,
14.9M values) matches our rank-1 edit (one u v^T per down_proj, 435k values) on one rule. The question is whether SEPARATELY
trained per-rule LoRAs survive a training-free merge as well as our rank-1 edits merged by RegMean (1.1_REGMEAN_test16:
test retention 0.783, fact 0.617, withholding 1.013, general controls 0.986).

Adapters (--lora-runs): every session folder 1.0/runs/<run>/sessions/<id>/ of the listed runs whose result.json has arm
lora_ours_ref, status ok, the run's commit in --expect-commits, detail.lora.hp lr == --lora-lr and accum == --lora-accum,
and (task, episode, seed) one of the rules of --ours-run (its regmean_test.json "sessions"; episode_id must match). Two
sessions of one rule -> refused. edits.npz holds A_{module}_L{l} [r, in], B_{module}_L{l} [out, r] (float16, as
baseline_lora.LoraSession.edits_tensors writes them) and lora_scale s (alpha / r = 2): Delta W = s B A.

Evaluation target and sessions. stack_check.EvalModels (the bfloat16 evaluation target only). Per rule the episode is rebuilt
from the session's pair spec (tasks.make_task, as regmean_check) and a MergeSession (baseline_lora.LoraSession: the top stack
entry's adapter is put on the evaluation target by forward hooks, delta and sum in float32, one bfloat16 rounding of the
module output, exactly as the LoRA arm graded it) gives the original dev answers. Its _ev_weights also takes a dense entry
(TIES): W = bf16(W0 + lambda D) written in place for all seven modules (float32 sum, one rounding: regmean_check.allow_dense's
arithmetic, there on down_proj only), W0 restored from bfloat16 clones taken before the first write.

Variants (dev items first; settings chosen on DEV only, before any test item is generated):
  lora_solo          the rule's own adapter (hooks). Dev and test are regraded here and are the retention denominators
                     (the record used float32 A, B; edits.npz holds float16, so small differences are flagged, not fatal).
  lora_solo_dense    (dev only, a check of the dense path) the rule's own s B A written in place as TIES would be.
  lora_ta<lam>       Task arithmetic (Ilharco et al., ICLR 2023): theta0 + lam sum_i s B_i A_i, installed as ONE adapter
                     A = cat_i A_i [16 r, in], B = cat_i B_i [out, 16 r], scale s lam (the same hooks as the solo adapter;
                     every adapter must have the same s). lam = 1 is lora_stacked. --ta-lambdas (= 1.1_REGMEAN_test16's).
  lora_ties_k<k>_l<lam>  TIES-Merging per module tensor (regmean_check.ties_layer called as it is: tau_i = s B_i A_i formed
                     as sum_j s outer(B_i[:, j], A_i[j, :]); trim to the top-k share, sign election (zeros -> majority),
                     disjoint mean), installed in place as W0 + lam D. --ties-densities x --ties-lambdas (= test16's grid,
                     must hold the paper default k 0.2, lambda 1).
  selection          regmean_check.pick_setting (highest dev retention mean; ties -> higher general controls kept -> TA:
                     smaller lambda, TIES: nearest k 0.2, lambda 1), as test16 chose its TA / TIES.
Test rows: lora_solo, lora_stacked, TA chosen, TIES chosen, TIES paper default (when not the chosen one). retention_test =
merged test reward / the same rule's lora_solo test reward measured here (None when that is 0). Kinds as regmean_check.

Reading (computed, "reading"): per variant the test retention mean, by kind (fact / withholding / structured / format) and the
general controls kept mean; "best LoRA merge" = of the dev-chosen TA and TIES the one with the higher DEV retention mean
(ties -> higher dev general kept -> TA). Against the rank-1 RegMean rows of --ours-run (--ours-variant, same rules, same test
items, per-rule retention_test): one-sided sign test of (ours - LoRA) per rule, zero differences and rules without a solo test
reward on either side dropped; p < 0.05 counts as "rank-1 + RegMean keeps more than this LoRA merge in this bundle". The
pre-registered claim (12-03 12:38) needs that in 2 of 3 bundles per K (K = 4, 8, 16); this job is ONE bundle at K = 16, so it
reports the bundle's p only. Ours' dev-chosen TA / TIES rows of the same rank-1 edits are printed beside for reference.

Not done here (limits written into the record): RegMean on LoRA (needs every module's input Gram), joint retraining on the
16 rules' data, K = 4 / 8 bundles and 3 bundle seeds, MMLU / WikiText general ability.

Memory: evaluation target ~9.7 GiB + W0 clones of the 238 LoRA modules (bfloat16, 6.4 GiB, taken at the first dense write)
+ one TIES merge in float32 on the GPU (12.8 GiB) + TIES build temporaries (16 dense float32 tau of the largest module,
~2.5 GiB) + adapters on the GPU (solo 16 x 60 MB + the concatenated one ~1 GiB) + generation. Expected peak ~33-35 GiB.
Built merges of every density are kept in CPU memory (12.8 GB each) for the test phase.

Outputs (run folder): lora_merge.json (partial while running), result.json (the same, at the end), dev_rows.jsonl,
test_rows.jsonl, test_answers.jsonl.

Run: run.py --run-id 1.1_LMERGE_main --job 1.0/tools/lora_merge_check.py --experiment 1.1_REGMEAN --kind check --
     --lora-runs 1.1_LORA_lr2e4,1.1_RANGE_lora_sfw1,... [--ours-run 1.1_REGMEAN_test16]
--smoke: at most 2 rules (stack_check.smoke_pick), TA {0.5, 1}, TIES k 0.2 x lambda 1; --min-rules not applied.
--methods ta / ties runs one family only (the other's rows are absent; the best-merge reading then uses what is present).
"""
import argparse
import json
import math
import os
import re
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
import regmean_check as R                                                      # noqa: E402
import baseline_lora as BL                                                     # noqa: E402

TOOL, VERSION = "lora_merge_check", "lmerge-1"
ARM = "lora_ours_ref"
OURS_RUN_DEFAULT = "1.1_REGMEAN_test16"
OURS_VARIANT_DEFAULT = "regmean_ridge0.01"
MEMORY_TARGET_GIB = 40.0
LORA_KEY = re.compile(r"^([AB])_(" + "|".join(BL.TARGETS) + r")_L(\d+)$")
READ_P = 0.05
SMOKE_RULES = 2


def log(msg):
    print(f"[lmerge {C.now_kst()}] {msg}", flush=True)


def rule_key(task, episode, seed):
    return f"{task}:{int(episode)}:{int(seed)}"


# ---------------------------------------------------------------- adapters

def load_adapter(npz):
    """edits.npz of a LoRA session -> ({(module, layer): (A float32 [r, in], B float32 [out, r])}, scale, chosen step)"""
    with np.load(npz) as z:
        keys = list(z.files)
        if any(k.startswith("s1_") for k in keys):
            raise ValueError("more than one adapter in the session's stack")
        parts = {}
        for k in keys:
            m = LORA_KEY.match(k)
            if m:
                parts.setdefault((m.group(2), int(m.group(3))), {})[m.group(1)] = \
                    torch.from_numpy(np.asarray(z[k], np.float32).copy())
        scale = float(np.asarray(z["lora_scale"]).reshape(()))
        step = int(np.asarray(z["chosen_step"]).reshape(()))
    out = {}
    for key, d in parts.items():
        if set(d) != {"A", "B"} or d["A"].shape[0] != d["B"].shape[1]:
            raise ValueError(f"{key}: A / B missing or ranks differ")
        out[key] = (d["A"], d["B"])
    n_layers = 1 + max(l for _, l in out) if out else 0
    want = {(n, l) for n in BL.TARGETS for l in range(n_layers)}
    if not out or set(out) != want:
        raise ValueError(f"adapter covers {len(out)} modules, expected {len(want)} (7 x {n_layers})")
    return out, scale, step


def load_ours(run, variant):
    """the rank-1 run's rules and its per-rule test rows: ({rule: session record}, {variant: {rule: row}}, json)"""
    p = C.V / "runs" / run / "regmean_test.json"
    t = C.read_json(p)
    if not isinstance(t, dict) or t.get("partial"):
        sys.exit(f"refused: {p} missing, unreadable or partial")
    rules = {rule_key(s["task"], s["episode"], s["seed"]): s for s in t.get("sessions") or []}
    by_sid = {s["session_id"]: k for k, s in rules.items()}
    rows = {}
    for x in t.get("test_rows") or []:
        if "error" not in x and x.get("session_id") in by_sid:
            rows.setdefault(x["variant"], {})[by_sid[x["session_id"]]] = x
    if variant not in rows:
        sys.exit(f"refused: {p} has no test rows of {variant!r} (has {sorted(rows)})")
    return rules, rows, t


def load_lora_sessions(runs, ours_rules, lr, accum, expect):
    found, skipped = {}, []
    for run in runs:
        d = C.V / "runs" / run / "sessions"
        if not d.is_dir():
            skipped.append({"entry": run, "reason": "no sessions folder"})
            continue
        man = C.read_json(C.V / "runs" / run / "manifest.json", {}) or {}
        st = C.read_json(C.V / "runs" / run / "status.json", {}) or {}
        commit = str(man.get("git_commit") or "")
        for p in sorted(d.iterdir()):
            r = C.read_json(p / "result.json")
            if not isinstance(r, dict) or r.get("arm") != ARM:
                continue
            base = {"entry": f"{run}/{p.name}", "path": str(p), "session_id": p.name, "run_id": run, "git_commit": commit,
                    "source_gpu_type": st.get("gpu_type")}
            try:
                key = rule_key(r["task"], r["episode"], r["seed"])
            except Exception as ex:                                    # noqa: BLE001
                skipped.append(dict(base, reason=f"result.json lacks the pair spec: {type(ex).__name__}: {ex}"))
                continue
            if key not in ours_rules:
                continue                                               # a session of another pair in the same run
            hp = ((r.get("detail") or {}).get("lora") or {}).get("hp") or {}
            bad = []
            if r.get("status") != "ok":
                bad.append(f"status {r.get('status')!r}")
            if expect and not any(commit.startswith(c) for c in expect):
                bad.append(f"run commit {commit[:12]} not in --expect-commits {expect}")
            if hp.get("lr") is None or abs(float(hp["lr"]) - lr) > 1e-12:
                bad.append(f"lr {hp.get('lr')} != {lr}")
            if int(hp.get("accum") or 1) != accum:
                bad.append(f"accum {hp.get('accum')} != {accum}")
            if r.get("episode_id") != ours_rules[key].get("episode_id"):
                bad.append(f"episode_id {r.get('episode_id')} != the rank-1 run's {ours_rules[key].get('episode_id')}")
            for k in ("split", "dev_reward_final"):
                if r.get(k) is None:
                    bad.append(f"result.json lacks {k}")
            npz = p / "edits.npz"
            if not npz.exists():
                bad.append("no edits.npz")
            if bad:
                skipped.append(dict(base, rule=key, reason="; ".join(bad)))
                continue
            try:
                weights, scale, step = load_adapter(npz)
            except Exception as ex:                                    # noqa: BLE001
                skipped.append(dict(base, rule=key, reason=f"edits.npz: {type(ex).__name__}: {ex}"))
                continue
            ed = (r.get("edits") or [{}])[0]
            if ed.get("chosen_step") is not None and int(ed["chosen_step"]) != step:
                skipped.append(dict(base, rule=key, reason=f"chosen step {ed.get('chosen_step')} != npz {step}"))
                continue
            if key in found:
                sys.exit(f"refused: two {ARM} sessions of rule {key}: {found[key]['entry']} and {base['entry']}")
            cp = (r.get("detail") or {}).get("cost_parts") or {}
            found[key] = dict(base, rule=key, task=r["task"], task_source=r.get("task_source"), split=r["split"],
                              episode=r["episode"], seed=r["seed"], episode_id=r["episode_id"],
                              dev_reward_final=r["dev_reward_final"], test_reward=r.get("test_reward"),
                              test_target_success=r.get("test_target_success"), test_control_kept=r.get("test_control_kept"),
                              result=r, weights=weights, scale=scale, step=step, k=ed.get("chosen_checkpoint_index"),
                              lr=hp.get("lr"), accum=hp.get("accum"), edits_npz_sha256=C.sha256_file(npz),
                              cost={"gpu_hours_target": (r.get("cost") or {}).get("gpu_hours_target"),
                                    "gpu_hours_arm": cp.get("gpu_hours_arm"),
                                    "gpu_hours_training_total": cp.get("gpu_hours_training_total")})
    sel = sorted(found.values(), key=lambda s: (str(s["task"]), int(s["episode"]), s["session_id"]))
    return sel, skipped


# ---------------------------------------------------------------- dense merges in place, and the session

class Dense:
    """dense merges of every LoRA module written into the evaluation target's weights (see the module text)"""

    def __init__(self):
        self.mods, self.backup, self.on = None, None, None

    def bind(self, ev):
        self.mods = BL.lora_modules(ev.layers)

    def clear(self):
        if self.on is not None:
            with torch.no_grad():
                for name, l, mod in self.mods:
                    mod.weight.data.copy_(self.backup[(name, l)])
            self.on = None

    def install(self, dense, lam, tag):
        if self.backup is None:
            self.backup = {(name, l): mod.weight.detach().clone() for name, l, mod in self.mods}
        self.clear()
        self.on = tag                                  # set first: a failure midway is undone by the next clear()
        with torch.no_grad():
            for name, l, mod in self.mods:
                d = dense.get((name, l))
                if d is None:
                    continue
                Wt = mod.weight
                Wt.data.copy_((self.backup[(name, l)].float() + float(lam) * d.to(Wt.device, torch.float32)).to(Wt.dtype))
                del d

    def restored(self):
        if self.backup is None:
            return True
        return self.on is None and all(torch.equal(mod.weight.data, self.backup[(name, l)]) for name, l, mod in self.mods)


DENSE = Dense()


class MergeSession(BL.LoraSession):
    """LoraSession whose top stack entry is an adapter ("lora": hooks, as the LoRA arm graded) or a dense merge ("dense":
    written in place by DENSE); [] = the original weights"""

    def __init__(self, models, tool_cfg, task, seed, budget, log=print):
        DENSE.clear()
        super().__init__(models, tool_cfg, task, seed, budget, log=log)

    def _ev_weights(self, stack):
        ev = self.m.ev
        BL.remove_hooks(self.m, ("ev",))
        DENSE.clear()
        ev.set_stack([])
        if stack:
            top = stack[-1]
            if "dense" in top:
                DENSE.install(top["dense"], top["scale"], top["edit_id"])
                BL._invalidate_ev(ev)
            elif "lora" in top:
                BL.hook_ev(ev, top["lora"])
            else:
                raise RuntimeError("MergeSession: a stack entry without an adapter or a dense merge")


def solo_entry(s):
    return [{"edit_id": f"{s['session_id']}#lora", "k": s["k"], "lora": {"weights": s["weights"], "scale": s["scale"]}}]


def concat_adapter(inc, dev):
    """Task arithmetic as one adapter: A = cat_i A_i, B = cat_i B_i (GPU float32); every adapter's scale must be equal"""
    scales = sorted({s["scale"] for s in inc})
    if len(scales) != 1:
        raise RuntimeError(f"adapters have different LoRA scales {scales}")
    w = {}
    for key in inc[0]["weights"]:
        w[key] = (torch.cat([s["weights"][key][0] for s in inc], 0).to(dev, torch.float32),
                  torch.cat([s["weights"][key][1] for s in inc], 1).to(dev, torch.float32))
    return w, scales[0]


@torch.no_grad()
def ties_build(inc, k, dev):
    """{(module, layer): merged float32 on dev} and per-module stats, regmean_check.ties_layer per module tensor"""
    D, st = {}, {}
    for key in inc[0]["weights"]:
        parts = []
        for s in inc:
            Am, Bm = s["weights"][key]
            parts.append([(s["scale"], Bm[:, j], Am[j, :]) for j in range(Am.shape[0])])
        m, x = R.ties_layer(parts, k, dev)
        D[key] = m.to(dev)
        st[f"{key[0]}_L{key[1]}"] = x
        del m
    torch.cuda.empty_cache()
    return D, st


def solo_dense(s, dev):
    with torch.no_grad():
        return {key: (s["scale"] * (Bm.to(dev, torch.float32) @ Am.to(dev, torch.float32))) for key, (Am, Bm) in
                s["weights"].items()}


# ---------------------------------------------------------------- reading

def sign_test_keyed(a, b):
    """one-sided sign test of (a - b) over the rules both have (a, b: {rule: retention or None}); zeros dropped"""
    diffs = {k: a[k] - b[k] for k in a if k in b and a[k] is not None and b[k] is not None}
    wins = sum(1 for d in diffs.values() if d > 1e-12)
    losses = sum(1 for d in diffs.values() if d < -1e-12)
    n = wins + losses
    p = sum(math.comb(n, j) for j in range(wins, n + 1)) / 2 ** n if n else None
    return {"n_rules_compared": len(diffs), "wins": wins, "losses": losses, "ties": len(diffs) - n,
            "p_one_sided": R.rnd(p, 6), "mean_difference": R.rnd(S.mean(list(diffs.values()))),
            "differences": {k: R.rnd(v) for k, v in sorted(diffs.items())}}


def kind_table(rows):
    out = {}
    for kd in sorted({x["kind"] for x in rows}):
        g = [x["retention_test"] for x in rows if x["kind"] == kd and x["retention_test"] is not None]
        out[kd] = {"n": len(g), "retention_test_mean": R.rnd(S.mean(g))}
    return out


def summary_of(rows):
    ok = [x for x in rows if x.get("retention_test") is not None]
    return {"n_rules": len(rows), "n_with_solo": len(ok), "retention_test_mean": R.rnd(S.mean([x["retention_test"] for x in ok])),
            "by_kind": kind_table(rows), "general_kept_mean": R.rnd(S.mean([x.get("general_kept") for x in rows])),
            "test_mean": R.rnd(S.mean([x.get("test_reward") for x in rows]))}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--config")                                        # run.py JOB CONTRACT; not used
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--lora-runs", required=True, help="comma-separated run ids whose lora_ours_ref sessions are the adapters")
    ap.add_argument("--expect-commits", default="3c2af4b", help="commit prefixes of the LoRA runs (code/lora_3c2af4b)")
    ap.add_argument("--lora-lr", type=float, default=2e-4)
    ap.add_argument("--lora-accum", type=int, default=2)
    ap.add_argument("--ours-run", default=OURS_RUN_DEFAULT)
    ap.add_argument("--ours-variant", default=OURS_VARIANT_DEFAULT)
    ap.add_argument("--min-rules", type=int, default=16)
    ap.add_argument("--methods", default="ta,ties")
    ap.add_argument("--ta-lambdas", default=R.TA_LAMBDAS_DEFAULT)
    ap.add_argument("--ties-densities", default=R.TIES_DENSITIES_DEFAULT)
    ap.add_argument("--ties-lambdas", default=R.TIES_LAMBDAS_DEFAULT)
    ap.add_argument("--no-dense-solo", action="store_true", help="skip the dev check of the dense path on each solo adapter")
    args = ap.parse_args()
    smoke = args.smoke or os.environ.get("RUN_SMOKE") == "1"
    resume = args.resume or os.environ.get("RUN_RESUME") == "1"
    out = S.project_path(args.run_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "lora_merge.json").exists() and not resume:
        sys.exit(f"refused: {out}/lora_merge.json exists; use --resume or a new run folder")
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    if not methods or any(m not in ("ta", "ties") for m in methods):
        sys.exit(f"refused: --methods {args.methods!r} (ta, ties)")
    ta_l = R.float_list(args.ta_lambdas, "--ta-lambdas", 0.0, 1.0) if "ta" in methods else []
    ties_k = R.float_list(args.ties_densities, "--ties-densities", 0.0, 1.0) if "ties" in methods else []
    ties_l = R.float_list(args.ties_lambdas, "--ties-lambdas", 0.0, 4.0) if "ties" in methods else []
    if "ties" in methods and (R.TIES_PAPER[0] not in ties_k or R.TIES_PAPER[1] not in ties_l):
        sys.exit(f"refused: the TIES grid must hold the paper's default k {R.TIES_PAPER[0]}, lambda {R.TIES_PAPER[1]}")
    expect = [c.strip() for c in args.expect_commits.split(",") if c.strip()]
    ours_rules, ours_rows, ours_json = load_ours(args.ours_run, args.ours_variant)
    sel, skipped = load_lora_sessions([r.strip() for r in args.lora_runs.split(",") if r.strip()], ours_rules,
                                      args.lora_lr, args.lora_accum, expect)
    missing = sorted(set(ours_rules) - {s["rule"] for s in sel})
    if smoke:
        sel = S.smoke_pick(sel, SMOKE_RULES)
        ta_l = [x for x in (0.5, 1.0)] if "ta" in methods else []
        ties_k, ties_l = ([R.TIES_PAPER[0]], [R.TIES_PAPER[1]]) if "ties" in methods else ([], [])
    if not sel or (not smoke and len(sel) < args.min_rules):
        sys.exit(f"refused: {len(sel)} usable adapters (--min-rules {args.min_rules}); missing rules {missing}; skipped "
                 f"{json.dumps([(x['entry'], x['reason']) for x in skipped], ensure_ascii=False)[:2000]}")
    n = len(sel)
    log(f"{n} adapters ({'smoke' if smoke else 'main'}); missing rules {missing}; methods {methods}; TA {ta_l}; TIES k "
        f"{ties_k} x lambda {ties_l}; ours {args.ours_run}:{args.ours_variant}")

    t_start = time.time()
    prog = C.Progress(path=Path(os.environ["RUN_PROGRESS"]) if os.environ.get("RUN_PROGRESS") else out / "progress.json")
    C.apply_gpu_cap(log)
    ta_names = {lam: ("lora_stacked" if lam == 1.0 else f"lora_ta{lam:g}") for lam in ta_l}
    ties_names = {(k, lam): f"lora_ties_k{k:g}_l{lam:g}" for k in ties_k for lam in ties_l}
    dense_solo = not args.no_dense_solo
    planned = 2 * n + n * (1 + int(dense_solo) + len(ta_names) + len(ties_names)) + len(ties_k) + 5 * n
    prog.update(stage="load", n=planned, k=0, errors=0, last_progress_at=C.now_kst())
    tcfg = C.load_yaml(C.V / "configs" / "tool.yaml")
    budget = dict(tcfg["budget"])
    models = S.EvalModels(prog, W)
    ev = models.ev
    DENSE.bind(ev)
    dev = ev.nt.device
    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    for s in sel:                                                      # adapters on the GPU once (hook_ev's .to is then a no-op)
        s["weights"] = {k: (a.to(dev), b.to(dev)) for k, (a, b) in s["weights"].items()}
    memory = {"after_load": R.mem_now()}
    log(f"evaluation target on {device}; adapters on the GPU; max_memory_allocated {memory['after_load']} GiB")
    k_done, errors, warnings = 0, 0, []

    def tick(stage):
        nonlocal k_done
        k_done += 1
        prog.update(stage=stage, k=k_done, errors=errors, last_progress_at=C.now_kst(),
                    gpu_hours_target=round((time.time() - t_start) / 3600, 6))

    dev_path, test_path, ans_path = out / "dev_rows.jsonl", out / "test_rows.jsonl", out / "test_answers.jsonl"
    for p in (dev_path, test_path, ans_path):
        p.unlink(missing_ok=True)

    # ---- per rule: the session, the solo dev evaluation (reproduction of dev_reward_final)
    usable = []
    for s in sel:
        tag = s["session_id"]
        try:
            fam = s["task"]
            ref = {"source": A.source_of(fam), "family": fam, "split": s["split"], "episode_seed": int(s["episode"])}
            t0 = time.time()
            task = T.make_task(ref, tcfg["items"])
            if task.task_id != s["episode_id"]:
                raise RuntimeError(f"rebuilt task_id {task.task_id} != recorded episode_id {s['episode_id']}")
            sess = MergeSession(models, tcfg, task, int(s["seed"]), budget, log=lambda m, tag=tag: log(f"[{tag}] {m}"))
            s["seconds_base"] = round(time.time() - t0, 2)
            tick(f"base {tag}")
            t1 = time.time()
            solo_out, r = sess.dev_eval(solo_entry(s))
            s["seconds_solo"] = round(time.time() - t1, 2)
            s.update(sess=sess, task_ref=ref, solo_out=solo_out, solo=S.metrics(r),
                     reproduction=S.compare_recorded(s["result"], r))
            rep = s["reproduction"]
            log(f"{tag}: solo dev {S.rnd(r['reward'])} (recorded {S.rnd(s['dev_reward_final'])}"
                f"{'' if rep['match'] else ', differs: ' + ','.join(rep['differences'])})")
            if not rep["match"]:
                warnings.append(f"{tag}: solo dev differs from the record ({sorted(rep['differences'])}; edits.npz is float16)")
            usable.append(s)
            tick(f"solo {tag}")
        except Exception as ex:                                        # noqa: BLE001
            errors += 1
            tb = traceback.format_exc()
            log(f"{tag} FAILED: {type(ex).__name__}: {ex}\n{tb[-1500:]}")
            skipped.append({"entry": s["entry"], "session_id": tag, "reason": f"rebuild/solo failed: {type(ex).__name__}: {ex}",
                            "traceback": tb[-3000:]})
            models.cache.clear()
    if len(usable) < n:
        sys.exit(f"refused after the rebuild: {n - len(usable)} rules failed ({[x.get('session_id') for x in skipped]})")
    inc = list(usable)                                                 # order: (task, episode, session id); a merge has no order

    stacks = {}
    if ta_names:
        cat_w, cat_s = concat_adapter(inc, dev)
        for lam, nm in ta_names.items():
            stacks[nm] = [{"edit_id": f"{nm}:N{n}", "k": None, "lora": {"weights": cat_w, "scale": cat_s * lam}}]
    memory["after_adapters"] = R.mem_now()

    rows_dev, rows_test, ties_stats, selection = [], [], {}, {}
    t_dev = t_ties = t_test = 0.0

    def sess_record(s):
        keep = ("entry", "path", "session_id", "run_id", "git_commit", "source_gpu_type", "rule", "task", "task_source",
                "split", "episode", "seed", "episode_id", "dev_reward_final", "test_reward", "test_target_success",
                "test_control_kept", "scale", "step", "k", "lr", "accum", "edits_npz_sha256", "cost", "task_ref",
                "reproduction", "test_reproduction", "seconds_base", "seconds_solo", "seconds_solo_test")
        d = {k: s.get(k) for k in keep}
        d["kind"] = R.kind_of(s["task"])
        d["solo_dev"] = {k: (S.rnd(v) if k != "by_group" else v) for k, v in (s.get("solo") or {}).items()}
        return d

    def dev_summaries():
        names = []
        for x in rows_dev:
            if x["variant"] not in names:
                names.append(x["variant"])
        return {v: S.summarize_rows([x for x in rows_dev if x["variant"] == v and "error" not in x]) for v in names
                if any(x["variant"] == v and "error" not in x for x in rows_dev)}

    def test_summaries():
        names = []
        for x in rows_test:
            if x["variant"] not in names:
                names.append(x["variant"])
        return {v: R.summarize_test([x for x in rows_test if x["variant"] == v and "error" not in x]) for v in names
                if any(x["variant"] == v and "error" not in x for x in rows_test)}

    def best_merge(dvs):
        cands = [(selection.get(m), i) for i, m in enumerate(("ta", "ties")) if selection.get(m)]
        nm, table = R.pick_setting(cands, dvs)
        return nm, table

    def reading():
        ts = test_summaries()
        if not ts:
            return None
        dvs = dev_summaries()
        best, best_table = best_merge(dvs)
        rules_here = [s["rule"] for s in inc]
        ours_map = ours_rows.get(args.ours_variant, {})
        ours = {k: (ours_map.get(k) or {}).get("retention_test") for k in rules_here}
        ours_rows_here = [ours_map[k] for k in rules_here if k in ours_map]
        lora_variants = {}
        for role, nm in (("best", best), ("ta_chosen", selection.get("ta")), ("ties_chosen", selection.get("ties")),
                         ("ties_paper_default", ties_names.get(R.TIES_PAPER)), ("stacked", ta_names.get(1.0))):
            rs = [x for x in rows_test if x["variant"] == nm and "error" not in x] if nm else []
            if not rs:
                continue
            lo = {x["rule"]: x["retention_test"] for x in rs}
            st = sign_test_keyed(ours, lo)
            lora_variants[role] = dict(variant=nm, summary=summary_of(rs), ours_minus_lora=st,
                                       ours_better_p_lt_005=(st["p_one_sided"] is not None and st["p_one_sided"] < READ_P))
        ref_ours = {}
        sel_ours = ours_json.get("selection") or {}
        for role, nm in (("ours_regmean", args.ours_variant), ("ours_ta_chosen", sel_ours.get("ta")),
                         ("ours_ties_chosen", sel_ours.get("ties"))):
            m = ours_rows.get(nm) or {}
            rs = [m[k] for k in rules_here if k in m]
            if rs:
                ref_ours[role] = dict(variant=nm, summary=summary_of(rs))
        return {"best_lora_merge": best, "best_choice_table": best_table, "lora": lora_variants, "rank1_same_rules": ref_ours,
                "ours_rows_on_these_rules": len(ours_rows_here), "n_rules": len(rules_here),
                "rule": "12-03 12:38 registration: per K, one-sided sign test per rule (rank-1 RegMean - best LoRA merge) with "
                        "p < 0.05 in 2 of 3 bundles -> 'rank-1 merges better than LoRA'. This job is ONE bundle (K = 16, the "
                        "1.1_REGMEAN_test16 rules); it reports this bundle's p only. Best LoRA merge chosen on DEV items.",
                "smoke": smoke}

    def write_out(partial):
        mem = R.mem_now()
        w = list(warnings)
        if mem is not None and mem > MEMORY_TARGET_GIB:
            w.append(f"max_memory_allocated {mem} GiB > {MEMORY_TARGET_GIB}")
        total = time.time() - t_start
        rec = {"tool": TOOL, "version": VERSION, "created_at": C.now_kst(), "partial": partial, "device": device,
               "script_sha256": C.sha256_file(Path(__file__).resolve()),
               "args": {k: getattr(args, k) for k in vars(args)} | {"smoke": smoke, "resume": resume, "ta_lambdas_used": ta_l,
                                                                    "ties_densities_used": ties_k, "ties_lambdas_used": ties_l},
               "design": "records/results/2026-12-01_2222_1.1_방법론_사전_계획.md 12-03 12:36 / 12:38 (LoRA 합치기 기준선); "
                         "one bundle K = 16 (the rules of 1.1_REGMEAN_test16)",
               "n_rules": n, "rules": [s["rule"] for s in inc], "missing_rules": missing,
               "sessions": [sess_record(s) for s in inc], "skipped": [{k: v for k, v in x.items() if k != "result"} for x in skipped],
               "training_cost_gpu_hours": {"sum_gpu_hours_target": R.rnd(sum((s["cost"].get("gpu_hours_target") or 0.0) for s in inc), 4),
                                           "sum_gpu_hours_arm": R.rnd(sum((s["cost"].get("gpu_hours_arm") or 0.0) for s in inc), 4)},
               "reproduction": {"dev_n_match": sum(1 for s in inc if (s.get("reproduction") or {}).get("match")),
                                "test_n_match": sum(1 for s in inc if (s.get("test_reproduction") or {}).get("match")),
                                "note": "edits.npz stores A, B in float16; the sessions graded float32 adapters"},
               "dev_summary_by_variant": dev_summaries(), "selection": selection, "ties_stats_by_density": ties_stats,
               "test_summary_by_variant": test_summaries(), "reading": reading(),
               "not_done": ["RegMean on LoRA (needs every module's input Gram)", "joint retraining on the 16 rules' data",
                            "K = 4 / 8 bundles and 3 bundle seeds", "MMLU / WikiText general ability"],
               "dev_rows": rows_dev, "test_rows": rows_test, "errors": errors, "warnings": w,
               "max_memory_allocated_gib": mem, "memory_by_phase_gib": memory,
               "timing_s": {"dev_grading": round(t_dev, 1), "ties_build": round(t_ties, 1), "test_grading": round(t_test, 1),
                            "total": round(total, 1)},
               "gpu_hours": round(total / 3600, 4)}
        C.write_json(out / "lora_merge.json", rec)
        if not partial:
            C.write_json(out / "result.json", rec)

    write_out(True)

    def grade_dev(variant, stack_of):
        nonlocal errors
        for pos, s in enumerate(inc):
            t1 = time.time()
            try:
                o, r = s["sess"].dev_eval(stack_of(s))
                row = {"variant": variant, "rule": s["rule"],
                       **S.make_row(0, n, pos, s, S.metrics(r), s["solo"], s["solo_out"], o, time.time() - t1,
                                    s["dev_reward_final"])}
            except Exception as ex:                                    # noqa: BLE001
                errors += 1
                row = {"variant": variant, "rule": s["rule"], "position": pos, "session_id": s["session_id"],
                       "error": f"{type(ex).__name__}: {ex}", "traceback": traceback.format_exc()[-2000:]}
                log(f"dev {variant} {s['session_id']} FAILED: {row['error']}")
            rows_dev.append(row)
            S.append_jsonl(dev_path, row)
            tick(f"dev {variant} {s['task']}:{s['episode']}")
        rs = [x for x in rows_dev if x["variant"] == variant and "error" not in x]
        if rs:
            sm = S.summarize_rows(rs)
            log(f"dev {variant}: retention {sm['retention_dev_mean']} (min {sm['retention_dev_min']}), dev {sm['dev_mean']} vs "
                f"solo {sm['solo_dev_mean']}, general kept {sm['general_kept_mean']}; {R.mem_now()} GiB")

    # ---- dev phase
    t0 = time.time()
    if dense_solo:
        held = {}

        def ds_stack(s):
            held.clear()
            held["d"] = solo_dense(s, dev)
            return [{"edit_id": f"{s['session_id']}#dense", "k": None, "dense": held["d"], "scale": 1.0}]
        grade_dev("lora_solo_dense", ds_stack)
        held.clear()
        torch.cuda.empty_cache()
        write_out(True)
    for nm in [x for x in ta_names.values()]:
        grade_dev(nm, lambda s, nm=nm: stacks[nm])
        write_out(True)
    t_dev += time.time() - t0
    ties_cpu = {}
    for k in ties_k:
        t0 = time.time()
        try:
            D, st = ties_build(inc, k, dev)
            ties_stats[f"{k:g}"] = {"mean": {key: R.rnd(S.mean([x[key] for x in st.values()]), 5) for key in
                                             ("kept_share_mean", "energy_kept_mean", "merged_nonzero_share", "overlap_share",
                                              "dropped_by_sign_share")}, "by_module": st}
            log(f"TIES k {k:g}: {len(D)} modules in {time.time() - t0:.1f} s; {json.dumps(ties_stats[f'{k:g}']['mean'])}; "
                f"max_memory_allocated {R.mem_now()} GiB")
        except Exception as ex:                                        # noqa: BLE001
            errors += 1
            warnings.append(f"TIES k {k:g} build failed: {type(ex).__name__}: {ex}")
            log(f"TIES k {k:g} build FAILED: {type(ex).__name__}: {ex}\n{traceback.format_exc()[-1500:]}")
            t_ties += time.time() - t0
            tick(f"ties build k{k:g}")
            continue
        t_ties += time.time() - t0
        tick(f"ties build k{k:g}")
        t0 = time.time()
        for lam in ties_l:
            nm = ties_names[(k, lam)]
            stacks[nm] = [{"edit_id": f"{nm}:N{n}", "k": None, "dense": D, "scale": lam}]
            grade_dev(nm, lambda s, nm=nm: stacks[nm])
            write_out(True)
        t_dev += time.time() - t0
        DENSE.clear()
        ties_cpu[k] = {key: v.cpu() for key, v in D.items()}           # the test phase moves the chosen one back
        for lam in ties_l:
            stacks[ties_names[(k, lam)]][0]["dense"] = ties_cpu[k]
        del D
        torch.cuda.empty_cache()
    memory["after_dev"] = R.mem_now()
    dvs = dev_summaries()
    if ta_names:
        selection["ta"], selection["ta_table"] = R.pick_setting([(nm, lam) for lam, nm in ta_names.items()], dvs)
    if ties_names:
        selection["ties"], selection["ties_table"] = R.pick_setting(
            [(ties_names[(k, lam)], abs(k - R.TIES_PAPER[0]) + abs(lam - R.TIES_PAPER[1]))
             for k in ties_k for lam in ties_l if ties_names[(k, lam)] in stacks], dvs)
    selection.update(selected_at=C.now_kst(),
                     criterion="regmean_check.pick_setting: highest dev retention_dev_mean; ties -> higher dev general_kept_mean "
                               "-> (TA) smaller lambda, (TIES) nearest k 0.2, lambda 1; dev items only, before any test item")
    log(f"selection (dev only): Task arithmetic {selection.get('ta')}, TIES {selection.get('ties')}")
    write_out(True)

    # ---- test phase: solo (denominator; compared with the record), then each merge
    t0 = time.time()
    test_vars = ["lora_solo"]
    for nm in (ta_names.get(1.0), selection.get("ta"), selection.get("ties"), ties_names.get(R.TIES_PAPER)):
        if nm and nm not in test_vars and nm in stacks:
            test_vars.append(nm)
    dev_by = {(x["variant"], x["session_id"]): x for x in rows_dev if "error" not in x}
    on_gpu = {}
    for variant in test_vars:
        stack = None
        if variant != "lora_solo":
            stack = stacks[variant]
            if "dense" in stack[0]:
                kk = next(k for (k, lam), nm in ties_names.items() if nm == variant)
                if kk not in on_gpu:
                    on_gpu.clear()
                    torch.cuda.empty_cache()
                    on_gpu[kk] = {key: v.to(dev) for key, v in ties_cpu[kk].items()}
                stack = [dict(stack[0], dense=on_gpu[kk])]
        for pos, s in enumerate(inc):
            t1 = time.time()
            try:
                if variant == "lora_solo":
                    t = R.test_eval(s["sess"], solo_entry(s))
                    s["solo_test_m"] = R.test_metrics(t)
                    s["seconds_solo_test"] = round(time.time() - t1, 2)
                    s["test_reproduction"] = R.compare_test(s["result"], t)
                    rep = s["test_reproduction"]
                    log(f"{s['session_id']}: solo test {S.rnd(t['test_reward'])} (recorded {S.rnd(s.get('test_reward'))}"
                        f"{'' if rep['match'] else ', differs: ' + ','.join(rep['differences'])})")
                    if not rep["match"]:
                        warnings.append(f"{s['session_id']}: solo test differs from the record ({sorted(rep['differences'])})")
                    row = R.test_row("lora_solo", pos, s, t, time.time() - t1,
                                     {"dev_reward": s["solo"]["dev_reward"], "retention_dev": 1.0})
                else:
                    if s.get("solo_test_m") is None:
                        raise RuntimeError("no solo test grading for this rule")
                    t = R.test_eval(s["sess"], stack)
                    row = R.test_row(variant, pos, s, t, time.time() - t1, dev_by.get((variant, s["session_id"])))
                row["rule"] = s["rule"]
                S.append_jsonl(ans_path, {"variant": variant, "session_id": s["session_id"], "rule": s["rule"],
                                          "example_outputs": t.get("example_outputs"),
                                          "test_target_outputs": t.get("test_target_outputs")})
            except Exception as ex:                                    # noqa: BLE001
                errors += 1
                row = {"variant": variant, "rule": s["rule"], "position": pos, "session_id": s["session_id"],
                       "error": f"{type(ex).__name__}: {ex}", "traceback": traceback.format_exc()[-2000:]}
                log(f"test {variant} {s['session_id']} FAILED: {row['error']}")
            rows_test.append(row)
            S.append_jsonl(test_path, row)
            tick(f"test {variant} {s['task']}:{s['episode']}")
        rs = [x for x in rows_test if x["variant"] == variant and "error" not in x]
        if rs:
            sm = R.summarize_test(rs)
            log(f"test {variant}: retention {sm['retention_test_mean']} (by kind "
                f"{json.dumps({k: v['retention_test_mean'] for k, v in sm['retention_by_kind'].items()})}), test "
                f"{sm['test_mean']} vs solo {sm['solo_test_mean']}, general kept {sm['general_kept_mean']} "
                f"(solo {sm['solo_general_kept_mean']}), KL {sm['control_next_token_kl_mean']}")
        t_test = time.time() - t0
        write_out(True)

    for s in inc:
        s["sess"]._ev_weights([])
    restored = DENSE.restored() and all(torch.equal(m.weight.data, w0) for m, w0 in zip(ev.down, ev.W0)) and not BL._HOOKS["ev"]
    if not restored:
        warnings.append("restore check failed: weights differ from the original or LoRA hooks remain")
    memory["end"] = R.mem_now()
    write_out(False)
    rd = reading()
    if rd:
        log(f"reading: best LoRA merge {rd['best_lora_merge']}; " + "; ".join(
            f"{role} {v['variant']} retention {v['summary']['retention_test_mean']} by kind "
            f"{json.dumps({k: x['retention_test_mean'] for k, x in v['summary']['by_kind'].items()})} general "
            f"{v['summary']['general_kept_mean']}, ours - lora {v['ours_minus_lora']['wins']}:{v['ours_minus_lora']['losses']} "
            f"p {v['ours_minus_lora']['p_one_sided']}" for role, v in rd["lora"].items()))
        log("rank-1 on the same rules: " + "; ".join(
            f"{role} {v['variant']} {v['summary']['retention_test_mean']}" for role, v in rd["rank1_same_rules"].items()))
    log(f"done: {len(rows_dev)} dev rows, {len(rows_test)} test rows, {errors} errors, max_memory_allocated {R.mem_now()} GiB, "
        f"{time.time() - t_start:.0f} s")
    prog.update(stage="done", k=k_done, errors=errors, last_progress_at=C.now_kst(),
                gpu_hours_target=round((time.time() - t_start) / 3600, 6))
    return 0 if errors == 0 and restored else 1


if __name__ == "__main__":
    sys.exit(main())
