#!/usr/bin/env python3
"""Back-compute FLOPs for every finished 1.1 run from its records (user 2026-12-03: cost is always FLOPs).

Inputs (made by flops_collect.py and the merge-bundle extract in publish_profile.sh):
  --sessions HOST=collect.json ...   per-session token records (cs103, mlml copy on cs103, penguin)
  --merges merge_bundles.json        merge runs: constituent sessions, RegMean sequence tokens, variants, prompt cost
Output: 1.0/dashboard/profile_data/flops.json (shape in profile_data/SCHEMA.md).

Counting rule (written into the output's "definition"):
  * Gemma 3 4B IT text model: N = 3,880,263,168 parameters (embedding 671,252,480 is tied to the output head, so it is
    counted once as the head matmul). One token through the model = 2N FLOPs. Attention score FLOPs (QK^T, AV) are
    left out: prompts here are short (< 2.2k tokens), they add a few percent.
  * The session runner already sums tokens this way (run_1_1_auto.py: target_flops = 2N x tokens; a training token is
    counted twice, forward + backward of activations, write_tool.py / baseline_lora.py / baseline_memit.py). Frozen base
    weights need no weight gradient, so 4N per training token is the right size for rank-1 edits, LoRA and MEMIT's
    target-vector optimisation.
  * Making the edit = tokens of the method's own tool calls (write_edit, lora_train, memit_edit, alphaedit_edit,
    steer_edit, diffmean_edit, ice_train, ice_dev_train) x 2N + the editor model's FLOPs. This includes the method's own
    dev selection (strength, step). Evaluation (the session's other tokens: original model's dev answers, test
    scoring) is reported apart as "eval".
  * Merge step (RegMean): answers for the merge data (2N per sequence token), input capture for each edited layer l
    (forward up to the down_proj input of layer l: 2 x T x (l + 0.72) x N_layer, N_layer = 94,371,840), Gram 2 x T x d^2
    per layer (d = 10,240 for down_proj; LoRA RegMean adds the 2,560 / 2,048 inputs), Cholesky d^3 / 3 per layer and
    RegMean variant. TIES / Task arithmetic: dense deltas 2 x N_rules x 2,560 x 10,240 per layer and variant.
  * Known gaps: MEMIT/AlphaEdit covariance statistics (one pass over 500k Wikipedia tokens, about 3.9e15, made once per
    model and reused) are not in the session tokens; listed apart. A prompt baseline has no making cost; its cost is
    per query (extra prompt tokens x 2N).
"""
import argparse
import json
import re
from pathlib import Path

N = 3880263168
N_LAYER = 94371840
D_DOWN, D_H, D_O = 10240, 2560, 2048
GPU = {"cs103": "RTX PRO 6000", "mlml": "A6000", "penguin": "GB10"}
REPO = Path(__file__).resolve().parents[2]


def load_sessions(specs):
    agg, per = {}, {}
    for spec in specs:
        host, path = spec.split("=", 1)
        d = json.loads(Path(path).read_text())
        for k, a in d.get("sessions", {}).items():
            run, arm, split, status = k.split("|")
            if status != "ok":
                continue
            key = f"{run}|{arm}|{split}"
            if key in agg:          # penguin keeps copies of cs103 runs: the first host given (cs103) wins
                continue
            make = 2 * N * a["tool_tokens"] + a["editor_flops"]
            ev = 2 * N * (a["tok_in"] + a["tok_out"] - a["tool_tokens"])
            agg[key] = {"host": host, "gpu": GPU[host], "n": a["n"], "make_total": make, "eval_total": ev,
                        "per_edit": make / a["n"] if a["n"] else None, "eval_per_session": ev / a["n"] if a["n"] else None,
                        "by_tool_tokens": a["by_tool"], "gpu_hours_total": round(a["gpu_h"], 4),
                        "tasks": a["tasks"], "check": "make=0 (no tool call: prompting/teacher arm)" if make == 0 else ""}
        for sk, v in d.get("per_session", {}).items():
            arm, split, status, tool_tok, ed, tot = v
            if sk in per:
                continue
            per[sk] = {"host": host, "arm": arm, "split": split, "status": status,
                       "make": 2 * N * tool_tok + ed, "eval": 2 * N * (tot - tool_tok)}
    return agg, per


def merge_flops(run, rec, per):
    out = []
    for b in rec.get("bundles", []):
        n_rules = b.get("N") or 0
        T = b.get("seq_tokens") or 0
        layers = list(range(4, 13)) if run.endswith("_l412") else list(range(34))
        variants = b.get("variants") or []
        n_reg = max(1, sum(1 for v in variants if "regmean" in v.lower())) if T else 0
        n_tt = sum(1 for v in variants if v.lower().startswith(("ta", "ties", "lora_ta", "lora_ties")))
        lora = rec.get("tool") == "lora_regmean_check"
        gen = 2 * N * T
        cap = sum(2 * T * (l + 0.72) * N_LAYER for l in layers) if T else 0
        if lora:
            gram = len(layers) * 2 * T * (2 * D_H ** 2 + D_O ** 2 + D_DOWN ** 2)
            solve = len(layers) * n_reg * (2 * D_H ** 3 + D_O ** 3 + D_DOWN ** 3) / 3
        else:
            gram = len(layers) * 2 * T * D_DOWN ** 2 if T else 0
            solve = len(layers) * n_reg * D_DOWN ** 3 / 3 if T else 0
        tt = len(layers) * n_tt * 2 * n_rules * D_H * D_DOWN
        edits, missing = 0, []
        for (rid, sid, arm) in b.get("rules") or []:
            s = per.get(f"{rid}/{sid}")
            if s is None:
                missing.append(f"{rid}/{sid}")
            else:
                edits += s["make"]
        pc = b.get("prompt_cost") or {}
        prompt_q = 2 * N * pc["prefix_tokens"] if pc.get("prefix_tokens") else None
        out.append({"N": n_rules, "seed": b.get("seed"), "layers": f"{layers[0]}~{layers[-1]}", "seq_tokens": T,
                    "edits_total": edits if b.get("rules") else None, "edits_missing": missing,
                    "merge_parts": {"answers": gen, "capture": cap, "gram": gram, "solve": solve, "ties_ta": tt},
                    "merge_total": gen + cap + gram + solve + tt,
                    "total_with_edits": (edits + gen + cap + gram + solve + tt) if b.get("rules") and not missing else None,
                    "regmean_variants": n_reg, "ties_ta_variants": n_tt,
                    "prompt_extra_per_query": prompt_q, "prompt_prefix_tokens": pc.get("prefix_tokens")})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", action="append", required=True)
    ap.add_argument("--merges")
    ap.add_argument("--out", default=str(REPO / "1.0/dashboard/profile_data/flops.json"))
    a = ap.parse_args()
    agg, per = load_sessions(a.sessions)
    merges = {}
    if a.merges and Path(a.merges).exists():
        raw = json.loads(Path(a.merges).read_text())
        for run, rec in raw.items():
            if "bundles" in rec:
                merges[run] = {"tool": rec.get("tool"), "args": rec.get("args"), "bundles": merge_flops(run, rec, per)}
        # a test run that loads a saved merge (regmean_test --from-run) pays the edits and the merge of its source run
        for run, m in merges.items():
            src = (m.get("args") or {}).get("from_run")
            if src in merges and m["bundles"] and merges[src]["bundles"]:
                b, sb = m["bundles"][0], merges[src]["bundles"][0]
                b["edits_total"], b["edits_missing"] = sb["edits_total"], sb["edits_missing"]
                b["merge_parts"] = dict(sb["merge_parts"], ties_ta=b["merge_parts"]["ties_ta"])
                b["merge_total"] = sum(b["merge_parts"].values())
                b["total_with_edits"] = (b["edits_total"] + b["merge_total"]) if not b["edits_missing"] else None
                b["note"] = f"RegMean 합치기와 구성 편집은 {src}에서 만들었다(그 값을 옮김). TIES/TA는 이 실행에서 만들었다."
    doc = {"definition": __doc__.split("Counting rule (written into the output's \"definition\"):")[1].strip(),
           "params": {"gemma-3-4b-it (text)": N, "per decoder layer": N_LAYER},
           "by_run_arm_split": agg, "merges": merges,
           "by_session": {k: [v["arm"], v["split"], float(f"{v['make']:.4g}"), float(f"{v['eval']:.4g}")]
                          for k, v in per.items() if v["status"] == "ok" and v["split"] == "test"},
           "gaps": ["MEMIT/AlphaEdit 공분산 통계(위키 50만 토큰, 약 3.9e15)는 세션 토큰에 없다. 모델당 한 번 만들어 재사용한다.",
                    "attention 점수 계산(QK^T, AV)은 넣지 않았다. 프롬프트가 2.2k 토큰 이하라 몇 % 수준이다.",
                    "합치기 단계의 FLOPs는 세션 토큰이 아니라 코드(regmean_check.py, lora_regmean_check.py)와 기록된 시퀀스 토큰 수에서 역산했다."]}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    for e in (doc.get("by_run_arm_split") or {}).values():   # 4 significant digits, as by_session (the page shows 3-4)
        for k in ("make_total", "eval_total", "per_edit", "eval_per_session"):
            if isinstance(e.get(k), (int, float)):
                e[k] = float(f"{e[k]:.4g}")
    txt = json.dumps(doc, ensure_ascii=False, separators=(",", ":"))
    # big whole-number floats (1344000000000000.0) are written as 1.344e15: same value when read back, the file stays
    # under the 1 MB pre-commit limit (12-04 07:3x: 979,602 bytes)
    def _short(m):
        x = float(m.group(1))
        for p in range(1, 18):                      # shortest form that reads back to the same float
            t = f"{x:.{p}g}"
            if float(t) == x:
                return t.replace("e+", "e")
        return m.group(0)
    txt = re.sub(r'(?<![\w.])(\d{7,})\.0(?![\d])', _short, txt)
    Path(a.out).write_text(txt)
    print(f"wrote {a.out}: {len(agg)} run|arm|split rows, {len(merges)} merge runs")


if __name__ == "__main__":
    main()
