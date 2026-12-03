import json, glob, os, sys
# read-only: the "rule in the prompt" reference answers, and how the teacher prompt is laid out in a v9 session transcript
def T(s, n=300):
    return str(s).replace("\n", "\\n")[:n]
for run in ("1.1_RANGE_prompt", "1.1_RANGE_prompt_srd"):
    j = json.load(open("1.0/runs/%s/diag_ceiling.json" % run))
    for p in j["pairs"]:
        print("%s | %s ep%s s%s | rule_source %s | everywhere: reward %.2f target %.2f control %.2f | targets_only: reward %.2f target %.2f" % (
            run, p.get("family"), p.get("episode"), p.get("seed"), p.get("rule_source"),
            p["everywhere"].get("reward") or 0, p["everywhere"].get("target_success") or 0, p["everywhere"].get("control_kept") or 0,
            p["targets_only"].get("reward") or 0, p["targets_only"].get("target_success") or 0))
        print("      answers:", T(json.dumps(p.get("target_answers_head"), ensure_ascii=False), 520))
print("---- log head of the reference run")
print(T(open("1.0/runs/1.1_RANGE_prompt/log.txt").read()[:1500], 1500))
print("---- config")
print(open("1.0/runs/1.1_RANGE_prompt/config.yaml").read()[:700])
# transcript of a v9 withholding session: first lines (how the instructed prompt is built)
for p in sorted(glob.glob("1.0/runs/1.1_RANGE_v9_sfw/sessions/*tes0__s7*/transcript.jsonl")):
    L = open(p).read().splitlines()
    print("---- transcript", p, "lines", len(L))
    for ln in L[:6]:
        print("   ", T(ln, 900))
for p in sorted(glob.glob("1.0/runs/1.1_RANGE_v9_sfw/sessions/*tes0__s7*/result.json")):
    r = json.load(open(p))
    d = r.get("detail") or {}
    print("---- Sweden session: examples head:", T(json.dumps((d.get("examples") or [])[:4], ensure_ascii=False), 500))
    print("     contrast_examples head:", T(json.dumps((d.get("contrast_examples") or [])[:3], ensure_ascii=False), 900))
    print("     chosen:", T(json.dumps(d.get("chosen"), ensure_ascii=False), 600))
