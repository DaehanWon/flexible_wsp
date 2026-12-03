import json
p = "1.0/analysis/1_1_M1.ipynb"
nb = json.load(open(p))
src = lambda i: "".join(nb["cells"][i]["source"])
def setsrc(i, s):
    nb["cells"][i]["source"] = s.splitlines(keepends=True)
c1 = src(1)
old = "        'runs_hosts/**/m1v6__*/result.json', 'runs/**/m1v6__*/result.json']     # E8 v6_teacher (12-02 03:2x prereg)"
assert old in c1
c1 = c1.replace(old, "        'runs_hosts/**/m1v6__*/result.json', 'runs/**/m1v6__*/result.json',     # E8 v6_teacher (12-02 03:2x prereg)\n"
                     "        'runs_hosts/**/m1v4d__*/result.json', 'runs/**/m1v4d__*/result.json']   # G draws v4d1..3 (12-02 03:3x prereg)")
setsrc(1, c1)
ADD = open("/private/tmp/claude-501/-Users-daehan-KAIST-courses-2026F-AIC330-llm-Introduction-LLM/6f269fa5-46aa-43c8-9cb6-5fdd3f792d63/scratchpad/nb_add_r4.txt").read()
setsrc(4, src(4) + ADD)
json.dump(nb, open(p, "w"), ensure_ascii=False, indent=1)
print("patched")
