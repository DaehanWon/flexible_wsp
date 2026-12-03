"""pure-helper tests for baseline_memit (torch, wsp_core, tasks stubbed; no model code)"""
import sys
import types
from pathlib import Path

tools = Path(sys.argv[1])
torch = types.ModuleType("torch")
sys.modules["torch"] = torch
C = types.ModuleType("wsp_core")
C.V = Path("/repo/1.0")
C.ROOT = Path("/repo")
C.TARGET_ID = "google/gemma-3-4b-it"
C.TARGET_REVISION = "093f9f388b31de276ce2de164bdc2081324b9767"
sys.modules["wsp_core"] = C
T = types.ModuleType("tasks")
sys.modules["tasks"] = T
sys.path.insert(0, str(tools))
import baseline_memit as BM  # noqa: E402

# fill_template
t, a, b = BM.fill_template("The mother tongue of {} is", "Danielle Darrieux")
assert t == "The mother tongue of Danielle Darrieux is" and t[a:b] == "Danielle Darrieux", (t, a, b)
t, a, b = BM.fill_template("{} is a", "X Y")
assert (t, a, b) == ("X Y is a", 0, 3)
try:
    BM.fill_template("no slot", "x")
    raise AssertionError("should raise")
except ValueError:
    pass
# context template composed with the prompt (ctx.format(prompt) keeps the prompt's {})
ctx = BM.context_text("The {weird} text\n\nhere")
assert ctx == "The  weird  text here. {}", repr(ctx)
full = ctx.format("{} plays the")
assert full == "The  weird  text here. {} plays the", full
t, a, b = BM.fill_template(full, "Miles Davis")
assert t[a:b] == "Miles Davis"

# last_token_index: "<bos>" (0,5), "▁The"/"The" (5,8), " mother" (8,15), ..., subject tokens, " is"
offs = [(0, 5), (5, 8), (8, 15), (15, 22), (22, 25), (25, 34), (34, 38), (38, 43), (43, 46)]
text = "<bos>The mother tongue of Danielle Darrieux is"
s0 = text.index("Danielle")
s1 = s0 + len("Danielle Darrieux")
# tokens: "Danielle" spans (25,34) incl. leading space at 25? build exact offsets from text instead
import re  # noqa: E402
toks = [(0, 5)] + [(m.start(), m.end()) for m in re.finditer(r"\s?\S+", text[5:])]
toks = [(0, 5)] + [(x + 5, y + 5) for x, y in toks[1:]]
i = BM.last_token_index(toks, s1)
assert text[toks[i][0]:toks[i][1]].strip() == "Darrieux", (text[toks[i][0]:toks[i][1]])
# special token with an empty span is skipped; merged boundary token is taken
assert BM.last_token_index([(0, 0), (0, 3), (3, 7)], 5) == 2
assert BM.last_token_index([(0, 0), (0, 3), (3, 7)], 3) == 1
try:
    BM.last_token_index([(0, 0)], 4)
    raise AssertionError("should raise")
except ValueError:
    pass

# cache name
n = BM.mom2_cache_name(5, 500000, 512, 20261202, "wikitext-103-raw-v1", "train")
assert n == "gemma-3-4b-it@093f9f38__down_proj_in__L5__wikitext_doc_wikitext-103-raw-v1_train__n500000__seq512__seed20261202.pt", n
assert BM.CACHE_DIR == Path("/repo/1.0/runs/_cache/mom2")
assert set(BM.ARMS) == {"memit_ref", "alphaedit_ref", "memit_chat_ref", "alphaedit_chat_ref"}
assert BM.EDIT_LAYERS == (4, 5, 6, 7, 8)


# requested_rewrite: non-CounterFact task refused with a clear error
class Fake:
    source, family = "iwibench", "output_code_remapping"


try:
    BM.requested_rewrite(Fake())
    raise AssertionError("should raise")
except ValueError as e:
    assert "CounterFact-only" in str(e)


# requested_rewrite on a fake CounterFact episode
class FakeCF:
    source, family = "counterfact", "counterfact_P103"
    ep = {"split": "test", "relation_id": "P103", "seed": 1, "case_id": 7, "target_new": "English", "target_true": "French",
          "targets": [{"prompt": "The mother tongue of Danielle Darrieux is"}]}


recs = [{"case_id": 3}, {"case_id": 7, "requested_rewrite": {"prompt": "The mother tongue of {} is", "subject": "Danielle Darrieux",
                                                           "target_new": {"str": "English"}, "target_true": {"str": "French"}},
                         "paraphrase_prompts": ["SHOULD NOT BE READ"]}]
T.cf_relation_records = lambda split, rel: (recs, [0, 1])
rr = BM.requested_rewrite(FakeCF())
assert rr["prompt"] == "The mother tongue of {} is" and rr["subject"] == "Danielle Darrieux" and rr["target_new"] == "English"
assert "paraphrase" not in str(rr)

# run_1_1_auto: version_of and smoke rule (parsed, not imported: it imports tasks/wsp_core for real)
import ast  # noqa: E402
src = (tools / "run_1_1_auto.py").read_text()
tree = ast.parse(src)
ns = {"re": re, "VERSION": "v2"}
for node in tree.body:
    if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "BASELINE_ARMS" for t in node.targets):
        exec(compile(ast.Module([node], []), "x", "exec"), ns)
    if isinstance(node, ast.FunctionDef) and node.name == "version_of":
        exec(compile(ast.Module([node], []), "x", "exec"), ns)
vo = ns["version_of"]
assert vo("memit_ref") == "memit" and vo("alphaedit_ref") == "alphaedit" and vo("memit_chat_ref") == "memit_chat"
assert vo("tool_only_ref") == "ref" and vo("v9_auto") == "v9" and vo("v9x_auto") == "v9x" and vo("v7l_auto") == "v7l"
assert vo("v4d2_form_ctrl") == "v4d" and vo("auto_rule") == "v2"
BA = ns["BASELINE_ARMS"]
smoke = lambda arms: arms if arms and all(a in BA for a in arms) else arms[:1]
assert smoke(["memit_ref", "alphaedit_ref"]) == ["memit_ref", "alphaedit_ref"]
assert smoke(["v9_auto", "memit_ref"]) == ["v9_auto"] and smoke(["auto_rule", "auto_style"]) == ["auto_rule"] and smoke([]) == []
print("all helper tests passed")
