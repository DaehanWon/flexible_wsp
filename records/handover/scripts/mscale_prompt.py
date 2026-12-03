import json, os
from math import comb
def sign_p(w, l):
    n = w + l
    return sum(comb(n, k) for k in range(w, n + 1)) / 2 ** n if n else 1.0
first = True
for r in ["1.1_MSCALE_N32a", "1.1_MSCALE_N32b", "1.1_MSCALE_N32c", "1.1_MSCALE_N64a", "1.1_MSCALE_N64b", "1.1_MSCALE_N64c"]:
    rows = [json.loads(l) for l in open(r + "/test_rows.jsonl") if l.strip()]
    if first:
        print("keys:", [k for k in rows[0].keys()]); print("variants:", sorted({x["variant"] for x in rows})); first = False
    sk = next(k for k in ("test", "test_reward", "reward", "score") if k in rows[0])
    by = {}
    for x in rows: by.setdefault(x["variant"], {})[x["session_id"]] = x
    rm = next(v for v in by if v.startswith("regmean")); pr = next(v for v in by if v.startswith("prompt"))
    A, B = by[rm], by[pr]
    ds = [(A[s]["kind"], A[s][sk] - B[s][sk]) for s in A if s in B and A[s].get(sk) is not None and B[s].get(sk) is not None]
    d = [x for _, x in ds]; w = sum(1 for x in d if x > 1e-9); l = sum(1 for x in d if x < -1e-9)
    kinds = {}
    for k, x in ds: kinds.setdefault(k, []).append(x)
    ok = sum(d) / len(d) >= 0.05 and sign_p(w, l) < 0.05
    print("%s (%s, score key %s): rules %d, mean diff %+.3f, W/L %d/%d, one-sided sign p %.2g -> %s | by kind %s" % (r, rm, sk, len(d), sum(d) / len(d), w, l, sign_p(w, l), "meets (a)" if ok else "does not meet (a)", {k: "%+.2f (n %d)" % (sum(v) / len(v), len(v)) for k, v in sorted(kinds.items(), key=lambda t: str(t[0]))}))
