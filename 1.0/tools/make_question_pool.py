"""Directive v2 §8.4 and §13 step 5: the question pool used by the write tool to compute u and v.

Source: a public dataset unrelated to IWIBench. We use Google Natural Questions (open) `nq_open`, train split:
real user search questions, short, plain, many topics. No sentence is written by an agent.
Rule (fixed before any run):
  1. load `nq_open` train (revision recorded);
  2. keep questions with 20 <= len(question) <= 120 characters, ASCII only, no newline;
  3. deduplicate by lower-cased text;
  4. shuffle with numpy default_rng(20261205) and keep the first 2000;
  5. append "?" if the question does not end with one (NQ questions have no question mark).
Writes 1.0/prereg/question_pool.json (list of strings + metadata) and prints its sha256, which is committed
(and shown on the dashboard) before 1.0_A runs. Session seeds pick their subset from this list (see the tool).
"""
import hashlib, json, sys
from pathlib import Path

import numpy as np
from datasets import load_dataset

SEED, N, LO, HI = 20261205, 2000, 20, 120


def main(out):
    ds = load_dataset("google-research-datasets/nq_open", split="train")
    rev = getattr(ds, "_fingerprint", None)
    seen, qs = set(), []
    for q in ds["question"]:
        q = q.strip()
        if not (LO <= len(q) <= HI) or "\n" in q or not q.isascii():
            continue
        k = q.lower()
        if k in seen:
            continue
        seen.add(k)
        qs.append(q)
    order = np.random.default_rng(SEED).permutation(len(qs))[:N]
    pool = [qs[i] if qs[i].endswith("?") else qs[i] + "?" for i in order]
    body = {"source": "google-research-datasets/nq_open", "split": "train", "dataset_fingerprint": rev,
            "rule": f"len {LO}-{HI} chars, ascii, no newline, dedup lower-case, shuffle default_rng({SEED}), first {N}, add '?'",
            "n_candidates_after_filter": len(qs), "questions": pool}
    text = json.dumps(body, ensure_ascii=False, indent=1)
    Path(out).write_text(text)
    print("question_pool", len(pool), "sha256", hashlib.sha256(text.encode()).hexdigest())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "1.0/prereg/question_pool.json")
