+
+
+
+
+
+
+
+
+
+
+
+
+                                                          early=TEACH_GOOD if v9p else None,            # a (v9p 3)
+                                                          subset=PICK_SUBSET if v9q else None)          # (v9gq 1)
+                                                     >= (POOL_RESCUE_FAST if is_fast else POOL_RESCUE))):
+                                                 or (is_v9 and cands[0][2]["dev_reward"]
+                                           for c in cands}
+                                    "candidate_item_scores": len(cands) * len(sub) + len(items) - len(sub)}}
+                                    "candidates_scored": len(cands),
+                                 "n_rewrites_parsed": 0, "raw_head": "", "n_dev_target_items": len(items), "early_stop": es}
+                            "subject": subj0, "lines": {n: len(v) for n, v in gen9p.items()}}
+                         "contrast_s": 0.0, "contrast_calls": 0, "contrast_questions": 0}
+                         "early_stop": es,
+                         "n_rewrites_parsed": len(lines), "raw_head": text[:600], "n_dev_target_items": len(items),
+                         "subset": {"n": len(sub), "scored_on_all": [best], "subset_success": sub_scores,
+                        "form_block_skipped": form_skip,
+                        "form_n_ask": 0 if form_skip else L["n_ask"],
+                        "frame_variants_added": (info.get("frame_variants") or {}).get("added")}
+                        "normalizer_table": "chosen candidate only" if sb else "every candidate (as v9gp)",
+                        "rewrite_threshold": (ti.get("early_stop") or {}).get("threshold"),
+                        "rewrites_skipped": bool((ti.get("early_stop") or {}).get("rewrites_skipped")),
+                        "teacher_candidate_item_scores": sb["candidate_item_scores"] if sb else len(ti["candidates"]) * n_items,
+                        "teacher_candidates_scored": len(ti["candidates"]),
+                        "teacher_chosen_scored_on": n_items,
+                        "teacher_items_per_candidate": sb["n"] if sb else n_items,
+                      warm={"alphas": [0.0625, 0.125, 0.25, 0.5, 1, 2], "layers_top": 12}, neg_batched=True, strength_two_stage=True)
+                     if not r[3]][:L["near_max"]]
+                    detail["teacher_reuse"], filled = v9p_prefill(s, teach, use)
+                    detail["teacher_reuse"]["reused"] = bool(name not in errs and s._opt_cache.get(filled[0]) is filled[1])
+                    lines.append(q)
+                    store[q] = (y, tb7)
+                    tp["disk_cache_dir_error"] = s.disk_cache_log["dir_error"]
+                "head": [{"q": c[0], "with_rule": c[2][:100]} for c in kept[:4]]})
+                "missing_head": miss[:3]}, None
+                # already in the session's used counts; seconds_cache_save is inside write_edit's teacher_and_negatives stage
+                # v9p1: the cost with the amortisation (as measured) and without it (add these back): a hit's tokens are
+                a1, a0, tb7 = s._teacher_tokens(qs, teach, s.cfg["opt"]["answer_tokens"], cfg)
+                continue
+                continue
+                detail.setdefault("teacher_reuse", {"reused": False, "why": "no generated edit (fewer than examples.min questions)"})
+                detail["timing_prepare"] = tp
+                filled = None
+                for q, y in zip(qs, a1):
+                hit = (s.task.task_id, which, instruction) in s.m.cache     # the key of Session._original_answers
+                hit = False
+                if 8 <= len(q) <= 600:
+                if filled is not None:                          # reused = write_edit ran and its training answers are ours
+                if is_v9p and name == "generated":              # v9p 2: contrast7's teacher answers into write_edit's cache
+                if name == "pool" and cands and ((lean and not is_fast)
+                if s.disk_cache_log.get("dir_error"):
+                made.append((f"{ps[fr][j]} {fr}", fr))
+                pn = s.disk_cache_log.get("opt_neg") or {}
+                q = m.group(1).strip().strip('"').strip()
+                return orig_answers(which, items, instruction)
+                store[q] = (y, tb7)
+                tcfg["opt"][key] = copy.deepcopy(lean_cfg[key])
+                tp = dict(s.prep_timing)
+                tp["pool_controls"] = pn or None                # write_edit's pool negatives (disk cache, v9p1 record)
+                tp["prepare_other_s"] = round(t_prep - tp["teacher_choice_s"] - tp["generation_s"] - tp["contrast_s"], 2)
+                tp["prepare_total_s"] = round(t_prep, 2)        # v7_prepare: teacher choice + generation + contrast + the rest
+                tp["seconds_cache_save"] = pn.get("seconds_cache_save", 0.0)
+                tp["seconds_not_rerun"] = pn.get("seconds_not_rerun", 0.0)
+                tp["session_setup_s"] = round(t_sess, 2)        # Session(): the original dev answers (base_dev, as v9), the pool
+                tp["tokens_not_rerun"] = pn.get("tokens_not_rerun", [0, 0])
+                tp["write_edit_stages"] = {c[0]: {k: c[1]["timing_s"].get(k) for k in ("teacher_and_negatives", "controls", "train")}
+            L = dict(L, n_ask=V9Q_N_ASK)
+            a1 = [y[:CONTRAST_MAX] for y in full]              # the contrast reads the first CONTRAST_MAX tokens, as before
+            a1 = lm.generate([lm.prompt_ids(q, teach) for q in qs], CONTRAST_MAX, batch=32)
+            ans = s._original_answers("dev_instructed", items, c)     # cached: the full pick below reads the same answers
+            best = max(range(len(first)), key=lambda i: (sc[i], -i))
+            blocks["others"] = GEN_OTHERS.format(subj=subj0, n=L["near_max"])             # S
+            blocks["prefix"] = GEN_PREFIX.format(subj=subj0, n=L["n_same_ask"])           # b'
+            blocks["same"] = GEN_SAME.format(ex=exs4, n=L["n_same_ask"])                 # b, and b' when b did not run
+            blocks["stem"] = GEN_STEM.format(ex=exs4, subj=subj0, n=L["n_same_ask"])      # b', c
+            cands.append(c)
+            continue
+            continue
+            continue
+            es["rewrites_skipped"] = True
+            except TypeError:                                   # unhashable: the original raises as before
+            first.append(c)
+            for q, y in zip(qs, full):
+            frames.append(fr)
+            full, _, tb7 = s._teacher_tokens(qs, teach, s.cfg["opt"]["answer_tokens"], cfg)
+            gen9p_used.update(n for n, _ in named)
+            got_f = info["frame_variants"].pop("rows")
+            gp.append(("same", GEN_SAME.format(ex=exs, n=L["n_same_ask"])))
+            i0, o0 = s.used["target_tokens_in"], s.used["target_tokens_out"]
+            if is_v9p:                                          # v9p 5: the preparation's stage times (seconds)
+            if j < len(ps[fr]) and len(made) < FRAME_MAX:
+            if key in lean_cfg:
+            if m:
+            if norm(c) in seen or (i > 0 and len(lm.prompt_ids(c)) > PARA_MAX_TOKENS):
+            if norm(c) in seen or len(lm.prompt_ids(c)) > PARA_MAX_TOKENS:
+            if not hit:
+            if store is not None:                                # v9p 2: already at write_edit's cap
+            info["frame_variants"] = frame_variants(s, W, teach, tg, subj, pres, have | {key(r[0]) for r in rows}, key)
+            info["one_call"]["blocks"].remove("form")
+            is_fast = spec["arm"].startswith(V9G_ARMS)          # v9g, v9gp: the pool edit as v9f's rescue (POOL_RESCUE_FAST)
+            is_v9 = is_v9n or spec["arm"].startswith(("v9_", "v9x_", "v9p_") + V9G_ARMS)
+            is_v9q = spec["arm"].startswith("v9gq_")            # v9gq: v9gp + the cuts of the comment above PICK_SUBSET
+            m = re.match(r"^\s*\d+\s*[\.\):]\s*(.+?)\s*$", line)
+            order = [c8]                             # every candidate here would regenerate them all on every item
+            order = [c8] + [i for i in range(len(cands)) if i != c8]
+            out = orig_answers(which, items, instruction)
+            own[norm(fr)] = set()
+            prep_cfg = V9P_GEN if (is_v9p and lean_cfg is None) else lean_cfg      # v9p: V9P_GEN; v9gp, v9gq: V7_LEAN["v9g"]
+            return [gen9p[n] for n, _ in named]
+            return first[best], {"candidates": first, "dev_instructed_success": sc, "chosen_index": best,
+            return out
+            rows = got_f + rows                                 # at the front, so the examples.max cut keeps them
+            s.prep_reread["calls"] += 1
+            s.prep_reread["in"] += s.used["target_tokens_in"] - i0
+            s.prep_reread["out"] += s.used["target_tokens_out"] - o0
+            sc.append(round(sum(1.0 for it in items if s.task.success(it, ans[it["id"]])) / max(len(items), 1), 4))
+            scores.append(_scored[c])
+            scores.append(score(s._original_answers("dev_instructed|sub", sub, c), sub))
+            seen.add(key(q))
+            seen.add(norm(c))
+            seen.add(norm(c))
+            t_prep = time.time()
+            t_prep = time.time() - t_prep
+            table[nm] = [share(items, after(c8), fn) if ci == c8 else None for ci in range(len(cands))]
+            table[nm] = [share(items, after(ci), fn) for ci in range(len(cands))]
+            teach, use, ctrl, i7 = v7_prepare(s, W, rule, prep_cfg, v8=is_v8, v9=is_v9, v9n=is_v9n, v9p=is_v9p, v9q=is_v9q)
+            toks = lm.generate([lm.prompt_ids((template or GEN_PARA).format(rule=rule, k=k))], 900)[0]
+            try:
+            var.append((q, fr))
+          "first_stage_best": max(scores) if scores else None, "items_scored": len(sub)}
+        """v9p: the blocks made in the one call above; otherwise (every other arm, or a block not made there) the call as
+        # (task_id, which, instruction) is already in s.m.cache, adds the call's increase of s.used to s.prep_reread;
+        # 12-03 (independent verifier; RECORD ONLY, nothing it returns or counts changes): Session._original_answers adds a
+        # arms include those re-reads. The wrapper below calls the original method unchanged and, when the key
+        # cached entry's target tokens to s.used again on every hit, and pick_instruction / pick_teacher9's normalizer table /
+        # run_session writes it as detail["timing_prepare"]["tokens_reread"] / ["reread_calls"] so the analysis can
+        # subset_answers re-read the same cached answers several times, so cost.target_tokens_* (and target_flops) of these
+        # subtract it. models.cache is cleared after every session (main), so every hit is a re-read within this session;
+        # the only call before the wrapper is Session()'s base_dev, the session's first answers (always a miss). The
+        # the optimisation cuts; v9gp: v9g + the preparation cuts; v9gq: v9gp + the cuts of the comment above PICK_SUBSET)
+        # v7_auto (v7l, v7x: with the cuts; v8: + a, b; v9: + h, i; v9n: + A, B; v9p: v9 + the preparation cuts; v9g*: v9 +
+        # wrapper is an instance attribute, so Session's own self._original_answers calls go through it too.
+        after = lambda ci: subset_answers(s, cands[ci], sub["n"])                  # cached by pick_instruction_subset
+        allx = gen_lines7(s, prompts + [blocks[n] for n in names], gmax)
+        before, with the same prompts in the same order"""
+        blocks = {}
+        cands.append(c)
+        cho, rec = pick_instruction(s, rule, template, k, extra, _scored=dict(zip(first, sc)))
+        def counted_answers(which, items, instruction):
+        else:
+        else:                                                   # v9p 2: write_edit's teacher (cfg None or mode after)
+        es = {"threshold": early, "first_stage_candidates": len(first), "first_stage_best": max(sc) if sc else None}
+        es["rewrites_skipped"] = False
+        ex = s._check_examples(list(use))                       # the questions exactly as write_edit will train on them
+        exs4 = "\n".join(f"- {p}" for p in tg[:4])
+        first, seen = [], set()
+        for c in first:
+        for c in lines:                                         # a rewrite is never index 0: the length cap applies
+        for ci in order:
+        for fr in frames:
+        for i, c in enumerate([rule] + list(extra)):          # the same order and checks as below, so the indices agree
+        for key in LEAN_OPT_KEYS:                               # v9g: only the arms whose lean config has them
+        for line in text.splitlines():
+        form_skip = bool(subj_q)            # the same function on the same prompts)
+        fr = t[k_:].strip() if k_ >= 0 else ""
+        gmax = max(L["gen_max"], L["aux_gen_max"])
+        gp = [("stem", GEN_STEM.format(ex=exs, subj=subj, n=L["n_same_ask"]))]
+        gp.append(("prefix", GEN_PREFIX.format(subj=subj, n=L["n_same_ask"])))
+        if "one_call" in info:
+        if _scored is not None and c in _scored:                  # v9p: scored by the first stage above
+        if gen9p is not None and all(n in gen9p for n, _ in named):
+        if norm(c) in seen or (i > 0 and len(lm.prompt_ids(c)) > PARA_MAX_TOKENS):
+        if norm(fr) not in own:
+        if not fr:
+        if not subj_q:
+        if q in okq and key(q) not in seen:
+        if sc and max(sc) >= early:
+        if spec["arm"].startswith(("v7_", "v7l_", "v7x_", "v8_", "v8x_", "v9_", "v9x_", "v9n_", "v9nm_", "v9nm2_", "v9nm3_", "v9nm4_", "v9nm5_", "v9nd5_", "v9nk_", "v9p_") + V9G_ARMS):
+        if store is None:
+        if sub:                                      # v9gq 1: the chosen candidate only (None = not scored on all items);
+        if subj0 and v8:
+        if subj0 and v9:
+        if subj0 or V9P_SAME_ALWAYS:                            # with a subject b or b' always reads it; without, only b may
+        if v9q:                                                 # v9gq 2: the dev target prompts' frames after a sentence
+        info["form_block"] = "skipped: one-subject rule"
+        info["generation"].update({"n_ask": 0 if form_skip else L["n_ask"], "dev_prompts_shown": 0 if form_skip else min(3, len(tg))})
+        info["one_call"] = {"blocks": ["form", "controls"] + (["nearby"] if nshown else []) + names, "gen_max": gmax,
+        info["one_call"]["unused"] = sorted(set(gen9p) - gen9p_used)
+        info["one_call"]["used"] = sorted(gen9p_used)
+        info["v9gq"] = {"teacher_on_subset": sb is not None,
+        items = s.dev[s.task.target_group]
+        k_ = t.lower().find(sl)
+        keep_near = [r[0] for r in contrast7(s, teach, [q for q in near if key(q) not in used], keep=False)
+        lines = [[]] + list(lines)
+        lines = gen_lines7(s, prompts, L["gen_max"])                                                          # e
+        lines, gen9p = allx[:len(prompts)], dict(zip(names, allx[len(prompts):]))
+        names = [n.strip().strip('."\'*') for n in pre_or_gen([("others", GEN_OTHERS.format(subj=subj, n=L["near_max"]))], L["aux_gen_max"])[0]]
+        names = list(blocks)
+        orig_answers = s._original_answers
+        out.update(s._original_answers("dev_instructed|rest", items[n:], c))
+        outl = pre_or_gen(gp, L["aux_gen_max"])
+        own[norm(fr)].add(norm(t[:k_]))
+        prompts = prompts[1:]
+        rec["early_stop"] = es
+        rec["normalizer_scored_candidates"] = [c8]
+        return "v9p"
+        return _contrast7(s, teach, qs, keep)
+        return _contrast7(s, teach, qs, keep)
+        return arm.split("_")[0]
+        return cho, rec
+        return gen_lines7(s, [p for _, p in named], gen_max)
+        return pick_instruction_subset(s, rule, template, k, extra, subset)
+        return rec
+        return rec
+        return {"reused": False, "why": f"examples refused: {type(e).__name__}: {e}"[:300]}, None
+        return {"reused": False, "why": f"{len(miss)} of {len(ex)} training questions have no contrast teacher answer",
+        s = W.Session(models, tcfg, task, spec["seed"], budget, log=log)
+        s = W.Session(models, tcfg, task, spec["seed"], budget, log=log, disk_cache_dir=V9P_CACHE_DIR)   # v9p 1 (opt_neg)
+        s.__dict__.pop("_original_answers", None)               # the wrapper ends with the session
+        s._original_answers = counted_answers
+        s.prep_reread = {"calls": 0, "in": 0, "out": 0}
+        s.prep_timing = {"teacher_choice_s": 0.0, "generation_s": 0.0, "generation_calls": 0, "generation_prompts": 0,
+        s.v9p_teacher_store = {}                                # v9p 2 (contrast7)
+        same = pre_or_gen([("same", GEN_SAME.format(ex="\n".join(f"- {p}" for p in tg[:4]), n=L["n_same_ask"]))], L["aux_gen_max"])[0]
+        sb, n_items = ti.get("subset"), ti.get("n_dev_target_items")
+        sc = []
+        seen.add(norm(c))
+        subj0 = rule_subject(sentence, tg, [it["prompt"] for g in s.task.control_groups for it in s.dev.get(g, [])])
+        subj_q = rule_subject(sentence, tg, [it["prompt"] for g in s.task.control_groups for it in s.dev.get(g, [])])
+        t_sess = time.time()
+        t_sess = time.time() - t_sess
+        text = lm.decode(toks)
+        ti = info["teacher_instruction"]
+        tm["contrast_calls"] += 1
+        tm["contrast_questions"] += len(qs)
+        tm["contrast_s"] = round(tm["contrast_s"] + time.time() - t0, 2)
+        tm["generation_calls"] += 1
+        tm["generation_prompts"] += len(prompts)
+        tm["generation_s"] = round(tm["generation_s"] + time.time() - t0, 2)
+        tm["teacher_choice_s"] = round(time.time() - t_tc, 2)
+        tm["teacher_instruction_s"] = round(time.time() - t_tc, 2)
+        tpr = detail.setdefault("timing_prepare", {})           # setdefault: a session that failed in the preparation has none yet
+        tpr["reread_calls"] = s.prep_reread["calls"]
+        tpr["tokens_reread"] = [s.prep_reread["in"], s.prep_reread["out"]]   # already inside tin, tout
+        with lm.original():
+    """E8: (chosen instruction, info). Candidates: the rule, then the original model's numbered rewrites.
+    """v9gq 1 (the comment above PICK_SUBSET): pick_instruction scored on the first n dev target items only. The rule and
+    """v9gq 2 (the comment above PICK_SUBSET): training rows in the dev target prompts' own sentence frame. A frame is a dev
+    """v9gq: instruction c's answers on ALL dev target items, as two cached parts: the first n items ("dev_instructed|sub",
+    """v9p 2: the teacher answers contrast7 made for the training questions `use`, put into write_edit's cache under the key
+    "dev_instructed", so the two caches never mix."""
+    _opt_data reads (Session.prefill_teacher). Returns (record, (key, cached list) or None); None = nothing put in, and
+    above PICK_SUBSET); with `subset` or fewer the lines below run exactly as for v9gp (early, the full dev targets)."""
+    answers' tokens are not recorded twice.
+    best = max(range(len(cands)), key=lambda i: (scores[i], -i))
+    by itself within CONTRAST_MAX tokens. keep (v9p only, ignored by every other arm): keep the teacher answers made here
+    cands, seen = [], set()
+    cr = contrast7(s, teach, [q for q, _ in var])
+    def pre_or_gen(named, gen_max):
+    early (v9p only; None = as before): the rule and the fixed frames `extra` (v8's FIXED_TEACH, v9's arrow frame) are
+    else:
+    else:
+    es = {"threshold": REWRITE_BELOW, "first_stage_candidates": len(cands),
+    es["rewrites_skipped"] = bool(scores) and max(scores) >= REWRITE_BELOW
+    except Exception as e:                                      # write_edit refuses them too (recorded there)
+    finally:
+    for i, c in enumerate([rule] + list(extra)):              # pick_instruction's order and checks, so the indices agree
+    for j in range(len(pres)):
+    for q, fr in made:
+    for t in tg:
+    for write_edit (False for a contrast whose questions never become training questions: d's nearby messages)."""
+    form_skip = False
+    frames, own = [], {}
+    full score therefore generates only the rest (the design's 4 x 12 + 22). Neither key is the full pick's
+    gen9p, gen9p_used = None, set()        # (not "pre": v8 b' below uses that name for the dev prompts' leading sentences)
+    head = lambda t: " ".join(norm(t).split()[:4])
+    if arm.startswith("v9p_"):
+    if arm.startswith(V9G_ARMS):
+    if early is not None:
+    if form_skip:                           # v9gq 2: no form-bound request (lines[0] is put back empty after the call)
+    if form_skip:                           # v9gq 2: the form questions are none, so contrast7(pos) below returns at once
+    if gen9p is not None:                                       # v9p 4: which blocks of the one call were read
+    if is_v9p:
+    if is_v9p:                                                  # record only (the wrapper above): cost below is unchanged
+    if len(items) > n:
+    if miss:
+    if not es["rewrites_skipped"]:
+    if not frames or not pres:
+    if not var:
+    if sub:
+    if sub:
+    if subset is not None and len(s.dev[s.task.target_group]) > subset:
+    if tm is None:
+    if tm is not None:
+    if tm is not None:
+    if v9p:                                                   # v9p 4: the later blocks join this call (the subject first)
+    if v9q and tm is not None:                                  # v9gq: the instruction pick's share of teacher_choice_s
+    if v9q:                                                     # v9gq: which cuts fired, and the teacher choice's size
+    if v9q:                                 # v9gq 2: the subject read before the request list (v9p 4 reads it again below:
+    if v9q:                                 # v9gq: the form-bound request asked for (0 = not asked) and its size
+    in `pres` order, the frames interleaved, at most FRAME_MAX made. Kept by v8 b''s checks: prefilter (dev copies, held-out
+    is_v9p = spec["arm"].startswith(V9P_ARMS)                  # v9p_auto, v9gp_auto: the preparation cuts (comment above V9P_GEN)
+    it has in a dev prompt (that would be the dev prompt itself). Deterministic: frames in dev order, each frame's prefixes
+    items = s.dev[s.task.target_group]
+    items = s.dev[s.task.target_group]
+    items, length), contrast7 (the teacher changes the answer), and the teacher answer starting (first four words) as the
+    kept = [c for c, (_, fr) in zip(cr, var) if c[3] and head(c[2]) == head(ref[fr][2])]
+    key, val = s.prefill_teacher(teach, ex, [store[q][0] for q in ex], min(store[q][1] for q in ex))
+    lines, text = [], ""
+    lm = s.m.lm
+    made = []
+    miss = [q for q in ex if q not in store]
+    okq, pff = prefilter(s, W, [q for q, _ in made])
+    okq, var, seen = set(okq), [], set(have)
+    on the same n items only when the best first-stage score is under REWRITE_BELOW. The chosen candidate (the same
+    one-subject fact rule (the comment above V9N_TRAIN); the held-out real neighbours are left in s.v9n_hold.
+    out = dict(s._original_answers("dev_instructed|sub", items[:n], c))
+    prompt). Returns the record, with "rows" (contrast7 rows, for the caller to pop and use)."""
+    ps = {fr: [p for p in pres if norm(p) not in own[norm(fr)]] for fr in frames}
+    rec = {"frames": len(frames), "prefixes": len(pres), "made": 0, "asked": 0, "added": 0, "rows": []}
+    rec.update({"added": len(kept), "rows": kept, "reference_head": [ref[fr][2][:100] for fr in frames],
+    rec.update({"made": len(made), "prefilter": pff, "asked": len(var)})
+    ref = {r[0]: r for r in contrast7(s, teach, frames, keep=False)}    # the bare frames' teacher answers (reference only)
+    return cands[best], {"candidates": cands, "dev_instructed_success": scores, "chosen_index": best,
+    return out
+    return rec
+    return {"reused": None, "n_questions": len(ex), "teacher_answers_kept": len(store)}, (key, val)
+    score = lambda ans, its: round(sum(1.0 for it in its if s.task.success(it, ans[it["id"]])) / max(len(its), 1), 4)
+    scored (info["early_stop"]); otherwise the full pick below runs with those scores reused (_scored), so the cached
+    scored on the dev target items first; when the best of them reaches `early`, the rewrites are neither generated nor
+    scores = [score(s._original_answers("dev_instructed|sub", sub, c), sub) for c in cands]
+    scores[best] = score(subset_answers(s, cands[best], n), items)
+    sl = subj.lower()
+    store = getattr(s, "v9p_teacher_store", None) if keep else None   # None = every arm but v9p: the lines as before
+    store = getattr(s, "v9p_teacher_store", None) or {}
+    sub = items[:n]
+    sub = pick.get("subset")                         # v9gq 1: only the chosen candidate has answers on all items
+    sub_scores = list(scores)
+    subset (v9gq only; None = as before): with more dev target items than `subset`, pick_instruction_subset (the comment
+    t0 = time.time()
+    t0 = time.time()
+    t_tc = time.time()
+    takes its place in dev_instructed_success (pick_teacher9 reads it); the other places hold n-item scores."""
+    target prompt from the subject to its end ("Boniface III is a"); it is put after an unrelated sentence of `pres` (v8 b':
+    teach, info["teacher_instruction"] = pick_instruction(s, sentence, GEN_PARA7, L["k_para"], extra,
+    teacher's answer to the bare frame; the bare frame is only that reference (never a training question; it may be a dev
+    the dev prompts' leading sentences, then the original model's sentences on other topics), never after a leading sentence
+    the fixed frames first; the rewrites are generated (the same prompt, cap and parsing as pick_instruction) and scored
+    the one generation call (the v9p comment above V9P_GEN).
+    tie rule: the higher score, then the earlier candidate) is then scored on every dev target item, and that full score
+    tm = getattr(s, "prep_timing", None)                        # v9p only: timing_prepare
+    tm = getattr(s, "prep_timing", None)                        # v9p only: timing_prepare (None for every other arm)
+    tm = getattr(s, "prep_timing", None)                        # v9p only: timing_prepare (None for every other arm)
+    try:
+    try:
+    v9p (with v8 and v9; V9P_ARMS: v9p_auto with V9P_GEN, v9gp_auto with V7_LEAN["v9g"]): the teacher-choice early stop and
+    v9q (v9gq_auto only, with v8, v9 and v9p): the two cuts of the comment above PICK_SUBSET."""
+    what pick_instruction_subset scores every candidate on) and the rest ("dev_instructed|rest"). The chosen candidate's
+    write_edit makes the answers itself as in v9 (the record says why)."""
+#      PICK_SUBSET dev targets or fewer (CounterFact: 2) runs v9gp's lines.
+#      above DISK_CACHE_VERSION); the directory carries the cache version, so entries of older code are never read;
+#      and the rewrites' scoring are skipped (pick_instruction early);
+#      b' always reads it): LM.generate batches only prompts of the same token length, so a block in the call costs its own
+#      chosen candidate is scored on all items (pick_instruction_subset), and pick_teacher9's normalizer table reads only
+#      complete questions, test 0.0). Other rules ask for V9Q_N_ASK form-bound questions (v9gp: 32).
+#      conditional; 32 form-bound questions asked (V7_FULL: 64). GEN_SAME joins only when the rule has a subject (then b or
+#      first 12; the rewrites are generated and scored on the same 12 only when the best is under REWRITE_BELOW; only the
+#      frame), at most FRAME_MAX (P103: the test prompt "<sentence>. Pierre Lescure spoke the langu..." against 82
+#      from a disk cache (write_tool.disk_cache_path; V9P_CACHE_DIR) instead of recomputed in every session. v9p1 (12-02,
+#      generation time, and without a subject GEN_SAME is read only when b fires (V9P_SAME_ALWAYS = True joins it always).
+#      hit still counts the entry's target tokens in the session and records tokens_not_rerun / seconds_not_rerun, a miss
+#      independent verifier): the task's dev answers (base_dev) are no longer cached (pair-dependent; computed as in v9); a
+#      read before it (rule_subject); each block is read only in the branch that needs it; GEN_BAL and GEN_SAME_FORMS stay
+#      records seconds_cache_save, so the cost can be reported with and without the amortisation (the write_tool comment
+#      rewrites never reached TEACH_GOOD on a format rule in 18 sessions): the rule and the fixed frames are scored on the
+#      sessions its questions naming the subject had median 0, so it gave no training question) and puts, at the front of the
+#      that candidate (all candidates there would regenerate every candidate on all items and undo the cut). A task with
+#      training questions, the dev target prompts' own frames (from the subject to the end, "Boniface III is a") after an
+#      unrelated sentence (the same checks as v8 b': prefilter, contrast7, the teacher answer starting as for the bare
+#   1. teacher choice on the first PICK_SUBSET dev target items (IFEval: 7 candidates x 34 items, 0-2 items apart, the
+#   1. the rule- and pair-independent original-model answers (the pool negatives of write_edit, per session seed) are read
+#   2. a one-subject rule (rule_subject finds a subject) asks for no form-bound block (GEN_FORM: in 106 v9/v9x CounterFact
+#   2. contrast7 makes the teacher answers at write_edit's cap and write_edit reuses them (the v9p comment above _contrast7);
+#   3. teacher choice: the rule and the fixed frames are scored first; at TEACH_GOOD or above the 900-token rewrite generation
+#   4. the later question generations (GEN_SAME, GEN_STEM, GEN_PREFIX, GEN_OTHERS) join the first gen_lines7 call, the subject
+# (2) 16 steps (v9g0: none, the closed form alone; v9g40: 40); (3) the step's negatives in one right-padded batch, the
+# (Session.prefill_teacher, the same answer_target and normalizer steps) and records whether write_edit reused them.
+# (a dict; v9p_auto and v9gp_auto only, V9P_ARMS) contrast7's teacher generation runs at opt.answer_tokens through Session._teacher_tokens (the same
+# (the new arguments default to the old lines):
+# ---- v9gq_auto (12-03, before any v9gq session; design records/results/2026-12-03_준비_절감_설계.md "3. 고른 것과 정확한 변경").
+# ---- v9p_auto (12-02 23:xx, before any v9p session; plan records/results/2026-12-01_2222_1.1_방법론_사전_계획.md "사전 등록: 최우선
+# 16 steps, the warm start, batched negatives, two-stage strengths, the pool rescue under POOL_RESCUE_FAST, v9's teacher
+# CONTRAST_MAX) and again in write_edit's _opt_data (at opt.answer_tokens, for the questions used). With Session.v9p_teacher_store
+# V9P_GEN (V7_FULL with n_ask 32): run_session passes V9P_GEN only to a v9p arm without a lean entry (v9p_auto).
+# answer under its question; the contrast decision still reads only the first CONTRAST_MAX tokens (greedy decoding: the same
+# choice, pick9, control share) plus the v9p preparation cuts that leave what the edit learns from as it is (V9P_ARMS:
+# detail["timing_prepare"] records the stage times (run_session), detail["teacher_reuse"] whether write_edit reused 2.
+# detail["timing_prepare"]["tokens_reread"] = [in, out] / ["reread_calls"] (12-03, record only): the target tokens that
+# detail["v9gq"] records which cuts fired and how many (candidate, item) answers the teacher choice scored.
+# early stop, the one generation call). n_ask is v9g's 32 = v9p's. The question settings are v9g's (V7_LEAN["v9g"]), not
+# edit learns from as it is:
+# gives each layer's down_proj gradient; its top singular pair starts the rank-1 factors of the 12 layers with the largest
+# procedure (teacher choice, pick9, control share) with v9x's cuts, n_ask 32, and the cost cut where the records put the
+# prompt, question + " " + instruction, or the gated / rewrite teacher, which already ran at that cap) and keeps every raw
+# re-reads of cached original answers added to the session's counts (run_session, the wrapper after Session()).
+# rescue under POOL_RESCUE_FAST = 0.5, as v9f (branch daehanwon/1.1-fast d3e8239).
+# same loss; (4) strengths k = 0, 1 first, k = -1, 2 only when the best dev reward of those is under 0.5. The pool edit is a
+# singular value, alpha chosen by forward-only CE on held-out rows; only those layers train (write_tool.warm_start_rank1);
+# the opt_neg disk cache with the v9p1 accounting, contrast7's teacher answers reused by write_edit, the teacher-choice
+# time, in the optimisation and the strength sweep: (1) warm: one backward of the teacher-answer CE over the training rows
+# tokens as a generation cut there). run_session then puts the used questions' answers into _opt_data's cache key
+# tool.yaml, v9's teacher choice, pick9, the pool edit as v9's rescue) with four cuts in the preparation that leave what the
+# v9g "one-gradient warm start" (12-02 23:1x; plan "사전 등록: 최우선 비용 축", design Fable, before any v9g session): v9's
+# v9gp_auto (12-02, branch daehanwon/1.1-v9gp = v9p1 + v9g): v9g exactly (this V7_LEAN["v9g"] entry: its question settings,
+# v9gq = v9gp exactly (V7_LEAN["v9g"], V9P_ARMS, V9G_ARMS) plus two preparation cuts; every other arm runs as before
+# v9p 2 (12-02 23:xx, plan "준비 재사용(v9p)"): v9 makes the teacher answers of the training questions twice, in contrast7 (cut at
+# 비용 축 ... 준비 재사용(v9p)"). Preparation is ~200 s of a v9 edit (32%). v9p = v9 exactly (full steps 200, the strengths of
+LEAN_OPT_KEYS = ("warm", "neg_batched", "strength_two_stage")   # v9g: lean keys copied into the session's tcfg["opt"]
+PICK_SUBSET, REWRITE_BELOW = 12, 0.5
+POOL_RESCUE_FAST = 0.5
+V7_LEAN["v9g"] = dict(V7_LEAN["v9x"], n_ask=32, steps=16, strength_ks=[0, 1, -1, 2],
+V7_LEAN["v9g0"] = dict(V7_LEAN["v9g"], steps=0)
+V7_LEAN["v9g40"] = dict(V7_LEAN["v9g"], steps=40)
+V7_LEAN["v9gp"] = V7_LEAN["v9g"]
+V7_LEAN["v9gq"] = V7_LEAN["v9g"]                                # v9gq_auto: v9gp + two preparation cuts (comment above PICK_SUBSET)
+V9G_ARMS = ("v9g_", "v9g0_", "v9g40_", "v9gp_", "v9gq_")     # v9g's optimisation settings and pool rescue (v9gp, v9gq: + V9P_ARMS)
+V9P_ARMS = ("v9p_", "v9gp_", "v9gq_")                           # the arms with the preparation cuts 1-4 (v9gp, v9gq: on v9g)
+V9P_CACHE_DIR = "/data/daehan/Flexible_WSP/cache/opt_neg_v9p1"    # = write_tool.DISK_CACHE_VERSION
+V9P_GEN = dict(V7_FULL, n_ask=32)
+V9P_SAME_ALWAYS = False
+V9Q_N_ASK, FRAME_MAX = 16, 8
+def _contrast7(s, teach, qs, keep):
+def contrast7(s, teach, qs, keep=True):
+def frame_variants(s, W, teach, tg, subj, pres, have, key):
+def pick_instruction(s, rule, template=None, k=K_PARA, extra=(), early=None, _scored=None, subset=None):
+def pick_instruction_subset(s, rule, template, k, extra, n):
+def subset_answers(s, c, n):
+def v7_prepare(s, W, sentence, lean=None, v8=False, v9=False, v9n=False, v9p=False, v9q=False):
+def v9p_prefill(s, teach, use):
-                a1, a0, _ = s._teacher_tokens(qs, teach, s.cfg["opt"]["answer_tokens"], cfg)
-                if name == "pool" and cands and (lean or (is_v9 and cands[0][2]["dev_reward"] >= POOL_RESCUE)):
-            gp.append(GEN_SAME.format(ex=exs, n=L["n_same_ask"]))
-            is_v9 = is_v9n or spec["arm"].startswith(("v9_", "v9x_"))
-            teach, use, ctrl, i7 = v7_prepare(s, W, rule, lean_cfg, v8=is_v8, v9=is_v9, v9n=is_v9n)
-        a1 = lm.generate([lm.prompt_ids(q, teach) for q in qs], CONTRAST_MAX, batch=32)
-        for ci in [c8] + [i for i in range(len(cands)) if i != c8]:
-        gp = [GEN_STEM.format(ex=exs, subj=subj, n=L["n_same_ask"])]
-        gp.append(GEN_PREFIX.format(subj=subj, n=L["n_same_ask"]))
-        if spec["arm"].startswith(("v7_", "v7l_", "v7x_", "v8_", "v8x_", "v9_", "v9x_", "v9n_", "v9nm_", "v9nm2_", "v9nm3_", "v9nm4_", "v9nm5_", "v9nd5_", "v9nk_")):   # v7_auto (v7l, v7x: with the cuts; v8: + a, b; v9: + h, i; v9n: + A, B)
-        keep_near = [r[0] for r in contrast7(s, teach, [q for q in near if key(q) not in used]) if not r[3]][:L["near_max"]]
-        names = [n.strip().strip('."\'*') for n in gen_lines7(s, [GEN_OTHERS.format(subj=subj, n=L["near_max"])], L["aux_gen_max"])[0]]
-        outl = gen_lines7(s, gp, L["aux_gen_max"])
-        same = gen_lines7(s, [GEN_SAME.format(ex="\n".join(f"- {p}" for p in tg[:4]), n=L["n_same_ask"])], L["aux_gen_max"])[0]
-        table[nm] = [share(items, after(ci), fn) for ci in range(len(cands))]
-    """E8: (chosen instruction, info). Candidates: the rule, then the original model's numbered rewrites."""
-    by itself within CONTRAST_MAX tokens"""
-    lines = gen_lines7(s, prompts, L["gen_max"])                                                              # e
-    one-subject fact rule (the comment above V9N_TRAIN); the held-out real neighbours are left in s.v9n_hold."""
-    s = W.Session(models, tcfg, task, spec["seed"], budget, log=log)
-    teach, info["teacher_instruction"] = pick_instruction(s, sentence, GEN_PARA7, L["k_para"], extra)                       # a
-def contrast7(s, teach, qs):
-def pick_instruction(s, rule, template=None, k=K_PARA, extra=()):
-def v7_prepare(s, W, sentence, lean=None, v8=False, v9=False, v9n=False):
