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
+
+
+
+                                                                   n=V9N_ASK))], L["aux_gen_max"])[0])
+                                                             and c[2]["dev_reward"] >= g9[2]["dev_reward"] - FEW_TOL),
+                                                        c[2]["dev_reward"], c[0] == "generated"))
+                                                      getattr(s, "v9n_noisy_items", None))
+                                                  getattr(s, "v9n_noisy_items", None) or [])
+                                                  subj8, len(s.dev[s.task.target_group]), hold,
+                                        "gate_passed": bool(src in gated and gated[src][1]),
+                                        "v9_would_install": {"edit": g9[0], "k": g9[2]["k"], "dev_reward": g9[2]["dev_reward"]},
+                                        "why": (gate_rec.get(src) or {}).get("why") or (gate_rec.get(src) or {}).get("error")}
+                                     "lam": s.cfg["opt"]["lam"] * min(1.0, s.v9n_n_real / V9N_TRAIN)}
+                             for i, it in enumerate(tg) for j, p in enumerate(lp)][:V9N_NOISY_MAX]
+                            "controls_leading": n_front,
+                            "held_out_dropped_named_in_training": drop, "held_out_for_gate": len(s.v9n_hold)})
+                        "items_head": [it["prompt"][:120] for it in s.v9n_noisy_items[:3]]}
+                        detail["strength_pick"]["after_gate"]["repair"] = repair[1]["k"]
+                        gate_rec, not_applied="no held-out real neighbours" if not hold else "the gate failed on every edit")
+                        gate_rec[name] = {"error": f"{type(e).__name__}: {e}"[:400]}
+                        gated[name] = (gp, gate_rec[name]["passed"])
+                        gp, gate_rec[name] = v9n_gate(s, RA, cands[-1][1], subj8, len(s.dev[s.task.target_group]), hold,
+                        o = s.write_edit(teach, [POSITION], controls=ctrl or None, **kw)
+                        o0 = next(c[1] for c in cands if c[0] == "generated")
+                        repair, rrec = None, {"error": f"{type(e).__name__}: {e}"[:400]}
+                        repair, rrec = v9n_repair(s, RA, W, teach, use, ctrl, o0, gated["generated"][0], gate_rec["generated"],
+                        s.leak_kl = None                        # for this call only (as v9r2 does)
+                        s.leak_kl = {"n": s.v9n_n_real, "batch": s.cfg["opt"]["batch"],                    # v9nm5
+                        s.null_keys = None
+                        s.null_keys = {"n": s.v9n_n_real, "ridge": 1e-3}                                 # v9nk
+                       "gate_passed": bool(grec0B["passed"]), "retention": grec0B["retention"],
+                       "noisy_hits_by_k": grec0B["noisy_hits"]}
+                       + (rec.get("screen_generated2") or {}).get("candidates", 0))
+                    cands.append(("repair", repair[0], repair[1]))
+                    detail.setdefault("v9n", {})["strength_gate"] = dict(
+                    detail["strength_pick"]["after_gate"] = {c[0]: c[2]["k"] for c in gc}
+                    except Exception as e:                      # recorded; round 0 stays
+                    except Exception as e:                      # recorded; this edit keeps v9's pick, not counted as passing
+                    fact=f"{stmt} {old}.", subj=subj, old=old, n=V9N_ASK,
+                    finally:
+                    gated["repair"], gate_rec["repair"] = (repair[1], True), repair[2]
+                    if "strength_pick" in detail:
+                    if is_v9n and getattr(s, "v9n_leak", False) and name == "generated" and getattr(s, "v9n_n_real", 0):
+                    if is_v9n and getattr(s, "v9n_nullk", False) and name == "generated" and getattr(s, "v9n_n_real", 0):
+                    listed="; ".join(names[:24]) or "(none)"))], L["aux_gen_max"])[0])
+                    rrec = {"applies": False, "why_not": "no gated generated edit or no held-out real neighbours"}
+                    src, out, best = "repair", repair[0], repair[1]
+                    try:
+                    try:
+                    try:                                        # so the pool rescue above is decided as in v9)
+                  "n_examples": len(use1), "n_controls": len(ctrl1)}
+                  "noisy_examples_teacher_ok": n_teacher_ok, "noisy_examples_head": extra[:3],
+                "controls_made": len(negs), "controls_prefilter": pfn, "controls_head": negs[:6]})
+                "held_out_items": [{"name": c[0], "source": c[2], "statement": c[1], "original": a[:80]} for c, _, a in hold],
+                "hold_ok": {str(k): v for k, v in hok.items()}, "noisy_ok": {str(k): v for k, v in nok.items()},
+                "kept_for_training": len(train), "held_out": len(hold_items),
+                "noisy_n": len(noisy), "noisy_hits": {str(k): v for k, v in nz.items()},
+                "passed_k": [c["k"] for c in ok], "picked_k": pk["k"], "picked_dev_reward": pk["dev_reward"],
+                "round1_dev_reward": g1["dev_reward"], "round0_dev_reward": g0["dev_reward"],
+                "round1_gate_passed": bool(grec1["passed"]), "taken": bool(take),
+                "round1_summary": o1.get("summary"), "round1_gate": grec1, "seconds": round(time.time() - t0, 1)})
+                "seconds": round(time.time() - t0, 1)}
+                "train": [{"name": c[0], "source": c[2], "statement": c[1], "original": a[:80]} for c, _, a in train],
+                "v9_pick_k": v9["k"], "v9_pick_dev_reward": v9["dev_reward"], "why": why, "answers": answers,
+                # of the best edit's dev reward (a weak pool edit that passes does not beat a working generated edit)
+                # verification fix (12-03 03:1x): gate passing goes first only for an edit whose pick is within FEW_TOL
+                A prefixes (never a dev or test prompt), kept only where the session's own teacher (contrast7: v9's teacher,
+                all round-0 questions
+                and T._cf_norm(r["requested_rewrite"]["target_true"]["str"]) == T._cf_norm(old)]
+                break
+                cands.append((rw["subject"], rw["prompt"].format(rw["subject"]), "dataset"))
+                detail.setdefault("v9n", {})["repair"] = rrec
+                else:
+                g9 = max(cands, key=lambda c: (c[2]["dev_reward"], c[0] == "generated"))
+                gc = [(c[0], c[1], gated[c[0]][0] if c[0] in gated else c[2]) for c in cands]
+                if "generated" in gated and hold:
+                if "strength_pick" in detail:
+                if hold and cands and cands[-1][0] == name:     # v9n B: the strength gate on this edit (cands keep v9's pick,
+                if is_v9n:                                      # v9n without held-out real neighbours: v9's pick (recorded)
+                if r["requested_rewrite"]["relation_id"] == rel
+                if repair is not None and src == "generated":   # v9nm4: the accepted repaired edit replaces round 0
+                kept, B noisy hits) at its B pick is strictly better than round 0's at round 0's B pick
+                passes the B neighbour gate, its dev reward is within FEW_TOL of the installed round 0's, and (B neighbours
+                questions that name the subject (up to V9N_REPAIR_FORMS), behind the model-written unrelated sentences of the
+                raw2 = lm.decode(lm.generate([lm.prompt_ids(GEN_MORE2.format(
+                round 0 at the strength picked on all probes favoured round 1); the repaired edit is taken when a strength
+                src, out, best = max(cands, key=lambda c: (c[2]["dev_reward"], c[0] == "generated"))
+                src, out, best = max(gc, key=lambda c: (bool(c[0] in gated and gated[c[0]][1]
+                the one that makes the training answers) changes the answer and its answer passes the grader, (3) replay =
+                the original model), (2) up to V9N_REPAIR_EXTRA new training questions = the session's own training
+                v9n_rec = detail.setdefault("v9n", {})
+                v9n_rec["installed"] = {"edit": src, "k": best["k"], "dev_reward": best["dev_reward"],
+                v9n_rec["strength_gate"] = gate_rec
+               'must truly have "{old}" as the answer (not a similar thing with a different answer). Use each one\'s full, '
+               'name per line, numbered 1 to {n}, with nothing else.')
+               'specific encyclopedia name (keep numbers, model names and titles). Do not include {subj}. Write exactly one '
+               'this exact sentence is ALSO true when "{subj}" is replaced by them, so it still ends with "{old}". Every name '
+               f"k {[c['k'] for c in ok]}; most noisy-context target hits {top}/{len(noisy)} at k "
+               f"k {[c['k'] for c in ok]}; pick9 among them")
+               f"{ {c['k']: ret[c['k']] for c in cands} }); v9's pick kept")
+               f"{[c['k'] for c in ok if nz[c['k']] == top]}; pick9 among them")
+               for i, (nm, p, _) in enumerate(cs)]
+              'gardening, music). Do not mention any person, place, company, product or language. Write exactly one '
+              'in this sentence so that it stays true, still ending with "{old}". Do not include {subj}. Write exactly one '
+              'name per line, numbered 1 to {n}, with nothing else.')
+              'sentence per line, numbered 1 to {n}, with nothing else.')
+              and not any(has_words(t, p) for t in texts)][:V9N_NOISY_PREFIXES]
+             '1 to {n}, with nothing else.')
+             'still ending with "{old}". Full, specific encyclopedia names only. Write exactly one name per line, numbered '
+             'things of the same kind as "{subj}", none of them listed above, for which this exact sentence is also true, '
+            # Read 12-03 05:5x: removing neighbour directions after training raised NS but cost PS (relation-context
+            # Session.leak_kl / train_rank1 _leak, ported unchanged from the verified v9r2 d34a410). Read on the first 23
+            # controls), so its pull is weak. With the dedicated draw (4 per step) each of 16 neighbours is in the KL ~50
+            # dedicated draw adds ~50 (v9nm5 comment). Reported with the dataset-neighbour label, as v9n_auto.
+            # directions); constraining during training lets the optimiser find subject-specific keys instead.
+            # evaluation sessions of v9nm2: 18 installed the same strength as v9 and 8 failed the neighbour gate at every
+            # more times. Verification (12-03 05:3x): the dedicated term's total weight is lam whatever the number of
+            # neighbours, so with few neighbours each one would be pulled many times harder (x17 for 4 against x5 for 16);
+            # prompts, no noisy gate, no repair) + v9nm5's dedicated KL on the leading real-neighbour controls (below). v9n_auto
+            # reached NS_test 0.631 vs v9 0.475 (32 sessions); a neighbour control is drawn ~12.5 times in 200 steps, the
+            # separated from "more KL in total" (controls for that: lam x 2 without the dedicated draw; control share 1.0).
+            # space during training (write_tool train_rank1 _nullk; AlphaEdit's null-space projection inside distillation).
+            # strength; a neighbour control is drawn ~12.5 times in the 200 training steps (2 of each 4 negatives from 32
+            # the weight is therefore lam * min(1, n / V9N_TRAIN). Training time rises by an estimated 50-80%. Not yet
+            # v9nd5_auto (12-03 06:3x, independent hourly check's proposal): v9n_auto EXACTLY (dataset neighbours, original name
+            # v9nk_auto (12-03, pre-registered in the plan before any run): v9n_auto EXACTLY + keys held off the real neighbours' activation row
+            # v9nm5_auto (12-03 05:4x): v9nm3 + a dedicated KL on the real-neighbour controls every step (write_tool
+            ans = s._generate(hold + noisy, None, s.cfg["eval"]["dev_batch"])
+            else:
+            ex["duplicate"] += 1
+            ex["equal_to_an_item_subject"] += 1
+            ex["equal_to_the_old_object"] += 1
+            ex["names_or_named_by_an_item_subject_or_in_an_item_prompt"] += 1
+            for i, ((nm, p, _), _, _) in enumerate(train)]
+            gated, gate_rec = {}, {}
+            gen2 = [(n, stmt.replace(subj, n), "generated2") for n in names2 if 2 <= len(n) <= 60 and admit(n)]
+            hold = getattr(s, "v9n_hold", None) if is_v9n else None   # v9n B (None or empty: v9's pick, unchanged)
+            if gated:                                           # v9n B: a gate-passing pick first, then v9's order
+            if is_v9n and getattr(s, "v9n_repair", False):
+            if len(cands) >= V9N_SCREEN_DATA:
+            if rw["prompt"].count("{}") == 1 and admit(rw["subject"]):
+            is_v9 = is_v9n or spec["arm"].startswith(("v9_", "v9x_", "v9p_") + V9G_ARMS)
+            is_v9n = spec["arm"].startswith(("v9n_", "v9nm_", "v9nm2_", "v9nm3_", "v9nm4_", "v9nm5_", "v9nd5_", "v9nk_"))  # v9n_auto: v9_auto's settings (V7_FULL) and lines, plus A and B
+            k3, rec["screen_generated2"] = screen(gen2, "gen2")
+            kept += k3
+            lines2 = [ln for ln in raw2.splitlines() if NUM_PREFIX.match(ln)] or raw2.splitlines()
+            n_front += 1
+            names2 = [NUM_PREFIX.sub("", ln).strip().strip('."\'*').strip() for ln in lines2]
+            raw = lm.decode(lm.generate([lm.prompt_ids(tmpl.format(fact=f"{stmt} {old}.", subj=subj, old=old,
+            rawp = lm.decode(lm.generate([lm.prompt_ids(GEN_NOISY.format(n=V9N_NOISY_ASK))], L["aux_gen_max"])[0])
+            rec["screen_generated2"].update({"lines": len(lines2), "raw_head": raw2[:300]})
+            repair = None                                       # v9nm4: one repair round on the gated generated edit
+            return False
+            return False
+            return False
+            return False
+            rw = recs[i]
+            s._ev_weights(s.stack)
+            s.v9n_data = spec["arm"].startswith(("v9n_", "v9nd5_", "v9nk_"))   # v9nm_auto (primary, 12-03 03:1x): model-listed names only
+            s.v9n_leak = spec["arm"].startswith(("v9nm5_", "v9nd5_"))
+            s.v9n_noisy = spec["arm"].startswith(("v9nm3_", "v9nm4_", "v9nm5_"))   # v9nm3_auto (12-03 04:5x): v9nm2 + noisy-context strength gate
+            s.v9n_noisy_items, s.v9n_noisy_prefixes, s.v9n_n_real = [], [], 0
+            s.v9n_nullk = spec["arm"].startswith("v9nk_")
+            s.v9n_prompt2 = spec["arm"].startswith(("v9nm2_", "v9nm3_", "v9nm4_", "v9nm5_"))   # v9nm2_auto (12-03 03:5x): GEN_SHARED2 + one more round
+            s.v9n_repair = spec["arm"].startswith("v9nm4_")     # v9nm4_auto (12-03 05:2x): v9nm3 + one repair round (v9n_repair)
+            teach, use, ctrl, i7 = v7_prepare(s, W, rule, prep_cfg, v8=is_v8, v9=is_v9, v9n=is_v9n, v9p=is_v9p, v9q=is_v9q)
+            with lm.original():
+          "equal_to_the_old_object": 0}
+        # the optimisation cuts; v9gp: v9g + the preparation cuts; v9gq: v9gp + the cuts of the comment above PICK_SUBSET)
+        # v7_auto (v7l, v7x: with the cuts; v8: + a, b; v9: + h, i; v9n: + A, B; v9p: v9 + the preparation cuts; v9g*: v9 +
+        ans = s._original_answers(f"v9n_screen|{tag}", its, None) if its else {}
+        answers[str(c["k"])] = [ans[it["id"]][:60] for it in hold]
+        cand = [f"{p} {q}" for p in list(getattr(s, "v9n_noisy_prefixes", []))[0::2] for q in forms]
+        cand = [q for q in prefilter(s, W, cand)[0] if len(q.strip()) <= ec["max_chars"]][:V9N_REPAIR_EXTRA]
+        cs = [c for c in cs if c[1] in ok]
+        drop = [it["subject"] for it in s.v9n_hold if any(has_words(t, it["subject"]) for t in use + ctrl)]
+        extra = [r[0] for r in rows if r[3] and s.task.success(dict(tg0, id="v9n_repair", prompt=r[0]), r[2])]
+        finally:
+        for i in rng.permutation(len(recs)).tolist():
+        forms = [q for q in use if subj and subj in q][:V9N_REPAIR_FORMS]
+        gen = [(n, stmt.replace(subj, n), "generated") for n in names if 2 <= len(n) <= 60 and admit(n)]
+        hok[c["k"]] = [bool(s.task.success(it, ans[it["id"]])) for it in hold]
+        if T.cf_subject_is_true(name, old):                      # cf_has cannot grade it (tasks.cf_subject_is_true)
+        if any(has_words(name, x) or has_words(x, name) for x in subs) or any(has_words(t, name) for t in texts):
+        if n in subs:
+        if not n or n in seen:
+        if p2 and len(kept) < V9N_MORE_BELOW:                   # v9nm2: one more round, names not listed yet
+        if spec["arm"].startswith(("v7_", "v7l_", "v7x_", "v8_", "v8x_", "v9_", "v9x_", "v9n_", "v9nm_", "v9nm2_", "v9nm3_", "v9nm4_", "v9nm5_", "v9nd5_", "v9nk_", "v9p_") + V9G_ARMS):
+        info["v9n"] = {"applies": False, "why_not": "no training questions" if subj else "no named subject (not a one-subject rule)"}
+        info["v9n"].update({"controls_in_session": sum(1 for q in ctrl if q in rs), "controls_total": len(ctrl),
+        its = [{"id": f"v9n:{tag}:{i}", "prompt": p, "rule": "cf_true", "target_true": old, "target_new": new, "subject": nm}
+        k2, rec["screen_generated"] = screen(gen, "gen")
+        kept += k2
+        kept = [(c, it, ans[it["id"]]) for c, it in zip(cs, its) if task.success(it, ans[it["id"]])]
+        lines = [ln for ln in raw.splitlines() if NUM_PREFIX.match(ln)] or raw.splitlines()
+        lm = s.m.lm
+        lm = s.m.lm                                             # (not gen_lines7: parse_lines drops lines under 8 characters,
+        lp = [NUM_PREFIX.sub("", ln).strip() for ln in rawp.splitlines() if NUM_PREFIX.match(ln)]
+        lp = [p for p in lp if 20 <= len(p) <= 160 and not any(has_words(p, x) or has_words(x, p) for x in subs)
+        n = T._cf_norm(name)
+        n_front = 0                                             # the real neighbours lead the controls (the loop above)
+        n_made = len(cand)
+        n_rec = len(recs)
+        n_teacher_ok = len(extra)
+        names = [NUM_PREFIX.sub("", ln).strip().strip('."\'*').strip() for ln in lines]
+        nok[c["k"]] = [bool(s.task.success(it, ans[it["id"]])) for it in noisy]
+        ok = set(prefilter(s, W, [p for _, p, _ in cs])[0])     # never a dev or test item's text (question_key), not too long
+        p2 = bool(getattr(s, "v9n_prompt2", False))             # and many names are shorter: "Xenix", "Pius X")
+        pk = pick9([c for c in ok if nz[c["k"]] == top], RA, subj, n_targets)
+        pk = pick9(ok, RA, subj, n_targets)
+        pk = v9
+        real, s.v9n_hold, info["v9n"] = v9n_real(s, W, subj, use, used, L)
+        rec["noisy"] = {"prefixes": lp, "n_items": len(s.v9n_noisy_items), "raw_head": rawp[:240],
+        rec["screen_generated"].update({"lines": len(lines), "raw_head": raw[:300], "prompt": "GEN_SHARED2" if p2 else "GEN_SHARED"})
+        recs = [r["requested_rewrite"] for r in T.cf_records("development")
+        ret[c["k"]], nz[c["k"]] = sum(hok[c["k"]]), sum(nok[c["k"]])
+        return "v9n"
+        return "v9nd5"
+        return "v9nk"
+        return "v9nm"
+        return "v9nm2"
+        return "v9nm3"
+        return "v9nm4"
+        return "v9nm5"
+        return None
+        return None
+        return None, dict(rec, applies=False, why_not=f"fewer than {V9N_REPAIR_MIN_HOLD} held-out neighbours")
+        return None, dict(rec, skipped="noisy targets failed but no noisy training question passed the teacher check")
+        return None, dict(rec, skipped="nothing failed on the A probes")
+        return True
+        return [], [], {"applies": False, "why_not": "not a fact rule (the dev targets are not CounterFact fact targets)"}
+        return kept, {"candidates": len(cs), "passed": len(kept)}
+        rows = contrast7(s, teach, cand)
+        rs = set(real)
+        s._ev_weights(s.stack + [{"edit_id": eid, "edits": edits, "scale": 2.0 ** c["k"], "k": c["k"]}])
+        s.v9n_hold = []
+        s.v9n_hold = [it for it in s.v9n_hold if it["subject"] not in drop]
+        s.v9n_n_real = n_front                                  # v9nm5: the block train_rank1's dedicated KL draws from
+        s.v9n_noisy_items = [dict(it, id=f"v9n_noisy:{j}:{i}", prompt=f"{p} {it['prompt']}")
+        s.v9n_noisy_prefixes = list(lp)
+        seen.add(n)
+        tg = s.dev[task.target_group]
+        tg0 = s.dev[s.task.target_group][0]
+        tmpl = GEN_SHARED2 if p2 else GEN_SHARED
+        top = max(nz[c["k"]] for c in ok)
+        try:
+        while n_front < len(ctrl) and ctrl[n_front] in rs:
+        why = (f"no strength retains {need}/{n} with dev >= v9 pick's - {FEW_TOL} (retention "
+        why = (f"strengths retaining >= {need}/{n} with dev >= v9 pick's {v9['dev_reward']:.3f} - {FEW_TOL}: "
+        why = (f"strengths retaining >= {need}/{n} with dev >= v9 pick's {v9['dev_reward']:.3f} - {FEW_TOL}: "
+        with lm.original():
+        with lm.original():
+      accept    BOTH rounds are gated on B only, the same way (verification 12-03 05:3x: comparing round 1 picked on B with
+      collect   leaked = A neighbours whose answer no longer passes the grader at g0; failed = A noisy-context targets missed
+      fix       one more write_edit from scratch with (1) the leaked neighbours' statements in FRONT of the controls (KL to
+    """v9n A (the comment above V9N_TRAIN): -> (control questions, held-out items for B, record)"""
+    """v9n B (the comment above V9N_TRAIN): -> (strength candidate of edit o to install, record). Every strength of the
+    """v9n: (old object, new object) when every dev target item is a CounterFact fact target ("cf_target") with one and the
+    """v9n: the phrase occurs in the text as a whole word sequence (both case-folded and NFKC-normalised, tasks._cf_norm)"""
+    """v9nm4 (12-03 05:2x; theo's loop "collect the failure points, fix them in one go, replay what works", with the probes
+    # of v9's own pick), so retention cannot rise just because the edit is too weak to act; none passing -> v9's pick
+    # verification fix (12-03 03:1x): a passing strength must also keep the edit working on dev (dev reward within FEW_TOL
+    B items share every prefix with the new training questions).
+    Nothing from the test half is read."""
+    PREFIX (A = even prefix index, B = odd), and the repair's new training questions use only the A prefixes, so no B probe
+    Round 0 = the generated edit o0 at its gated strength g0 (rec0 = its v9n_gate record over ALL held-out neighbours and
+    b0 = (grec0B["retention"][k0B], grec0B["noisy_hits"][k0B])
+    b1 = (grec1["retention"][k1], grec1["noisy_hits"][k1])
+    cands, n_rec = [], 0
+    ctrl1 = ([it["prompt"] for it in leaked] + list(ctrl or []))[:W.CONTROLS_MAX]
+    def admit(name):
+    def screen(cs, tag):                                        # [(name, prompt, source)] -> [(cand, item, original answer)]
+    ec = s.cfg["opt"]["examples"]
+    edits = s.pending[eid]["edits"]
+    eid, cands = o["edit_id"], o["candidates"]
+    elif ok:
+    elif v9n:
+    else:
+    entry (v7l, v7x: fewer messages asked and fewer rewrites) or None (v7: V7_FULL). v9n (with v9): fixes A and B for a
+    ex = {"duplicate": 0, "equal_to_an_item_subject": 0, "names_or_named_by_an_item_subject_or_in_an_item_prompt": 0,
+    extra, n_made, n_teacher_ok = [], 0, 0
+    failed = [it for it in nA if not okn[it["id"]]]
+    for c in cands:
+    for q in real + (swap + keep_near + spill[:L["near_max"]] + neg if swap else spill[:L["near_max"]] + keep_near + neg):             # f: the spilled first (v9n A: the real neighbours before all)
+    forms = [q for q in use if subj in q]
+    fr = fact_rule(s)
+    g0B, grec0B = v9n_gate(s, RA, o0, subj, n_targets, hB, nB)  # round 0 picked on B exactly as round 1 will be
+    g1, grec1 = v9n_gate(s, RA, o1, subj, n_targets, hB, nB)
+    hA, hB = hold[0::2], hold[1::2]
+    hold, train = kept[:n_hold], kept[n_hold:n_hold + V9N_TRAIN]
+    hold_items = [dict(it, id=f"v9n_hold:{i}") for i, (_, it, _) in enumerate(hold)]
+    if arm.startswith("v9n_"):
+    if arm.startswith("v9nd5_"):
+    if arm.startswith("v9nk_"):
+    if arm.startswith("v9nm2_"):
+    if arm.startswith("v9nm3_"):
+    if arm.startswith("v9nm4_"):
+    if arm.startswith("v9nm5_"):
+    if arm.startswith("v9nm_"):
+    if failed:
+    if getattr(s, "v9n_noisy", False):                          # v9nm3: noisy-context dev targets for the strength gate
+    if len(hold) < V9N_REPAIR_MIN_HOLD:
+    if len(kept) < V9N_TRAIN + V9N_HOLD:                        # top up: names the original model lists
+    if len(pairs) != 1:
+    if not fr:
+    if not its or any(it.get("rule") != "cf_target" for it in its):
+    if not leaked and not extra:
+    if not leaked and not failed:
+    if ok and noisy:                                            # v9nm3: among passing strengths, the most noisy-context hits
+    if task.source == "counterfact" and rel and rec["dataset_records_used"]:   # development records, same relation and old object
+    if v9n and (info.get("v9n") or {}).get("applies"):                                                   # v9n B: never trained on
+    if v9n and subj and use:                                                                             # v9n A
+    items = [it for d in (s.dev, s.test) for g in task.groups for it in d[g]]
+    its = s.dev[s.task.target_group]
+    k0 = str(g0["k"])
+    k0B = str(g0B["k"])
+    k1 = str(g1["k"])
+    kept = [kept[i] for i in rng.permutation(len(kept)).tolist()]
+    kept, rec["screen_dataset"] = screen(cands, "data")
+    key = lambda t: W.question_key(t, ec["compare_suffixes"])
+    leaked = [it for it in hA if not okh[it["id"]]]
+    n = len(hold)
+    nA = [it for it in noisy if pidx(it) % 2 == 0]
+    nB = [it for it in noisy if pidx(it) % 2 == 1]
+    n_hold = min(V9N_HOLD, len(kept) // 3)
+    need = (7 * n + 7) // 8                                     # ceil(7n/8): 7 of 8, all of fewer
+    negs = [p if i % 2 == 0 or not forms else forms[(i // 2) % len(forms)].replace(subj, nm)
+    negs = [q for q in negs if key(q) not in used]
+    negs, pfn = prefilter(s, W, negs)
+    noisy = list(noisy or [])
+    noisy-context dev targets). The probes are split in two: A are the probes whose failures are fixed, B only decide whether
+    o1 = s.write_edit(teach, [POSITION], controls=ctrl1 or None, examples=use1)
+    ok = [c for c in cands if ret[c["k"]] >= need and c["dev_reward"] >= v9["dev_reward"] - FEW_TOL]
+    okh = dict(zip([it["id"] for it in hold], rec0["hold_ok"][k0]))
+    okn = dict(zip([it["id"] for it in noisy], rec0["noisy_ok"][k0]))
+    old, new = fr
+    old, new = next(iter(pairs))
+    one-subject fact rule (the comment above V9N_TRAIN); the held-out real neighbours are left in s.v9n_hold.
+    pairs = {(it.get("target_true"), it.get("target_new")) for it in its}
+    pidx = lambda it: int(it["id"].split(":")[1])               # "v9n_noisy:{prefix index}:{target index}"
+    real = []
+    rec = {"applies": True, "k0": g0["k"], "A": {"hold": len(hA), "noisy": len(nA)}, "B": {"hold": len(hB), "noisy": len(nB)}}
+    rec = {"applies": True, "old": old, "new": new, "subject": subj, "statement": stmt, "excluded": ex}
+    rec.update({"leaked": len(leaked), "failed": len(failed)})
+    rec.update({"round1_B": {"hold_kept": b1[0], "noisy_hits": b1[1]}, "round1_k": g1["k"],
+    rec.update({"split_rule": f"shuffled; held out min({V9N_HOLD}, passed // 3), then up to {V9N_TRAIN} for training",
+    rec["dataset_records_used"] = bool(getattr(s, "v9n_data", True))   # v9nm_auto: False (no benchmark-side information)
+    rec["fix"] = {"leaked_controls": [it["prompt"][:100] for it in leaked], "noisy_examples_made": n_made,
+    rec["passed_screen"] = len(kept)
+    rec["round0_B"] = {"hold_kept": b0[0], "noisy_hits": b0[1], "k": g0B["k"], "dev_reward": g0B["dev_reward"],
+    rec["screen_dataset"]["development_records_same_relation_and_old_object"] = n_rec
+    rec["screened"] = (rec["screen_dataset"]["candidates"] + (rec.get("screen_generated") or {}).get("candidates", 0)
+    rec["seconds"] = round(time.time() - t0, 1)
+    rel = (getattr(task, "ep", None) or {}).get("relation_id")
+    ret, answers, nz, hok, nok = {}, {}, {}, {}, {}
+    return ((o1, g1, grec1) if take else None), rec
+    return (old, new) if old and new else None
+    return bool(p) and re.search(r"(?<!\w)" + re.escape(p) + r"(?!\w)", t) is not None
+    return negs, hold_items, rec
+    return pk, {"n": n, "need": need, "retention": {str(k): v for k, v in ret.items()}, "passed": bool(ok),
+    rng = np.random.default_rng(C.stable_int("v9n", task.task_id, s.seed))
+    same target_true / target_new, else None"""
+    seen = set()
+    shares a prefix with anything the repaired edit was trained on (verification 12-03 05:3x: a split by position let the
+    stmt = min([it["prompt"] for it in s.dev[task.target_group] if subj in it["prompt"]], key=len)   # the rewrite prompt
+    subs = {T._cf_norm(it["subject"]) for it in items if it.get("subject")} | {T._cf_norm(subj)}
+    t, p = T._cf_norm(str(text)), T._cf_norm(str(phrase))
+    t0 = time.time()
+    t0 = time.time()
+    t0 = time.time()
+    take = bool(grec1["passed"]) and g1["dev_reward"] >= g0["dev_reward"] - FEW_TOL and b1 > b0
+    task, ec = s.task, s.cfg["opt"]["examples"]
+    texts = [it["prompt"] for it in items]
+    the one generation call (the v9p comment above V9P_GEN).
+    the repaired edit is taken. Held-out neighbours split by position (A even, B odd). Noisy-context items split by their
+    this line found to matter): -> ((edit output, strength pick, gate record) or None, record).
+    use1 = (extra + list(use))[:ec["max"]]
+    v9 = pick9(cands, RA, subj, n_targets)
+    v9p (with v8 and v9; V9P_ARMS: v9p_auto with V9P_GEN, v9gp_auto with V7_LEAN["v9g"]): the teacher-choice early stop and
+    written (not installed) edit answers the held-out real neighbours as dev_eval's trials do; retention = the grader's check."""
+#      CounterFact DEVELOPMENT records (the dataset's train split, which the adapter already reads for its templates and its
+#      answer) is measured, only strengths retaining at least ceil(7n/8) stay, and pick9 picks among them as v9 does. If
+#      are screened in the session's plainest dev target statement with the subject swapped. A candidate whose case-folded
+#      dropped from them); for every strength of every written edit their retention (the grader's check on the edited
+#      edit, a passing pick goes first, then v9's order. The pool rescue itself is decided by v9's (ungated) pick, as in v9.
+#      in FRONT of v9's controls (CONTROLS_MAX still 32): even ones as the screened statement, odd ones as one of the
+#      name equals any dev or test item's subject is dropped, and so is one that names or is named by such a subject or
+#      none passes, pick9 picks among the strengths with the best retention (recorded). Across the generated and the pool
+#      occurs as words in any dev or test prompt (counted). Of the shuffled survivors, up to V9N_HOLD (a third when fewer
+#      rewrite prompt; when fewer than V9N_TRAIN + V9N_HOLD pass, the original model lists more names (GEN_SHARED) and they
+#      session's training questions with the subject swapped for the real name (the forms the edit is trained on).
+#      tasks.cf_true, on the evaluation target with the task's 16-token cap). Candidates come first from the adapter's
+#      test filter; a test episode's own record is never there) of the same relation and old object, each as its own filled
+#      than 24 pass) are held out for B and up to V9N_TRAIN become "do not change" controls (KL to the original model) put
+#   A. real neighbours: subjects of the same relation whose ORIGINAL answer contains the old object (the grader's own check,
+#   B. strength gate: the held-out real neighbours are never trained on (one named in a training question or a control is
+# (Spearman -0.41 over 284 sessions; k >= 2 lost nearly every neighbour) and the dev reward, ~35 controls of which 2-3 are
+# (no person/place/company/language; none naming a dev/test subject or appearing in a dev/test prompt), and among the
+# ---- v9n (12-03, before any v9n session; records/results/2026-12-03_이웃유지_원인분석.md fixes A and B, pre-registered in
+# The strength gate also answers the dev targets behind V9N_NOISY_PREFIXES unrelated sentences the ORIGINAL model writes
+# V9N_MORE_BELOW pass, GEN_MORE2 asks once more for names not listed yet. Still no benchmark-side information.
+# Why: of the 83 failed neighbour answers read by hand, 80% are the new object leaking to OTHER REAL subjects that share the OLD
+# is FALSE (P176 "BMW 5 Series Gran Turismo, produced by BMW": Mercedes-Benz C-Class, Audi A7, ... 0 of 32 passed the
+# neighbours, does not see it (14 of the 21 final-check v8 sessions that lost test neighbours had lost the dev ones too).
+# object (edit Skype: Microsoft -> Apple, then "Xenix, a product developed by" -> "... Apple Computer."); v9's "do not change"
+# of them is a subject the original model answers with the old object; the neighbour loss follows the chosen strength
+# one-subject FACT rule only (rule_subject finds a subject AND every dev target item is a CounterFact fact target, "cf_target",
+# questions name invented people (S: "What is Ivan Petrov's first language?") or things the relation does not fit, so not one
+# records/results/2026-12-01_2222_1.1_방법론_사전_계획.md "12-03 01:48 ... v9n 사전 등록"). v9n_auto = v9_auto plus A and B, for a
+# screen) or bare regnal names (P39 popes: "Leo", "John", ... 4 of 27). GEN_SHARED2 asks for names of the same kind as the
+# strengths that pass the neighbour gate picks the one with the most noisy-context target hits (pick9 among ties).
+# subject, for which the SAME sentence with the SAME ending is true, by their full encyclopedia names; when fewer than
+# targets with CounterFact's unrelated leading sentence; the weakest dev-tolerant strength does not pass that context.
+# v9nm2 (12-03 03:5x, design pairs read directly): GEN_SHARED made the original model list look-alikes for which the sentence
+# v9nm3 (12-03 04:5x): the remaining fact-edit test failures of the v9 line (P159 8:4, P30 10:5, P103 1:1) are all test
+# with one target_true / target_new); every other rule runs v9 line for line (no extra generation, no extra control).
+GEN_MORE2 = ('This sentence is true: "{fact}"\n\nThese names were already listed: {listed}.\nList {n} MORE real, well-known '
+GEN_NOISY = ('Write {n} short, plain sentences about different everyday topics (for example cooking, weather, sports, '
+GEN_SHARED = ('This sentence is true: "{fact}"\n\nWrite {n} other real, well-known names that can take the place of "{subj}" '
+GEN_SHARED2 = ('This sentence is true: "{fact}"\n\nList {n} OTHER real, well-known things of the same kind as "{subj}" for which '
+V9N_MORE_BELOW = 12
+V9N_NOISY_ASK, V9N_NOISY_PREFIXES, V9N_NOISY_MAX = 8, 4, 8
+V9N_REPAIR_MIN_HOLD, V9N_REPAIR_FORMS, V9N_REPAIR_EXTRA = 4, 4, 8
+V9N_SCREEN_DATA, V9N_ASK = 48, 32
+V9N_TRAIN, V9N_HOLD = 16, 8
+def fact_rule(s):
+def has_words(text, phrase):
+def v7_prepare(s, W, sentence, lean=None, v8=False, v9=False, v9n=False, v9p=False, v9q=False):
+def v9n_gate(s, RA, o, subj, n_targets, hold, noisy=None):
+def v9n_real(s, W, subj, use, used, L):
+def v9n_repair(s, RA, W, teach, use, ctrl, o0, g0, rec0, subj, n_targets, hold, noisy):
-                    o = s.write_edit(teach, [POSITION], controls=ctrl or None, **kw)
-            is_v9 = spec["arm"].startswith(("v9_", "v9x_", "v9p_") + V9G_ARMS)
-            src, out, best = max(cands, key=lambda c: (c[2]["dev_reward"], c[0] == "generated"))
-            teach, use, ctrl, i7 = v7_prepare(s, W, rule, prep_cfg, v8=is_v8, v9=is_v9, v9p=is_v9p, v9q=is_v9q)
-        # optimisation cuts; v9gp: v9g + the preparation cuts; v9gq: v9gp + the cuts of the comment above PICK_SUBSET)
-        # v7_auto (v7l, v7x: with the cuts; v8: + a, b; v9: + h, i; v9p: v9 + the preparation cuts; v9g*: v9 + the
-        if spec["arm"].startswith(("v7_", "v7l_", "v7x_", "v8_", "v8x_", "v9_", "v9x_", "v9p_") + V9G_ARMS):
-    entry (v7l, v7x: fewer messages asked and fewer rewrites) or None (v7: V7_FULL). v9p (with v8 and v9; V9P_ARMS:
-    for q in (swap + keep_near + spill[:L["near_max"]] + neg if swap else spill[:L["near_max"]] + keep_near + neg):                                                    # f: the spilled first
-    v9p_auto with V9P_GEN, v9gp_auto with V7_LEAN["v9g"]): the teacher-choice early stop and the one generation call (the v9p comment above V9P_GEN).
-def v7_prepare(s, W, sentence, lean=None, v8=False, v9=False, v9p=False, v9q=False):
