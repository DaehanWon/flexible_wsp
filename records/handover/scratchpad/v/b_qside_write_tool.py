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
+
+
+
+
+
+
+                                                    "neg_answer_tokens": int(oc["neg_answer_tokens"]), "keep_end": bool(keep_end)})
+                                                   "evaluated": [c["k"] for c in cands]}
+                                                   "second_below": STRENGTH_SECOND_BELOW,
+                                           "stopped": [bool(x) for x in self._opt_cache["opt_neg_stopped"]]})
+                                           f"under {DISK_CACHE_KEEP_FREE_BYTES / 2**30:.0f} GiB would remain")
+                                   tokens=[self.used["target_tokens_in"] - t_neg[1], self.used["target_tokens_out"] - t_neg[2]])
+                               f"{ce_by[0.0]:.5f}): the default init on every layer", "tokens": ntok})
+                              "dev_control_kept": None if r["control_kept"] is None else round(r["control_kept"], 4)})
+                              "dev_target_success": round(r["target_success"], 4) if r["target_success"] is not None else None,
+                              "side_effect_same_answer": None if r["side_effect_same_answer"] is None else round(r["side_effect_same_answer"], 4),
+                             "total": round(t3 - t0, 2)}})
+                            raise RuntimeError(f"negative {i}: reference rows {tuple(lpo.shape)} != edited rows {tuple(lpe.shape)}")
+                            raise RuntimeError(f"negative {i}: reference rows {tuple(lpo.shape)} != edited rows {tuple(lpe.shape)}")
+                          for n, p, r in zip(neg, ids0, ref)))
+                        if lpo.shape != lpe.shape:
+                        if lpo.shape != lpe.shape:
+                        kls.append((lpo.exp() * (lpo - lpe)).sum(-1).mean())
+                        kls.append((lpo.exp() * (lpo - lpe)).sum(-1).mean())
+                        lpe = torch.log_softmax(lm.head(hn[b, sl]).float(), -1)
+                        lpe = torch.log_softmax(lm.head(lm.body(input_ids=xn).last_hidden_state[0, sl]).float(), -1)
+                        lpo = ref[i].to(lm.device).float()
+                        lpo = ref[i].to(lm.device).float()
+                        sl = kl_rows(len(neg[i]), keep_end)                 # the same rows as ref[i] (_opt_data)
+                        sl = kl_rows(len(neg[i]), keep_end)             # the same rows as ref[i] (_opt_data)
+                        xn = torch.tensor([neg[i]], device=lm.device)
+                        xn[b, :len(neg[i])] = torch.tensor(neg[i], device=lm.device)
+                       compute_tokens=None if tokens is None else [int(t) for t in tokens])
+                       seconds_not_rerun=round(float(cp["seconds"]), 2), tokens_not_rerun=[tin, tout],
+                       tokens_counted_in_session=True)
+                    "skipped": f"no alpha lowers the held-out CE (best {a_star}: {ce_by[a_star]:.5f} >= alpha 0: "
+                    # hidden states at a negative's own positions are those of its single forward; the head, the
+                    # log-softmax and the KL then run per negative on the same kl_rows rows (memory as the loop's).
+                    # position before a sequence's end sees its padding (no attention mask, as the CE batch above), so the
+                    # v9g: one forward of the body over the step's negatives, right-padded. Attention is causal and no
+                    A[l].copy_(v.to(A[l].dtype)[None, :])
+                    B[l].copy_(u.to(B[l].dtype)[:, None])
+                    Tn = max(len(neg[i]) for i in bn)
+                    Ua.append(None)
+                    Ua.append(Uq[:, 0].clone())
+                    Uq, Sq, Vq = torch.svd_lowrank(G, q=2)
+                    Vb.append(None)
+                    Vb.append(Vq[:, 0].clone())
+                    bp = rows_hold[s0:s0 + bs]
+                    break
+                    ce, k = _rows_ce_sum(lm, bp, pad)
+                    del Uq, Sq, Vq
+                    del hn
+                    disk_cache_save(path, {"meta": smeta, "neg": [list(map(int, n)) for n in neg], "ref": list(ref),
+                    for b, i in enumerate(bn):
+                    for b, i in enumerate(bn):
+                    for i in bn:
+                    hn = lm.body(input_ids=xn).last_hidden_state
+                    n += k
+                    ntok += sum(len(p) + len(a_) for p, a_, _ in bp)
+                    rec["save_skipped"] = "the compute seconds or tokens were not measured"
+                    rec["save_skipped"] = (f"disk: {free / 2**30:.1f} GiB free, the entry needs about {need / 2**30:.1f} GiB, "
+                    rec["saved"] = os.path.basename(path)
+                    sig.append(0.0)
+                    sig.append(float(Sq[0]))
+                    smeta = dict(meta, compute={"seconds": round(float(seconds), 3), "tokens": [int(t) for t in tokens]})
+                    tot += float(ce)
+                    xn = torch.full((len(bn), Tn), pad, device=lm.device)
+                  and all(isinstance(t, int) and t >= 0 for t in cp["tokens"])
+                  and all(list(n[:len(p)]) == list(p) and torch.is_tensor(r) and r.dim() == 2 and r.shape[0] == len(n) - 1
+                  and isinstance(cp.get("tokens"), list) and len(cp["tokens"]) == 2
+                  and isinstance(neg, list) and isinstance(ref, list) and isinstance(st, list)
+                  and len(neg) == len(ref) == len(st) == len(ids0)
+                "alpha": a_star, "ce_heldout_by_alpha": {str(a): round(v, 5) for a, v in ce_by.items()},
+                "ce_before": round(ce_by[0.0], 5), "ce_after": round(ce_by[a_star], 5),
+                "timing_s": {"gradient": round(t1 - t0, 2), "svd": round(t2 - t1, 2), "alpha": round(t3 - t2, 2),
+                "u_norm_chosen": round(float(torch.stack([init[l][0] for l in chosen]).norm()), 6), "tokens": ntok,
+                G = w.grad.float() if w.grad is not None else None
+                _, r = self.dev_eval(trial)
+                bp = rows_fit[s0:s0 + bs]
+                cands.append({"k": k, "strength": 2.0 ** k, "dev_reward": round(r["reward"], 4),
+                ce, _ = _rows_ce_sum(lm, bp, pad)
+                ce_by[a] = tot / max(n, 1)
+                ce_fit += float(loss)
+                cur["alpha"] = a
+                del G
+                del ce, loss
+                elif free - need < DISK_CACHE_KEEP_FREE_BYTES:
+                else:
+                else:
+                else:
+                for l, (u, v) in init.items():
+                for s0 in range(0, len(rows_hold), bs):
+                free = shutil.disk_usage(d).free
+                if G is None or not bool(torch.isfinite(G).all()):
+                if not ks or max((c["dev_reward"] for c in cands), default=-1.0) >= STRENGTH_SECOND_BELOW:
+                if oc.get("neg_batched"):
+                if seconds is None or tokens is None:
+                loss = ce / n_lab                                   # the token mean over ALL gradient rows, accumulated
+                loss.backward()
+                need = sum(int(r.numel()) * r.element_size() for r in ref) + 8 * sum(len(n) for n in neg)
+                neg, ref = self._opt_cache["opt_neg"]
+                ntok += 2 * sum(len(p) + len(a) for p, a, _ in bp)
+                rec["save_error"] = f"{type(e).__name__}: {e}"[:300]
+                second_run = True
+                self._opt_neg_disk(oc, keep_end, save=True, seconds=time.time() - t_neg[0],
+                self.dev_rewards_seen.append({"edit_id": eid, "k": k, "dev_reward": r["reward"], "stack_depth": len(self.stack) + 1})
+                tot, n = 0.0, 0
+                trial = self.stack + [{"edit_id": eid, "edits": edits, "scale": 2.0 ** k, "k": k}]
+                tt[f"dev_k{k}"] = time.time()
+                w.grad = None
+               "loss_first_last": [curve[0], curve[-1]] if curve else None,   # None only with 0 steps (v9g0)
+               "max_memory_reserved_gib": mem}
+            cp = m.get("compute")
+            edits, curve, ntok = train_rank1(lm, rows, neg, ref, oc_train, seed)
+            edits, curve, ntok = train_rank1(lm, rows, neg, ref, oc_train, seed, info=tinfo)
+            except Exception as e:                                   # the session goes on without the cache entry
+            fn = normalizer_fn(cfg["normalizer"], cfg.get("rule"))
+            for a in [0.0] + alphas:
+            for k in ks:
+            for s0 in range(0, len(rows_fit), bs):
+            for w in Ws:
+            gen = [(self._normalized(a, fn, oc["answer_tokens"]), st) for a, st in gen]
+            h.remove()
+            ids0 = [lm.prompt_ids(q) for q in self.q_v]
+            if dc:
+            if stage == 1:
+            info["warm_start"] = wrec
+            neg, ref, st = obj.get("neg"), obj.get("ref"), obj.get("stopped")
+            ok = (isinstance(cp, dict) and isinstance(cp.get("seconds"), (int, float))
+            os.makedirs(d, exist_ok=True)
+            os.remove(tmp)
+            out["record"]["neg_batched"] = True
+            out["record"]["strength_two_stage"] = {"first": ks_first, "second": ks_second, "second_evaluated": second_run,
+            out["record"]["warm_start"] = tinfo.get("warm_start")
+            rec.update(compute_seconds=None if seconds is None else round(seconds, 2),
+            rec.update(hit=False, miss=why if obj is None else "entry does not match", load_seconds=round(time.time() - t0, 2))
+            rec.update(hit=True, file=os.path.basename(path), load_seconds=round(time.time() - t0, 2),
+            rec["seconds_cache_save"] = round(time.time() - t0, 2)  # inside write_edit's teacher_and_negatives stage
+            return
+            return
+            return None
+            return None
+            return d
+            self._opt_cache["opt_neg"] = (neg, ref)
+            self._opt_cache["opt_neg_stopped"] = st
+            self._opt_neg_disk(oc, keep_end, save=False)
+            self._tokens(tin, tout)                                  # counted as v9's computation counts them (not the ledger)
+            self.disk_cache_dir = None
+            self.disk_cache_log["dir_error"] = f"{type(e).__name__}: {e}"[:300]
+            self.pending[eid]["fit"]["warm_start"] = tinfo.get("warm_start")   # timing of each part (warm_start_rank1)
+            t0 = time.time()
+            tin, tout = int(cp["tokens"][0]), int(cp["tokens"][1])
+            tl = sorted(init)
+            torch.manual_seed(seed % (2**63))                        # global generators are left as they were
+            try:
+            w.grad = None
+            w.grad = None
+            w.requires_grad_(False)
+            w.requires_grad_(False)
+            w.requires_grad_(True)
+            with torch.no_grad():
+           "alpha_chosen_on": "held-out rows" if hold_idx else
+           "batch": bs, "rows": len(rows), "gradient_rows": len(rows_fit), "holdout_rows": len(hold_idx),
+           f"the gradient rows (fewer than {WARM_HOLDOUT_MIN_ROWS} rows, nothing held out)"}
+        """_opt_data's pool negatives through the disk cache (save False: try to load them into _opt_cache; save True: write
+        """the cache directory, created on first use; None (cache off for the session, recorded) when it cannot be made"""
+        """v9p (run_1_1_auto.contrast7 keeps the teacher answers it made): put the teacher answers of `examples` (the
+        # the others only when the best dev reward among those is under STRENGTH_SECOND_BELOW
+        # v9g (oc strength_two_stage; absent = every strength in order, as before): the strengths in STRENGTH_FIRST first;
+        Returns (key, the cached list)."""
+        _sync()
+        _sync()
+        ce_fit = 0.0
+        cfg = self.teacher_cfg                                    # the example path's teacher (_opt_data)
+        computation would (Session._tokens) and records tokens_not_rerun / seconds_not_rerun; a save records
+        d = getattr(self, "disk_cache_dir", None)
+        d = self._disk_dir()
+        dc = getattr(self, "disk_cache_dir", None)                # v9p only (None: the lines below as before)
+        devs = [torch.cuda.current_device()] if torch.cuda.is_available() else []
+        else:
+        else:
+        except OSError as e:
+        for h in hooks:
+        for l in chosen]
+        for stage, ks in enumerate((ks_first, ks_second)):
+        for w in Ws:
+        for w in Ws:
+        for w in Ws:
+        from the raw generations `toks` (LM.generate token lists at opt.answer_tokens, the same prompt question + " " +
+        gen = [answer_target(lm, t, oc["answer_tokens"], keep_end) for t in toks]
+        if cfg and (cfg.get("normalizer") or "none") != "none":
+        if dc and "opt_neg" not in self._opt_cache:
+        if info is not None:
+        if init is not None:
+        if isinstance(m, dict) and {k: v for k, v in m.items() if k != "compute"} == meta:
+        if not d:
+        if not d:
+        if oc.get("neg_batched"):
+        if oc.get("warm"):                                           # v9g (record only; absent keys = the record as before)
+        if oc.get("warm"):                                    # v9g: sigma per layer, chosen layers, alpha, CE before/after,
+        if oc.get("warm"):                                    # v9g: the warm start's record comes back in tinfo
+        if ok:
+        if os.path.exists(tmp):                                  # only this process's own unfinished temporary file
+        if save:
+        if save:
+        if two:
+        init, wrec, wtok = warm_start_rank1(lm, rows, oc["warm"], oc, seed)
+        instruction, or the gated / rewrite teacher's answers) by _opt_data's own steps: answer_target with opt.keep_end,
+        keep_end = self._opt_keep_end()
+        key = ("opt_teacher", instruction, tuple(examples))
+        ks_all = list(self.cfg["strength_ks"])
+        ks_first = [k for k in ks_all if k in STRENGTH_FIRST] if two else ks_all
+        ks_second = [k for k in ks_all if k not in ks_first]
+        lab[b, len(p) + j:len(p) + len(a)] = torch.tensor(a[j:], device=lm.device)
+        lambda mod, inp, out, l=l: out + ((inp[0].to(A[l].dtype) @ A[l].T) @ B[l].T).to(out.dtype)) for l in tl]
+        lambda mod, inp, out, l=l: out + (cur["alpha"] * ((inp[0].to(V1[l].dtype) @ V1[l])[..., None] * U1[l])).to(out.dtype))
+        lm = self.m.lm
+        lm, oc = self.m.lm, self.cfg["opt"]
+        m = obj.get("meta") if isinstance(obj, dict) else None
+        obj, why = disk_cache_load(path)
+        ok = False
+        os.replace(tmp, path)
+        path, meta = disk_cache_path(d, "opt_neg", {"questions": _sha1(list(self.q_v)), "n_questions": len(self.q_v),
+        question, each starting with that question's prompt ids, with len - 1 reference rows (kl_rows) and a stopped flag.
+        questions exactly as write_edit's _check_examples returns them) into _opt_cache under the key _opt_data reads, made
+        rec = self.disk_cache_log.setdefault("opt_neg", {"hit": False})
+        rec.update({"ce_heldout_by_alpha": {str(a): round(v, 5) for a, v in ce_by.items()},
+        rec["skipped"] = f"no usable gradient (max sigma {smax}): the default init on every layer"
+        rec["timing_s"] = {"gradient": round(t1 - t0, 2), "svd": round(t2 - t1, 2), "total": round(time.time() - t0, 2)}
+        return None, "missing"
+        return None, f"unreadable ({type(e).__name__})"
+        return None, rec, ntok
+        return None, rec, ntok
+        return key, val
+        return torch.load(path, map_location="cpu", weights_only=True), "hit"
+        second_run = False
+        seconds_cache_save, and is skipped (save_skipped) when less than DISK_CACHE_KEEP_FREE_BYTES would remain free."""
+        self._opt_cache[("opt_teacher_batch",) + key[1:]] = batch
+        self._opt_cache[("opt_teacher_stopped",) + key[1:]] = [st for _, st in gen]
+        self._opt_cache[key] = val
+        self.disk_cache_dir = disk_cache_dir                   # v9p: the opt_neg disk cache above disk_cache_path (None = off)
+        self.disk_cache_log = {}                               # v9p: what the disk cache did this session (record only)
+        t0 = time.time()
+        t1 = time.time()
+        t2 = time.time()
+        t_neg = (time.time(), self.used["target_tokens_in"], self.used["target_tokens_out"]) if dc else None
+        the ones just computed, which took `seconds` and `tokens` = [target tokens in, out]). A loaded entry is used only
+        then the session's teacher_cfg normalizer. _opt_data then finds the key and generates nothing.
+        tinfo = {}
+        torch.cuda.empty_cache()
+        torch.cuda.synchronize()
+        torch.save(obj, tmp)
+        try:
+        two = bool(oc.get("strength_two_stage"))
+        v9p1 (the comment above DISK_CACHE_VERSION): a hit counts the entry's tokens in the session as v9's own
+        val = [(lm.prompt_ids(q), a) for q, (a, _) in zip(examples, gen)]
+        when its meta matches (apart from "compute", the cost of the run that made it) and it has one sequence per v
+        with torch.enable_grad():
+        with torch.no_grad():
+        with torch.random.fork_rng(devices=devs):                    # svd_lowrank draws a random sketch: seeded, and the
+        wrec.setdefault("timing_s", {})["train_loop"] = round(time.time() - t_loop, 2)
+        wrec["train_steps"] = oc["steps"]
+        wrec["trained_layers"] = list(tl)
+        x[b, :len(p) + len(a)] = torch.tensor(p + a, device=lm.device)
+    """(file path, meta) of one cached object; meta (stored in the file and compared on load) = kind, cache version, model,
+    """(object or None, why)"""
+    """the summed CE of a batch of rows (p, a, j) over their labelled tokens (train_rank1's CE labels: a[j:], right
+    """torch.save to a temporary file in the same directory, then os.replace (atomic on one file system)"""
+    """v9g (the comment above): -> (init {layer: (u, v)} or None, record, tokens processed: forward + backward).
+    # ---- v9p: the disk cache (disk_cache_path above); used only when the session was made with disk_cache_dir
+    Leaves every model parameter with requires_grad False and no .grad."""
+    Tm = max(len(p) + len(a) for p, a, _ in bp)
+    U1 = {l: -(sig[l] / smax) * Ua[l] for l in chosen}               # u per unit alpha (d_model)
+    V1 = {l: Vb[l] for l in chosen}                                   # v = b_l (d_mlp, unit norm)
+    Ws = [m.weight for m in lm.mlp_out]
+    _sync()
+    a_star = min(alphas, key=lambda a: (ce_by[a], a))                  # ties: the smaller alpha
+    alphas = sorted(float(a) for a in warm["alphas"])
+    bs = max(1, int(warm.get("batch", oc["batch"])))
+    ce = torch.nn.functional.cross_entropy(lg, tgt[m], reduction="sum")
+    ce_by = {}
+    chosen = sorted(order[:top])
+    cur = {"alpha": 0.0}
+    curve, ntok = [], wtok + nk_tok                                     # v9g warm start; v9nk: the K-collection forward too
+    def __init__(self, models, tool_cfg, task, seed, budget, log=print, disk_cache_dir=None):
+    def _disk_dir(self):
+    def _opt_neg_disk(self, oc, keep_end, save, seconds=None, tokens=None):
+    def prefill_teacher(self, instruction, examples, toks, batch):
+    dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
+    except Exception as e:                                       # a damaged file: recomputed (and rewritten)
+    finally:
+    finally:
+    finally:
+    for b, (p, a, j) in enumerate(bp):
+    h = lm.body(input_ids=x).last_hidden_state[:, :-1]               # position t predicts token t + 1
+    hold_idx, fit_idx = sorted(perm[:n_hold]), sorted(perm[n_hold:])
+    hooks = [lm.mlp_out[l].register_forward_hook(
+    if not (smax > 0 and math.isfinite(smax)):
+    if not ce_by[a_star] < ce_by[0.0]:                                 # verifier 12-02 23:3x: never start worse than no edit
+    if not os.path.exists(path):
+    if oc.get("warm"):
+    if torch.cuda.is_available():
+    if torch.cuda.is_available():
+    if wrec is not None:
+    import hashlib
+    init = {l: (a_star * U1[l], V1[l]) for l in chosen}
+    lab = torch.full((len(bp), Tm), -100, device=lm.device)
+    lg = lm.head(h[m]).float()
+    logits with ignore_index; ~1/3 of the logits' memory, since an answer is at most 64 of a row's tokens)."""
+    m = tgt != -100
+    meta = dict(parts, kind=kind, version=DISK_CACHE_VERSION, model=C.TARGET_ID, revision=C.TARGET_REVISION, device=dev)
+    n_hold = min(len(rows) - 1, max(1, int(round(len(rows) * share)))) if (share > 0 and len(rows) >= WARM_HOLDOUT_MIN_ROWS) else 0
+    n_lab = sum(len(a) - j for _, a, j in rows_fit)
+    ntok = 0
+    only them (info["warm_start"] gets its record); oc["neg_batched"] runs the step's negatives as one right-padded batch.
+    opt = torch.optim.Adam([A[l] for l in tl] + [B[l] for l in tl], lr=oc["lr"])
+    order = sorted((l for l in range(lm.L) if sig[l] > 0 and Ua[l] is not None), key=lambda l: -sig[l])
+    pad = next(iter(lm.end_ids))
+    padding) and the number of those tokens. The head runs on the labelled positions only (the same sum as the full
+    perm = rng.permutation(len(rows)).tolist()
+    rec = {"rule": "v9g warm start (write_tool comment above warm_start_rank1)", "alphas": alphas, "layers_top": top,
+    rec.update({"chosen_layers": chosen, "sigma_chosen": {str(l): float(f"{sig[l]:.6g}") for l in chosen},
+    rec["ce_gradient_rows_before"] = round(ce_fit, 5)
+    rec["sigma"] = [float(f"{x:.6g}") for x in sig]
+    return ce, sum(len(a) - j for _, a, j in bp)
+    return hashlib.sha1(json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")).hexdigest()
+    return init, rec, ntok
+    return os.path.join(root, f"{kind}_{_sha1(meta)[:24]}.pt"), meta
+    revision, GPU name and `parts`"""
+    rng = np.random.default_rng([seed % (2**32), 20261202])     # its own stream: train_rank1's batch draws stay as they are
+    rows_fit = [rows[i] for i in fit_idx]
+    rows_hold = [rows[i] for i in hold_idx] if hold_idx else rows_fit
+    share = float(warm.get("holdout", WARM_HOLDOUT))
+    sig, Ua, Vb = [], [], []
+    smax = max(sig) if sig else 0.0
+    t0 = time.time()
+    t3 = time.time()
+    t_loop = time.time()
+    tgt = lab[:, 1:]
+    tl, wtok, wrec = range(L), 0, None                          # trained layers; warm-start tokens and record
+    tmp = f"{path}.tmp{os.getpid()}"
+    top = max(1, min(int(warm["layers_top"]), lm.L))
+    try:
+    try:
+    try:
+    try:
+    v9g (absent keys = the code before, byte for byte): oc["warm"] starts the chosen layers from warm_start_rank1 and trains
+    warm = {"alphas": [...], "layers_top": n, optional "holdout": share, "batch": rows per batch (default opt.batch)}.
+    x = torch.full((len(bp), Tm), pad, device=lm.device)
+# (12-02 23:xx; plan records/results/2026-12-01_2222_1.1_방법론_사전_계획.md "사전 등록: 최우선 비용 축 ... 준비 재사용(v9p)").
+# (Session._tokens: used, and charged inside the write_edit call, as v9's own computation would) and records them with the
+# (torch.svd_lowrank, q = 2; sigma_l, a_l in d_model, b_l in d_mlp) gives the steepest rank-1 descent direction of that
+# ---------------------------------------------------------------- v9g: one-gradient closed-form warm start (12-02 23:1x)
+# ---------------------------------------------------------------- v9p: a disk cache of rule-independent original-model answers
+# 2560 x 10240 = 3.3 GiB plus one CE batch's activations (no KL negatives). The top singular pair of each G_l
+# One thing a session computes on the ORIGINAL model whatever the rule and the pair are: the pool negatives of _opt_data (the
+# Plan records/results/2026-12-01_2222_1.1_방법론_사전_계획.md, "사전 등록: 최우선 비용 축" (v9g). Before train_rank1's
+# Session(disk_cache_dir=...) they are read from / written to that directory (torch.save / torch.load; written through a
+# W + 2^k u v^T (k = 0: the edit as trained) is alpha x a sigma-weighted gradient step. alpha is chosen among warm.alphas by
+# alike) over the training rows, in batches of opt.batch rows whose gradients accumulate, then ONE backward gives every
+# are NOT cached on disk any more (they depend on the pair; every session computes them as v9 does). The entry's meta stores
+# delta with retain_grad would add a second 3.3 GiB of parameters and a matmul per layer). Memory: 34 fp32 gradients of
+# disk_cache_dir None (every arm without the v9p preparation cuts) = the code as before.
+# forward-only CE on WARM_HOLDOUT of the rows, which the gradient does not see (rows drawn by the edit seed; with fewer
+# gets only what really ran. A miss records the compute and, separately, the save time (seconds_cache_save), which lies
+# init's randn / sqrt(d_mlp) row) and u = B_l[:, 0] = -alpha (sigma_l / max sigma) a_l, so the edit u v^T installed as
+# inside write_edit's teacher_and_negatives stage. No save when less than DISK_CACHE_KEEP_FREE_BYTES would remain free on
+# layer that a hook pair (input h, output grad) would do, and accumulates across batches in place, with no extra parameter,
+# layer's down_proj weight gradient G_l = sum_t dL/dout_t h_t^T (d_model x d_mlp). The gradient is collected by switching
+# layer: -a_l b_l^T. The layers_top layers with the largest sigma_l start at v = A_l[0] = b_l (unit norm, as the default
+# layers keep u = 0, get no hook (not in the forward or backward graph of the training) and are not in the optimiser.
+# log-probs, about 4 GB per question list (one per session seed).
+# no extra forward matmul and no stored per-token tensors beyond what the backward already keeps (a zero d_model x d_mlp
+# optimisation, with the weights in lm (the installed stack; empty in the auto arms, so the original weights) and no rank-1
+# requires_grad on for the down_proj weights themselves and reading weight.grad: autograd then does the one extra GEMM per
+# revision, the GPU name and what the answers are made from (sha1 of the v question list, neg_answer_tokens, keep_end).
+# seconds as tokens_not_rerun / seconds_not_rerun (Session.disk_cache_log["opt_neg"]); the job's progress file (the ledger)
+# strength_ks only when the best dev reward of those is under 0.5
+# temporary file + os.replace, so a reader never sees half a file). The key is DISK_CACHE_VERSION, the model id, its
+# term of this edit yet: the teacher-answer CE (the same token-mean CE as the training loss, every labelled token weighted
+# than WARM_HOLDOUT_MIN_ROWS rows nothing is held out and alpha is chosen on the gradient rows, recorded). The other
+# the cache's file system (recorded). Size: the opt_neg entry holds 128 x (prompt + 32) rows of full-vocabulary bf16
+# the seconds and the target tokens (in, out) of the run that made it ("compute"). A hit counts those tokens in the session
+# v questions' own answers and their reference log-probs; the v questions depend on the session seed only). With
+# v9g two-stage strength sweep (opt.strength_two_stage, _write_edit_opt): k = 0, 1 first; the other strengths of
+# v9p1 (12-02, independent verifier: the cost could be flattered by cache hits): the task's dev answers (Session.base_dev)
+DISK_CACHE_KEEP_FREE_BYTES = 60 * 2**30     # 60 GiB
+DISK_CACHE_VERSION = "v9p1"                 # in every entry's meta (and in V9P_CACHE_DIR): entries of older code never match
+STRENGTH_FIRST = (0, 1)
+STRENGTH_SECOND_BELOW = 0.5
+WARM_HOLDOUT = 0.25
+WARM_HOLDOUT_MIN_ROWS = 4
+def _rows_ce_sum(lm, bp, pad):
+def _sha1(obj):
+def _sync():
+def disk_cache_load(path):
+def disk_cache_path(root, kind, parts):
+def disk_cache_save(path, obj):
+def train_rank1(lm, rows, neg, ref, oc, seed, info=None):
+def warm_start_rank1(lm, rows, warm, oc, seed):
+import os
+import shutil
-                          "dev_control_kept": None if r["control_kept"] is None else round(r["control_kept"], 4)})
-                          "dev_target_success": round(r["target_success"], 4) if r["target_success"] is not None else None,
-                          "side_effect_same_answer": None if r["side_effect_same_answer"] is None else round(r["side_effect_same_answer"], 4),
-                        raise RuntimeError(f"negative {i}: reference rows {tuple(lpo.shape)} != edited rows {tuple(lpe.shape)}")
-                    if lpo.shape != lpe.shape:
-                    kls.append((lpo.exp() * (lpo - lpe)).sum(-1).mean())
-                    lpe = torch.log_softmax(lm.head(lm.body(input_ids=xn).last_hidden_state[0, sl]).float(), -1)
-                    lpo = ref[i].to(lm.device).float()
-                    sl = kl_rows(len(neg[i]), keep_end)                 # the same rows as ref[i] (_opt_data)
-                    xn = torch.tensor([neg[i]], device=lm.device)
-                for i in bn:
-               "loss_first_last": [curve[0], curve[-1]], "max_memory_reserved_gib": mem}
-            _, r = self.dev_eval(trial)
-            cands.append({"k": k, "strength": 2.0 ** k, "dev_reward": round(r["reward"], 4),
-            self.dev_rewards_seen.append({"edit_id": eid, "k": k, "dev_reward": r["reward"], "stack_depth": len(self.stack) + 1})
-            trial = self.stack + [{"edit_id": eid, "edits": edits, "scale": 2.0 ** k, "k": k}]
-            tt[f"dev_k{k}"] = time.time()
-        edits, curve, ntok = train_rank1(lm, rows, neg, ref, oc_train, seed)
-        for k in self.cfg["strength_ks"]:
-        lambda mod, inp, out, l=l: out + ((inp[0].to(A[l].dtype) @ A[l].T) @ B[l].T).to(out.dtype)) for l in range(L)]
-    curve, ntok = [], nk_tok                                            # v9nk: the K-collection forward is charged too
-    def __init__(self, models, tool_cfg, task, seed, budget, log=print):
-    opt = torch.optim.Adam(A + B, lr=oc["lr"])
-def train_rank1(lm, rows, neg, ref, oc, seed):
